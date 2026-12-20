#!/usr/bin/env python3
"""GPU/RPC and a simulated30/50Hz loop, using a recorded sample, NEVER a robot SDK."""
import argparse
import copy
import functools
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts'), str(ROOT/'var/client_deps'),
               str(ROOT/'code/openpi/packages/openpi-client/src'),
               str(ROOT.parent/'xr_teleop/rebot_b601_teleop')]

import cv2
import numpy as np
from timed_client import TimedPolicyClient
from robot_inference.bridge import (ActionCodec, ActionMailbox, ObservationStore, InferenceSession,
                                    ScheduledPolicy, EncodedObservation, configure_image_runtime)
from robot_inference.mode import validate_metadata, resolve_method, measured_coverage_steps
from robot_inference.preflight import implementation_fingerprint, report_path
from robot_inference.tasks import activate_task, task_fingerprint, validation_directory
from robot_inference.process_transport import ProcessTransport, ProcessTransportFactory
from robot_inference.control_runtime import ControlRuntime
from rebot_b601_teleop import config as C


def _validate():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8013)
    parser.add_argument('--repeat', type=int, default=10)
    parser.add_argument('--seconds', type=float, default=6.)
    parser.add_argument('--rtc', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--model', choices=('baseline', 'rtc'), default='rtc')
    parser.add_argument('--recap', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--task')
    parser.add_argument('--rtc-method', choices=('auto', 'trained', 'inference'), default='auto')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    deployment = activate_task(ROOT, args.task, recap=args.recap)
    method = resolve_method(args.model, args.rtc, args.rtc_method)
    configure_image_runtime()
    if args.repeat < 1 or args.seconds < 2:
        parser.error('Require at least one request and two seconds of simulated playback')
    with np.load(deployment['sample_observation']) as data:
        observation = {key: np.asarray(data[key]) for key in data.files}
    images = {}
    for role in ('base_camera', 'wrist_camera'):
        ok, jpeg = cv2.imencode('.jpg', cv2.cvtColor(observation['obs/images/'+role], cv2.COLOR_RGB2BGR))
        if not ok:raise RuntimeError('Failed to encode recorded image')
        images[role] = jpeg.tobytes()
    q = observation['obs/joints/qpos'].copy();q.setflags(write=False)
    encoded = {'_encoded_observation': EncodedObservation(q, deployment['prompt'], tuple(images.items()))}
    codec = ActionCodec(C.ARM_LOWER, C.ARM_UPPER)
    latencies = []
    network_factory = functools.partial(TimedPolicyClient, args.host, args.port, 2.)
    with ProcessTransport(network_factory) as transport:
        policy = ScheduledPolicy(transport, codec)
        metadata = transport.metadata
        validate_metadata(metadata, args.rtc, args.model, args.rtc_method)
        if metadata.get('implementation_fingerprint') != implementation_fingerprint(ROOT):
            raise RuntimeError('Model server was loaded from an older implementation; restart it')
        first = policy.infer(copy.deepcopy(encoded))
        # Warm the actual execution signature before timing. This never sends
        # sample actions to a device; sustained playback is tested separately.
        for _ in range(10):
            warm = copy.deepcopy(encoded)
            if args.rtc:
                warm['rtc'] = dict(delay=10, prefix=first['actions'][:10].copy())
                if method == 'inference':warm['rtc']['previous_actions'] = first['actions'][:20].copy()
            first = policy.infer(warm)
        for _ in range(args.repeat):
            query = copy.deepcopy(encoded)
            if args.rtc:
                prefix = first['actions'][:10].copy()
                query['rtc'] = {'delay': 10, 'prefix': prefix}
                if method == 'inference':
                    query['rtc']['previous_actions'] = first['actions'][:20].copy()
            start = time.monotonic()
            first = policy.infer(query)
            latencies.append((time.monotonic()-start)*1000)
            if args.rtc:
                np.testing.assert_array_equal(first['actions'][:10], prefix)
    p95 = float(np.quantile(latencies, .95))
    timing = dict(model=args.model, rtc_method=method, samples_ms=latencies,
        p95_ms=p95, maximum_ms=max(latencies), sample_count=len(latencies),
        implementation_fingerprint=implementation_fingerprint(ROOT), checked_unix_s=time.time())
    (validation_directory(ROOT)/f'latency_{args.model}_{method}.json').write_text(json.dumps(timing, indent=2)+'\n')
    print('MEASURED '+json.dumps({k:v for k,v in timing.items() if k != 'samples_ms'}), flush=True)
    measured_steps = measured_coverage_steps(p95, max(latencies), method)
    delay = max(1, measured_steps) if args.rtc else None
    threshold = max(20, 2*delay) if args.rtc else max(20, measured_steps+1)
    if threshold >= 50:
        raise RuntimeError('Inference latency exceeds the action horizon')
    if args.rtc and max(latencies) >= delay*(1000/30):
        raise RuntimeError('Observed maximum roundtrip exceeds selected RTC coverage')
    box = ActionMailbox();box.health_error = ''
    store = ObservationStore(deployment['prompt'])
    session = InferenceSession(store, box, ProcessTransportFactory(network_factory), codec,
                               delay=delay, request_threshold=threshold, rtc=args.rtc,
                               model=args.model, method=args.rtc_method)
    now = time.monotonic_ns()
    store.state(observation['obs/joints/qpos'], now, 0, 1)
    for role, jpeg in images.items():
        store.image(role, jpeg, now)
    session.start()
    store.state(observation['obs/joints/qpos'], time.monotonic_ns(), 0, 2)
    next_control = next_images = now
    end = now+int(args.seconds*1e9)
    control_ticks = control_deadlines_missed = 0
    publication_times = []
    last_sequence = -1
    try:
        while time.monotonic_ns() < end:
            now = time.monotonic_ns()
            if now >= next_control:
                control_ticks += 1
                # Explicit simulation: the state comes from the recorded sample.
                # No robot, serial port, camera device or physical feedback is opened.
                store.state(observation['obs/joints/qpos'], now, box.step, control_ticks)
                with box.lock:
                    box.consumed = box.target.sequence
                next_control += 20_000_000
                if now-next_control > 20_000_000:
                    control_deadlines_missed += 1
                    next_control = now+20_000_000
            if now >= next_images:
                for role, jpeg in images.items():
                    store.image(role, jpeg, now)
                next_images += round(1e9/30)
                if now-next_images > round(1e9/30):
                    next_images = now+round(1e9/30)
            session.tick()
            target = box.snapshot()
            if target.action is not None and target.sequence != last_sequence:
                publication_times.append(target.created_ns)
                last_sequence = target.sequence
            if session.phase == 'fault':
                raise RuntimeError(session.error)
            time.sleep(.002)
        status = session.status()
        if session.phase != 'running' or session.actions_published < 30:
            raise RuntimeError('Simulation failed to produce a sustained action stream')
        if control_deadlines_missed or session.late_responses:
            raise RuntimeError('Simulation encountered deadline misses or late responses')
    finally:
        session.close()
    intervals = np.diff(publication_times)/1e6
    report = dict(scope='Recorded-sample RPC and simulated controller; NO hardware commands',
        task_name=deployment['task_name'], task_fingerprint=task_fingerprint(ROOT),
        hardware_accessed=False, model_metadata=metadata, rtc_enabled=args.rtc,
        rtc_prefix='exact' if args.rtc else 'not_used',
        actual_roundtrip_ms=dict(median=float(np.median(latencies)), p95=p95, maximum=max(latencies)),
        recommended_delay=delay, recommended_request_threshold=threshold,
        minimum_request_threshold=measured_steps,
        delay_margin_steps=1 if args.rtc else None, simulated_low_level_ticks=control_ticks,
        simulated_low_level_hz=control_ticks/args.seconds, control_deadlines_missed=control_deadlines_missed,
        publication_interval_ms=dict(median=float(np.median(intervals)), maximum=float(np.max(intervals))),
        session=status, executed_policy=metadata.get('profile'), observations_interpolated=False,
        passed=True, implementation_fingerprint=implementation_fingerprint(ROOT),
        checked_unix_s=time.time())
    output = args.output or report_path(ROOT, args.model, method)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


def main():
    with ControlRuntime():
        return _validate()


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        # A new failure must invalidate an earlier pass for the same combination.
        p = argparse.ArgumentParser(add_help=False)
        p.add_argument('--model', default='rtc');p.add_argument('--rtc', action=argparse.BooleanOptionalAction, default=True)
        p.add_argument('--recap', action=argparse.BooleanOptionalAction, default=None)
        p.add_argument('--task')
        p.add_argument('--rtc-method', default='auto');p.add_argument('--output', type=Path)
        known, _ = p.parse_known_args()
        activate_task(ROOT, known.task, recap=known.recap)
        chosen = resolve_method(known.model, known.rtc, known.rtc_method)
        out = known.output or report_path(ROOT, known.model, chosen)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(passed=False, error=str(error), hardware_accessed=False,
            implementation_fingerprint=implementation_fingerprint(ROOT), checked_unix_s=time.time()), indent=2)+'\n')
        raise

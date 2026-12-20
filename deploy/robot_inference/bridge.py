"""SDK-independent observations and RTC scheduling, with no state interpolation."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import threading
import time
import os

import numpy as np
from .mode import resolve_method, max_delay, validate_metadata


class ObservationUnavailable(RuntimeError):
    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details or {}


def configure_image_runtime():
    # Camera children inherit this before importing OpenCV under spawn.
    os.environ['OPENCV_FOR_THREADS_NUM'] = '1'
    import cv2
    cv2.setNumThreads(1)


@dataclass(frozen=True)
class EncodedObservation:
    """Immutable request-time snapshot; RGB is materialized by the RPC worker."""
    qpos: np.ndarray
    prompt: str
    frames: tuple

    def __deepcopy__(self, memo):
        # All arrays/bytes are owned, readonly snapshots, independent of queues.
        return self

    def decode(self, decoder):
        payload = {'obs/joints/qpos': self.qpos.copy(), 'prompt': self.prompt}
        for role, jpeg in self.frames:
            rgb = decoder(jpeg)
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
                raise ObservationUnavailable('RGB uint8 HWC image required', dict(camera=role))
            payload['obs/images/'+role] = rgb
        return payload


@dataclass(frozen=True)
class Observation:
    controller_step: int
    payload: dict
    state_ns: int
    wrist_ns: int
    base_ns: int
    feedback_sequence: int


class ObservationStore:
    """The control owner publishes intact states; cameras supply immutable JPEGs.

    State step is stamped at acquisition, never relabelled at request time.
    Camera identity/rotation is inherited from the recording configuration.
    """
    def __init__(self, prompt, *, state_age_s=.1, image_age_s=.5, decoder=None):
        self.prompt = prompt
        self.state_age_ns = int(state_age_s * 1e9)
        self.image_age_ns = int(image_age_s * 1e9)
        self._lock = threading.Lock()
        self._states = deque(maxlen=100)
        self._images = {k: deque(maxlen=32) for k in ('base_camera', 'wrist_camera')}
        self._decoded = {}
        self._received = dict.fromkeys(self._images, 0)
        self._max_gap_ns = dict.fromkeys(self._images, 0)
        if decoder is None:configure_image_runtime()
        self._decoder = decoder or self.decode_rgb

    def reset_states(self):
        with self._lock:
            self._states.clear()

    @staticmethod
    def decode_rgb(jpeg):
        import cv2
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ObservationUnavailable('JPEG decoding failed')
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def state(self, qpos, stamp_ns, step, sequence):
        qpos = np.asarray(qpos, np.float32).copy()
        if qpos.shape != (7,) or not np.isfinite(qpos).all() or qpos[6] not in (0, 1):
            raise ValueError('Recorded seven-value observation with binary gripper required')
        qpos.setflags(write=False)
        with self._lock:
            self._states.append((int(stamp_ns), int(step), int(sequence), qpos))

    def image(self, role, jpeg, stamp_ns, *, capture_ns=0, frame_number=None, time_source='host_receive'):
        if role not in self._images or not jpeg or int(stamp_ns) <= 0:
            raise ValueError('Named camera, JPEG and monotonic timestamp required')
        with self._lock:
            values = self._images[role]
            if not values or int(stamp_ns) > values[-1][0]:
                if values:
                    self._max_gap_ns[role] = max(self._max_gap_ns[role], int(stamp_ns)-values[-1][0])
                self._received[role] += 1
                values.append((int(stamp_ns), bytes(jpeg), dict(capture_ns=int(capture_ns or 0),
                    frame_number=frame_number, time_source=time_source)))

    @staticmethod
    def _image_status(frame, now_ns):
        return dict(time_source=frame[2]['time_source'], receive_ns=frame[0],
            age_ms=(now_ns-frame[0])/1e6, frame_number=frame[2]['frame_number'],
            capture_ns=frame[2]['capture_ns'],
            capture_age_ms=(now_ns-frame[2]['capture_ns'])/1e6 if frame[2]['capture_ns'] else None)

    def status(self, now_ns):
        with self._lock:
            return {role: dict(self._image_status(values[-1], now_ns) if values else {},
                received=self._received[role], maximum_receive_gap_ms=self._max_gap_ns[role]/1e6)
                for role, values in self._images.items()}

    def observe(self, step, now_ns, *, decode=True):
        with self._lock:
            wrist = list(self._images['wrist_camera'])
            base = list(self._images['base_camera'])
            states = [s for s in self._states if s[1] == step and 0 <= now_ns-s[0] <= self.state_age_ns]
        if not wrist or not base or not states:
            raise ObservationUnavailable('Awaiting cameras and a state acquired in the current policy step',
                dict(code='awaiting_inputs', policy_step=step, cameras=self.status(now_ns), state_samples=len(states)))
        wrist = wrist[-1]
        base = min(base, key=lambda item: abs(item[0]-wrist[0]))
        state = min(states, key=lambda item: abs(item[0]-wrist[0]))
        for role, frame in (('wrist_camera', wrist), ('base_camera', base)):
            age = now_ns-frame[0]
            if not -20_000_000 <= age <= self.image_age_ns:
                reason = 'stale' if age > self.image_age_ns else 'from the future'
                details = dict(code='camera_stale' if age > self.image_age_ns else 'camera_future',
                    camera=role, **self._image_status(frame, now_ns), policy_step=step,
                    maximum_age_ms=self.image_age_ns/1e6)
                raise ObservationUnavailable(f'Camera {role} is {reason}: age={age/1e6:.1f}ms, '
                    f'source={frame[2]["time_source"]}', details)
        if not decode:
            encoded = EncodedObservation(state[3], self.prompt,
                (('base_camera', base[1]), ('wrist_camera', wrist[1])))
            return Observation(step, {'_encoded_observation': encoded}, state[0], wrist[0], base[0], state[2])
        payload = {'obs/joints/qpos': state[3].copy(), 'prompt': self.prompt}
        for role, frame in (('base_camera', base), ('wrist_camera', wrist)):
            cached = self._decoded.get(role)
            if cached is None or cached[0] != frame[0]:
                rgb = self._decoder(frame[1])
                if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
                    raise ObservationUnavailable('RGB uint8 HWC image required')
                self._decoded[role] = (frame[0], rgb)
            payload['obs/images/'+role] = self._decoded[role][1]
        return Observation(step, payload, state[0], wrist[0], base[0], state[2])


@dataclass(frozen=True)
class Target:
    generation: int
    sequence: int
    created_ns: int
    action: np.ndarray | None
    reason: str = ''


class ActionMailbox:
    """Only the low-level owner applies targets, gripper intent and stop handoffs."""
    def __init__(self):
        self.lock = threading.Lock()
        self.step = 0
        self.target = Target(0, 0, 0, None, 'startup frozen')
        self.consumed = 0
        self.health_error = 'Waiting for control and gravity readiness'

    def publish(self, action, generation, now_ns, reason='', *, step=None):
        if action is not None:
            action = np.asarray(action, np.float32).copy()
            if action.shape != (7,) or not np.isfinite(action).all():
                raise ValueError('Invalid action publication')
            action.setflags(write=False)
        with self.lock:
            if step is not None:
                self.step = int(step)
            self.target = Target(generation, self.target.sequence+1, now_ns, action, reason)
            return self.target

    def snapshot(self):
        with self.lock:
            return self.target


class ActionCodec:
    """Bound/binarize BEFORE queue insertion, so RTC prefixes use submitted actions."""
    def __init__(self, lower, upper):
        lower, upper = np.asarray(lower, float), np.asarray(upper, float)
        if lower.shape != (6,) or upper.shape != (6,) or not np.isfinite(np.r_[lower, upper]).all() or np.any(lower >= upper):
            raise ValueError('Six physical joint limits required')
        lo, hi = lower.astype(np.float32), upper.astype(np.float32)
        self.lower = np.where(lo < lower, np.nextafter(lo, np.float32(np.inf)), lo)
        self.upper = np.where(hi > upper, np.nextafter(hi, np.float32(-np.inf)), hi)
        self.clipped_joint_values = 0

    def convert(self, actions):
        actions = np.asarray(actions, np.float32)
        if actions.shape != (50, 7) or not np.isfinite(actions).all():
            raise ValueError('Policy must return finite (50,7) absolute joint actions')
        result = actions.copy()
        result[:, :6] = np.clip(result[:, :6], self.lower, self.upper)
        self.clipped_joint_values += int(np.count_nonzero(result[:, :6] != actions[:, :6]))
        result[:, 6] = actions[:, 6] >= .5
        return result


class ScheduledPolicy:
    def __init__(self, transport, codec, decoder=None):
        self.transport, self.codec = transport, codec
        self.metadata = transport.metadata
        self.decoder = decoder or ObservationStore.decode_rgb

    def infer(self, observation):
        encoded = observation.get('_encoded_observation')
        if encoded is not None and not getattr(self.transport, 'accepts_encoded_observations', False):
            materialized = encoded.decode(self.decoder)
            if 'rtc' in observation:materialized['rtc'] = observation['rtc']
            observation = materialized
        result = dict(self.transport.infer(observation))
        if 'rtc' in observation:
            d = observation['rtc']['delay']
            if not np.array_equal(np.asarray(result['actions'])[:d], observation['rtc']['prefix']):
                raise ValueError('Server changed a committed RTC prefix')
        result['actions'] = self.codec.convert(result['actions'])
        return result


class InferenceSession:
    """Poll frequently, consume strictly at30Hz. Networking never owns the motor bus."""
    def __init__(self, store, mailbox, transport_factory, codec, *, delay=10, request_threshold=20,
                 clock_ns=time.monotonic_ns, rtc=True, model='rtc', method='auto'):
        self.model, self.method = model, resolve_method(model, rtc, method)
        delay_limit = max_delay(self.method)
        if type(request_threshold) is not int or not 1 <= request_threshold < 50:
            raise ValueError('Require1<=request_threshold<50')
        if rtc and (type(delay) is not int or not 1 <= delay <= delay_limit or delay > request_threshold):
            raise ValueError(f'RTC requires1<=delay<={delay_limit} and delay<=request_threshold')
        self.rtc = bool(rtc)
        self.store, self.mailbox, self.transport_factory, self.codec = store, mailbox, transport_factory, codec
        self.delay, self.threshold, self.clock = (delay if rtc else None), request_threshold, clock_ns
        self.period_ns = round(1e9/30)
        self.generation = 0
        self.phase, self.error = 'held', ''
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='policy-bootstrap')
        self._bootstrap = self._client = self._transport = None
        self._cancel = threading.Event()
        self._last_publication = 0
        self._next_ns = 0
        self._pending = False
        self.late_responses = self.actions_published = 0
        self.last_fault = None
        self._last_tick_ns = None
        self.tick_timing = {}
        self.bootstrap_warmup_ms = []

    def _open(self, observation, cancel):
        from openpi_client.rtc import ActionQueue, AsyncRTCClient
        transport = self.transport_factory()
        self._transport = transport
        client = None
        try:
            validate_metadata(transport.metadata, self.rtc, self.model, self.method if self.rtc else 'auto')
            if cancel.is_set():
                raise RuntimeError('Bootstrap cancelled')
            scheduled = ScheduledPolicy(transport, self.codec, self.store._decoder)
            # GPU/actual RTC prefix signature is primed while the arm is held.
            # Discard every warmup prediction; acquire a NEW step0 observation
            # for the executable bootstrap once this bounded warmup is done.
            self.bootstrap_warmup_ms = []
            if self.rtc:
                priming = ScheduledPolicy(transport, ActionCodec(self.codec.lower,self.codec.upper), self.store._decoder)
                warmed = priming.infer(observation.payload)['actions']
                for _ in range(4):
                    if cancel.is_set():raise RuntimeError('Bootstrap cancelled')
                    query = dict(observation.payload)
                    query['rtc'] = dict(delay=self.delay, prefix=warmed[:self.delay].copy())
                    if self.method == 'inference':
                        query['rtc']['previous_actions'] = warmed[:min(50,max(20,2*self.delay))].copy()
                    begin = self.clock()
                    warmed = priming.infer(query)['actions']
                    self.bootstrap_warmup_ms.append((self.clock()-begin)/1e6)
            if cancel.is_set():raise RuntimeError('Bootstrap cancelled')
            observation = self.store.observe(0, self.clock(), decode=False)
            if self.method == 'trained':
                client = AsyncRTCClient(scheduled, ActionQueue(50, 7, 10))
            elif self.method == 'inference':
                from .guided_queue import GuidedActionQueue, AsyncGuidedClient
                client = AsyncGuidedClient(scheduled, GuidedActionQueue(50, 7, 24))
            else:
                from .ordinary import OrdinaryActionQueue, AsyncOrdinaryClient
                client = AsyncOrdinaryClient(scheduled, OrdinaryActionQueue())
            client.bootstrap(observation.payload)
            if cancel.is_set():
                raise RuntimeError('Bootstrap cancelled')
            return client
        except BaseException:
            transport.abort()
            if client is not None:
                client.close()
            raise

    def start(self):
        if self.phase in ('observing', 'bootstrapping', 'running'):
            raise RuntimeError('Already running or starting')
        if self._bootstrap is not None and not self._bootstrap.done():
            raise RuntimeError('Previous connection is still closing')
        with self.mailbox.lock:
            if self.mailbox.health_error:
                raise RuntimeError(self.mailbox.health_error)
            self.mailbox.step = 0
        self.store.reset_states()
        self.generation += 1
        self._cancel = threading.Event()
        self._client = self._bootstrap = self._transport = None
        self._pending = False
        self._last_publication = 0
        self.error = ''
        self.last_fault = None
        self._last_tick_ns = None
        self.phase = 'observing'
        self._observe_deadline = self.clock()+2_000_000_000

    def hold(self, reason='operator hold', *, fault=False, diagnostics=None):
        # Stop publication BEFORE waiting for any network worker.
        self.mailbox.publish(None, self.generation, self.clock(), reason)
        self._cancel.set()
        self.phase, self.error = ('fault' if fault else 'held'), reason
        if fault:
            self.last_fault = dict(message=reason, at_mono_ns=self.clock(), details=diagnostics or {},
                cameras=self.store.status(self.clock()))
        if self._transport is not None:
            self._transport.abort()
        if self._client is not None:
            self._client.close()
            self._client = None

    def tick(self):
        started = self.clock()
        self.tick_timing = dict(entry_gap_ms=(started-self._last_tick_ns)/1e6 if self._last_tick_ns is not None else 0.)
        self._last_tick_ns = started
        try:
            self._tick()
        except Exception as error:
            self.hold(f'{type(error).__name__}: {error}', fault=True, diagnostics=getattr(error, 'details', None))
        finally:
            self.tick_timing['total_ms'] = (self.clock()-started)/1e6

    def _tick(self):
        now = self.clock()
        if self.phase not in ('observing', 'bootstrapping', 'running'):
            return
        with self.mailbox.lock:
            health_error = self.mailbox.health_error
        if health_error:
            raise RuntimeError(health_error)
        if self.phase == 'observing':
            try:
                observation = self.store.observe(0, now, decode=False)
            except ObservationUnavailable:
                if now > self._observe_deadline:
                    raise RuntimeError('No fresh startup observation')
                return
            self._bootstrap = self._pool.submit(self._open, observation, self._cancel)
            self.phase = 'bootstrapping'
            return
        if self.phase == 'bootstrapping':
            if not self._bootstrap.done():
                return
            self._client = self._bootstrap.result()
            self.phase = 'running'
            self._next_ns = now
        stage = self.clock()
        accepted = self._client.poll()
        self.tick_timing['poll_ms'] = (self.clock()-stage)/1e6
        if accepted is not None:
            self._pending = False
            self.late_responses += int(not accepted)
        queue = self._client.queue
        minimum_remaining = self.delay if self.rtc else 1
        if not self._pending and minimum_remaining <= queue.remaining <= self.threshold:
            try:
                obs = self.store.observe(queue.step, now, decode=False)
            except ObservationUnavailable:
                obs = None
            if obs is not None:
                stage = self.clock()
                self._client.request(obs.payload, obs.controller_step, self.delay)
                self.tick_timing['request_submit_ms'] = (self.clock()-stage)/1e6
                self._pending = True
        now = self.clock()
        if now < self._next_ns:
            return
        if now-self._next_ns > self.period_ns:
            error = RuntimeError('Policy scheduling missed a full tick; no catch-up burst')
            error.details = dict(code='policy_deadline', lateness_ms=(now-self._next_ns)/1e6,
                policy_step=queue.step, **self.tick_timing)
            raise error
        # Reject stale cameras/state even while an inference response is pending.
        try:
            self.store.observe(queue.step, now, decode=False)
        except ObservationUnavailable:
            # A new50Hz sample may not yet exist immediately after a30Hz step.
            if now-self._next_ns < 20_000_000:
                return
            raise
        with self.mailbox.lock:
            if self._last_publication and self.mailbox.consumed < self._last_publication:
                raise RuntimeError('Low-level control did not consume the previous policy target')
        action = queue.pop()
        publication = self.mailbox.publish(action, self.generation, now, step=queue.step)
        self._last_publication = publication.sequence
        self.actions_published += 1
        self._next_ns += self.period_ns

    def close(self):
        self.hold('inference shutdown')
        self._pool.shutdown(wait=True, cancel_futures=True)

    def status(self):
        status = dict(phase=self.phase, error=self.error, generation=self.generation,
                    rtc_enabled=self.rtc, policy=self.model, rtc_method=self.method,
                    policy_step=self.mailbox.step, actions_published=self.actions_published,
                    late_responses=self.late_responses, delay=self.delay,
                    request_threshold=self.threshold, policy_hz=30,
                    joint_values_clipped=self.codec.clipped_joint_values,
                    camera_observations=self.store.status(self.clock()), last_fault=self.last_fault,
                    policy_tick_timing=self.tick_timing.copy(), bootstrap_warmup_ms=list(self.bootstrap_warmup_ms))
        if self._transport is not None and hasattr(self._transport, 'describe'):
            status['policy_io_worker'] = self._transport.describe()
        return status


# Existing integrations importing RTCSession keep the original default mode.
RTCSession = InferenceSession

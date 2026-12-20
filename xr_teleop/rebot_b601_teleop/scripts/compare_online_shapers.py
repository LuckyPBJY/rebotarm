#!/usr/bin/env python3
"""Offline trajectory-generator comparisons; never constructs any devices.

Uses unchanged motion limits, fixed recorded feedback and no future targets.
Generated references are not inserted into the recorded state stream.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import h5py
import meshcat.transformations as tf
import numpy as np
import pinocchio as pin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.joint_controller import Command, JointController
from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper
from rebot_b601_teleop.velocity_guard_shaper import VelocityGuardShaper


class CausalLeadTrial(VelocityGuardShaper):
    """Comparison only: three-sample median causal target-velocity feedforward."""
    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self._target_history = []
        self._previous_target = None

    def step(self, target, dt):
        target = np.asarray(target, float).reshape(-1)
        if target.shape != (self.n,) or not np.isfinite(target).all() or not np.isfinite(dt) or dt <= 0:
            raise ValueError('Invalid target or period')
        if not self._initialized:
            self.reset(target)
        velocity = np.zeros(self.n) if self._previous_target is None else (target-self._previous_target)/dt
        velocity /= max(1., float(np.max(abs(velocity)/self.vmax)))
        self._target_history = (self._target_history + [velocity])[-3:]
        feedforward = np.median(self._target_history, axis=0)
        self._previous_target = target.copy()
        return super().step(target + (2./self.omega-dt)*feedforward, dt)


VARIANTS = ['baseline', 'causal_lead', 'sync_phase', 'sync_time', 'independent_otg',
            'sync_time_tau04', 'sync_time_tau08', 'sync_time_tau12', 'sync_time_adaptive']


def make_shaper(name, vmax, amax, jmax, omega, lower=None, upper=None):
    if name == 'baseline':
        return VelocityGuardShaper(vmax, amax, jmax, omega=omega)
    if name == 'causal_lead':
        return CausalLeadTrial(vmax, amax, jmax, omega=omega)
    tau = {'sync_time_tau04': .04, 'sync_time_tau08': .08, 'sync_time_tau12': .12,
           'sync_time_adaptive': .04}.get(name, 0.)
    sync = 'time' if tau else dict(sync_phase='phase', sync_time='time', independent_otg='independent')[name]
    return SynchronizedReferenceShaper(vmax, amax, jmax, omega=omega,
                                       lower=lower, upper=upper, synchronization=sync, target_filter_tau=tau,
                                       target_filter_tau_max=.2 if name == 'sync_time_adaptive' else None)


def synthetic(name):
    ramp = {}
    for speed in (.05, .1, .2):
        s = make_shaper(name, [.6], [1.5], [100.], 7.5)
        s.reset([0.])
        lag = []
        for k in range(1, 501):
            s.step([speed*k*.02], .02)
            if k > 300:
                lag.append((speed*k*.02-s.p[0])/speed)
        ramp[str(speed)] = float(np.mean(lag))
    s = make_shaper(name, [.6], [1.5], [100.], 7.5)
    s.reset([0.])
    for k in range(1, 201):
        s.step([.1*k*.02], .02)
    anchor, travel, reversal = s.p[0], 0., None
    for k in range(1, 101):
        s.step([.4-.1*k*.02], .02)
        if s.v[0] <= 0:
            reversal = k*.02
            break
        travel = max(travel, s.p[0]-anchor)
    delta = np.array([.4, -.5, .15, -.3, .2, .05])
    s = make_shaper(name, [.6]*6, [1.5]*3+[1.25]*3, [100.]*3+[50.]*3, 7.5)
    s.reset(np.zeros(6))
    spread, overshoot = 0., 0.
    for _ in range(250):
        s.step(delta, .02)
        progress = s.p/delta
        spread = max(spread, float(np.ptp(progress)))
        overshoot = max(overshoot, float(np.max(progress-1)))
    s = make_shaper(name, [.6]*6, [1.5]*3+[1.25]*3, [100.]*3+[50.]*3, 7.5)
    s.reset(np.zeros(6))
    rng = np.random.default_rng(9401)
    samples = []
    for k in range(1000):
        s.step(rng.normal(0, .001, 6), .02)
        if k >= 300:
            samples.append(s.p.copy())
    return dict(ramp_lag_s=ramp, reversal_delay_s=reversal,
                continued_old_direction_deg=float(np.degrees(travel)),
                fixed_joint_line_peak_phase_spread=spread, fixed_step_max_fractional_overshoot=overshoot,
                fixed_target_with_0p001rad_noise_output_std_deg=np.degrees(np.std(samples, axis=0)).tolist())


def load_episode(episode, telemetry):
    with h5py.File(episode) as f:
        s = f['streams/state']
        start, end = int(f.attrs['start_mono_ns']), int(f.attrs['end_mono_ns'])
        d = dict(meta=json.loads(f.attrs['controller_live']), ns=s['t_mono_ns'][:],
                 q=s['obs/qpos'][:, :6], velocity=s['obs/qvel'][:, :6], target=s['action/qpos'][:, :6],
                 recorded=s['cmd/qpos'][:, :6], recorded_v=s['cmd/vel_ff'][:], recorded_ff=s['cmd/tau_ff'][:],
                 following=s['flags/clutch_active'][:].astype(bool), frozen=s['flags/frozen'][:].astype(bool),
                 returning=s['flags/returning'][:].astype(bool), valid=s['target/valid'][:].astype(bool),
                 goal=s['target/ee_pos'][:], quat=s['target/ee_quat'][:])
    if d['meta']['gravity_ff_scale'] != 0:
        raise ValueError('Only disabled-gravity-feedforward episodes are supported')
    with telemetry.open() as source:
        next(source)
        rows = [r for r in csv.DictReader(source) if start-50_000_000 <= int(r['t_mono_ns']) <= end+50_000_000]
    stamps = np.array([int(r['t_mono_ns']) for r in rows], dtype=np.int64)
    nearest = np.searchsorted(stamps, d['ns']).clip(0, len(stamps)-1)
    left = np.maximum(nearest-1, 0)
    nearest = np.where(abs(stamps[left]-d['ns']) < abs(stamps[nearest]-d['ns']), left, nearest)
    if max(abs(stamps[nearest]-d['ns'])) > 15_000_000:
        raise ValueError('Telemetry cannot be matched within 15ms')
    d['dt'] = np.array([float(rows[i]['dt']) for i in nearest])
    d['motion'] = np.array([bool(int(rows[i]['tracking_motion_requested'])) for i in nearest])
    d['t'] = (d['ns']-start)/1e9
    return d


def controller(d, name):
    m = d['meta']
    jc = JointController(6, kp=m['kp'], kd=m['kd'], ki=m['ki'], vmax=m['shaper_vmax'][0],
        omega=m['shaper_omega'], amax=m['shaper_amax'], jmax=m['shaper_jmax'],
        smooth_velocity_limit=True, dynamic_friction_rate=m['dynamic_friction_rate_nm_s'],
        friction_comp=m['friction_comp'], friction_fc=m['friction_fc'], friction_ke=m['friction_ke'],
        friction_kv=m['friction_kv'], friction_rate=m['friction_rate'], rest_gate_enable=m['rest_gate'],
        integral_deadband=m['integral_deadband_rad'], hold_release_rate=m['hold_release_rate_nm_s'],
        enable_hold_transfer=m['hold_transfer'], joint_lower=C.ARM_LOWER, joint_upper=C.ARM_UPPER,
        continuous_limit_guard=True)
    jc.shaper = make_shaper(name, m['shaper_vmax'], m['shaper_amax'], m['shaper_jmax'],
                            m['shaper_omega'], C.ARM_LOWER, C.ARM_UPPER)
    jc.reset(d['recorded'][0])
    jc.hold_bias = np.array(m['hold_bias_nm'], float)
    jc._fric_static = d['recorded_ff'][0]-jc.hold_bias
    jc._last_command = Command(d['recorded'][0].copy(), d['recorded_v'][0].copy(),
                               jc.kp.copy(), jc.kd.copy(), d['recorded_ff'][0].copy())
    return jc


def replay(d, name, targets, model):
    jc = controller(d, name)
    handoffs = []
    def handoff(i, kind, action):
        raw = (jc.hold_bias + jc.kp*(jc._last_command.pos-np.clip(d['q'][i], C.ARM_LOWER, C.ARM_UPPER))
               + jc._fric_static + jc.limit_guard_correction)
        action(d['q'][i])
        handoffs.append(dict(time_s=float(d['t'][i]), kind=kind,
                             saturated=bool(jc.hold_bias_saturated),
                             requested_bias_nm=raw.tolist(), accepted_bias_nm=jc.hold_bias.tolist(),
                             bias_clipped_nm=(raw-jc.hold_bias).tolist()))
    p, v, a, endpoint_v, torque = [d['recorded'][0].copy()], [d['recorded_v'][0].copy()], [np.zeros(6)], [np.zeros(6)], [d['recorded_ff'][0].copy()]
    cost, emergencies, fallback, hold_saturation = [], [], [], []
    for i in range(1, len(d['t'])):
        before = bool((d['following'][i-1] and not d['frozen'][i-1]) or d['returning'][i-1])
        now = bool((d['following'][i] and not d['frozen'][i]) or d['returning'][i])
        if before and not now:
            handoff(i, 'release', jc.enter_hold)
        elif now and not before:
            handoff(i, 'resume', jc.resume_tracking)
        jc.set_tracking_motion(bool(d['returning'][i] or (now and d['motion'][i])))
        begin = time.perf_counter_ns()
        cmd = jc.step(targets[i], d['q'][i], float(d['dt'][i]), d['velocity'][i])
        cost.append((time.perf_counter_ns()-begin)/1e6)
        p.append(cmd.pos.copy());v.append(cmd.vel.copy());a.append(jc.shaper.a.copy())
        endpoint_v.append(jc.shaper.v.copy());torque.append(cmd.tau.copy())
        emergencies.append(jc.limit_guard_emergency)
        hold_saturation.append(jc.hold_bias_saturated)
        fallback.append(bool(getattr(jc.shaper, 'last_diagnostic', {}).get('fallback', False)))
    p, v, a, endpoint_v, torque = map(np.asarray, (p, v, a, endpoint_v, torque))
    active = d['following'] & ~d['frozen'] & ~d['returning'] & d['valid']
    continuous = active[1:] & active[:-1]
    av = (endpoint_v[1:]-endpoint_v[:-1])/d['dt'][1:, None]
    jerk = (a[1:]-a[:-1])/d['dt'][1:, None]
    data = model.createData()
    idx = [model.joints[model.getJointId(n)].idx_q for n in C.ARM_JOINT_NAMES]
    frame = model.getFrameId(C.TCP_FRAME_NAME)
    xyz, angle = [], []
    for i, pos in enumerate(p):
        q = pin.neutral(model);q[idx] = pos
        pin.forwardKinematics(model, data, q);pin.updateFramePlacements(model, data)
        pose = data.oMf[frame]
        xyz.append(pose.translation.copy())
        angle.append(np.degrees(np.linalg.norm(pin.log3(pose.rotation.T @ tf.quaternion_matrix(d['quat'][i])[:3, :3]))))
    xyz = np.asarray(xyz)
    end = np.minimum(np.searchsorted(d['t'], d['t']+.24), len(p)-1)
    bad = np.r_[0, np.cumsum(~active)]
    good = (bad[end+1]-bad[np.arange(len(p))] == 0) & (d['t'][end]-d['t'] >= .20)
    goal_delta, reference_delta = d['goal'][end]-d['goal'], xyz[end]-xyz
    direction_valid = good & (np.linalg.norm(goal_delta, axis=1) > .005) & (np.linalg.norm(reference_delta, axis=1) > .005)
    opposite = direction_valid & (np.einsum('ij,ij->i', goal_delta, reference_delta) < 0)
    limits = d['meta']
    numerical = dict(nonfinite=int(np.sum(~np.isfinite(np.c_[p, v, a, torque]))),
        physical_reference_bound_violations=int(np.any((p < C.ARM_LOWER-1e-9) | (p > C.ARM_UPPER+1e-9), axis=1).sum()),
        velocity_limit_violations=int(np.any(abs(v) > np.array(limits['shaper_vmax'])+1e-8, axis=1).sum()),
        endpoint_acceleration_limit_violations=int(np.any(abs(a[active]) > np.array(limits['shaper_amax'])+1e-7, axis=1).sum()),
        velocity_delta_acceleration_limit_violations=int(np.any(abs(av[continuous]) > np.array(limits['shaper_amax'])+1e-7, axis=1).sum()),
        endpoint_jerk_limit_violations=int(np.any(abs(jerk[continuous]) > np.array(limits['shaper_jmax'])+1e-5, axis=1).sum()),
        emergency_rows=int(sum(emergencies)))
    report = dict(numerical=numerical, constraints_passed=all(v == 0 for v in numerical.values()),
        reference_position_error_mm_p50_p95_max=np.percentile(np.linalg.norm(xyz[active]-d['goal'][active], axis=1)*1000, [50,95,100]).tolist(),
        reference_rotation_error_deg_p50_p95_max=np.percentile(np.asarray(angle)[active], [50,95,100]).tolist(),
        max_discrete_velocity_disagreement=float(abs(np.diff(p, axis=0)/d['dt'][1:, None]-v[1:])[continuous].max()),
        reference_vs_recorded_feedback_error_deg_p95=np.percentile(np.degrees(abs(p[active]-d['q'][active])), 95, axis=0).tolist(),
        peak_ff_payload_nm=abs(torque).max(axis=0).tolist(),
        hold_bias_saturated_rows=int(sum(hold_saturation)),
        handoff_count=len(handoffs), saturated_handoff_count=sum(x['saturated'] for x in handoffs),
        handoffs=handoffs,
        fallback_rows=int(sum(fallback)), runtime_ms_p50_p95_max=np.percentile(cost, [50,95,100]).tolist())
    return report, dict(p=p, v=v, a=a, endpoint_v=endpoint_v, torque=torque, tcp=xyz,
                         direction_valid=direction_valid, opposite=opposite)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--deps-dir', type=Path)
    ap.add_argument('--episode', type=Path, required=True)
    ap.add_argument('--telemetry', type=Path, required=True)
    ap.add_argument('--ik-replay', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--variants', nargs='+', choices=VARIANTS, default=VARIANTS)
    args = ap.parse_args()
    if 'baseline' not in args.variants:
        ap.error('--variants must include baseline')
    if args.deps_dir:
        sys.path.insert(0, str(args.deps_dir.resolve()))
    import ruckig
    d = load_episode(args.episode, args.telemetry)
    input_variants = [('recorded_ik', d['target'])]
    if args.ik_replay:
        guarded = d['target'].copy()
        ik = np.load(args.ik_replay)
        rows = np.searchsorted(d['ns'], ik['t_mono_ns'])
        if not np.array_equal(d['ns'][rows], ik['t_mono_ns']):
            raise ValueError('IK replay absolute timestamps differ')
        guarded[rows] = ik['sequential_candidate']
        input_variants.append(('guarded_ik', guarded))
    model = pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH)
    stats, arrays, experiments = {}, dict(t=d['t'], goal=d['goal']), {}
    for name in args.variants:
        experiments[name] = synthetic(name)
    for input_name, targets in input_variants:
        stats[input_name] = {}
        outputs = {}
        for name in args.variants:
            try:
                report, output = replay(d, name, targets, model)
            except RuntimeError as error:
                stats[input_name][name] = dict(constraints_passed=False, error=str(error))
                continue
            stats[input_name][name], outputs[name] = report, output
            for key, value in output.items():
                arrays[f'{input_name}_{name}_{key}'] = value
        base = outputs['baseline']
        for name, output in outputs.items():
            common = base['direction_valid'] & output['direction_valid']
            stats[input_name][name]['paired_direction_windows'] = dict(
                common=int(common.sum()), baseline=int((base['opposite'] & common).sum()),
                candidate=int((output['opposite'] & common).sum()))
    sources = [Path(C.DEFAULT_REAL_URDF_PATH), Path(__file__),
               Path(__file__).resolve().parents[1]/'rebot_b601_teleop/synchronized_reference_shaper.py']
    report = dict(source=str(args.episode), states=len(d['t']),
        motion_limits={k: d['meta'][k] for k in ('shaper_vmax','shaper_amax','shaper_jmax','shaper_omega')},
        omega_applies_to=['baseline','causal_lead'], ruckig_version=ruckig.__version__,
        synthetic=experiments, recorded=stats,
        all_numerical_constraints_passed=all(s['constraints_passed'] for group in stats.values() for s in group.values()),
        adaptive_filter_configuration=dict(min_tau_s=.04, max_tau_s=.2,
            velocity_estimator_tau_s=.1, speed_scale_rad_s=.05,
            speed_source='maximum absolute causally estimated target-joint velocity; no button or measured-state interpolation'),
        source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        hardware_validated=False, load_support_validated=False, runtime_selected=False,
        references=['https://github.com/pantor/ruckig','https://docs.ruckig.com/namespaceruckig.html'],
        limitations=[
            'All methods use identical v/a/j limits; no physical feedback is changed or interpolated.',
            'Recorded feedback, control timing and hold/motion-intent history are fixed. These are reference-generation results only.',
            'All comparisons start from the same first recorded position with zero generated velocity/acceleration; this is not full closed-loop reconstruction.',
            'Static-bias handoff saturation is a fixed-feedback stress test. Faster candidate references can reach the unchanged support-transfer budget; numerical trajectory bounds do not validate load support.',
            'Endpoint derivatives and command-position finite differences are distinguished. Fast-stop resets are excluded from continuous derivative statistics.',
            'Phase synchronization gives a joint-space line only when compatible; it can fall back to time synchronization, and does not guarantee a Cartesian line or actual multi-axis tracking.',
            'Ruckig is installed only in a temporary isolated analysis directory. No runtime dependency or profile was changed.'])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    np.savez_compressed(args.output/'comparison_arrays.npz', **arrays)
    print(json.dumps(report, indent=2))
    return int(not report['all_numerical_constraints_passed'])


if __name__ == '__main__':
    raise SystemExit(main())

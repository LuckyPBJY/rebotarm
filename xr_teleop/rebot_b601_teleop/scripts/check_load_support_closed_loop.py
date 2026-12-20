#!/usr/bin/env python3
"""Conditional mathematical load-support fixtures, NOT physical validation.

Fixed assumed inertias/damping/friction and URDF gravity scaled by0.85..1.15.
No robot/XR imports and no changes to simulation assets or runtime parameters.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pinocchio as pin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.gravity_ff import GravityFF
from rebot_b601_teleop.joint_controller import JointController
from rebot_b601_teleop.continuous_load_support import ContinuousLoadJointController


class OfflineController(JointController):
    def __init__(self, model, **kw):
        super().__init__(**kw)
        self.offline_gravity_model = model

    def _gravity_torque(self, q):
        return self.gravity_ff_mask*self.offline_gravity_model.torque(q)


def run(model, true_gravity_scale, compensated, *, continuous_integration=False, synchronized=False):
    options = dict(n=6, kp=33, kd=[20,20,20,2,2,2], ki=0, vmax=.6,
        amax=[1.5]*3+[1.25]*3, jmax=[100.]*3+[50.]*3, omega=7.5,
        smooth_velocity_limit=True, dynamic_friction_rate=4., enable_hold_transfer=True,
        continuous_limit_guard=True, joint_lower=C.ARM_LOWER, joint_upper=C.ARM_UPPER)
    if continuous_integration and compensated:
        jc = ContinuousLoadJointController(model, gravity_mask=[0,1,1,1,0,0], **options)
    else:
        jc = OfflineController(model, gravity_ff_scale=1. if compensated else 0.,
                               gravity_ff_mask=[0,1,1,1,0,0], **options)
    if synchronized:
        from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper
        jc.shaper = SynchronizedReferenceShaper(jc.shaper.vmax,jc.shaper.amax,jc.shaper.jmax,
            omega=7.5,lower=C.ARM_LOWER,upper=C.ARM_UPPER,synchronization='time',
            target_filter_tau=.04,target_filter_tau_max=.2)
    start = np.array([.3294, -2.47292, -2.61368, 1.2171, -.48009, -.66091])
    q, v = start.copy(), np.zeros(6)
    inertia = np.array([.35,.8,.45,.08,.04,.03])
    viscous = np.array([.1,.3,.2,.05,.03,.03])
    friction = np.array([.2,.8,.5,.1,.04,.04])
    mask = np.array([0,1,1,1,0,0])
    peak = np.array([27,27,27,7,7,7])
    jc.reset(q)
    history, last_mode, release_checks = [], True, []
    stop_anchor = None
    startup_support_s = 8. if continuous_integration else 0.
    for i in range(600+int(startup_support_s/.02)):
        t = i*.02-startup_support_s
        following = not (4. <= t < 6.)
        if last_mode and not following:
            before_g = jc.gravity_ff_scale*jc._gravity_torque(q)
            before_support = jc.hold_bias+jc.kp*(jc._last_command.pos-q)+jc._fric_static+jc.limit_guard_correction
            jc.enter_hold(q)
            after_g = jc.gravity_ff_scale*jc._gravity_torque(q)
            np.testing.assert_allclose(before_g, after_g, atol=1e-12)
            if not jc.hold_bias_saturated:
                np.testing.assert_allclose(jc.hold_bias, before_support, atol=1e-10)
            stop_anchor = q.copy()
        elif following and not last_mode:
            jc.resume_tracking(q)
        last_mode = following
        moving = following and (1. <= t < 4. or t >= 6.4)
        jc.set_tracking_motion(moving)
        phase = np.clip((t-1.)/2., 0., 1.) if t < 4. else np.clip(1.-(t-6.4)/2., 0., 1.)
        target = start+phase*np.array([.04,.12,.08,-.06,.02,.02])
        if not following:
            target = stop_anchor
        cmd = jc.step(target, q, .02, v)
        if not following:
            np.testing.assert_allclose(cmd.vel, 0., atol=1e-12)
            release_checks.append(True)
        history.append(dict(t=t, q=q.copy(), p=cmd.pos.copy(), v=v.copy(),
                            hold_bias=jc.hold_bias.copy(), ff=cmd.tau.copy(),
                            saturated=jc.hold_bias_saturated))
        if t < 0:
            # Same explicit external-support condition for BOTH comparisons.
            # It models supervised startup, not autonomous support acquisition.
            q = start.copy();v[:] = 0.
            continue
        # Unchanged assumed plant for the two controller comparisons. Motor-side
        # damping uses the effective protocol gains. The plant is not identified
        # from the log and cannot predict the real arm's tracking or vibration.
        for _ in range(20):
            applied = np.clip(cmd.kp*(cmd.pos-q)+np.clip(cmd.kd,0,5)*(cmd.vel-v)+cmd.tau, -peak, peak)
            gravity = true_gravity_scale*mask*model.torque(q)
            acceleration = (applied-gravity-viscous*v-friction*np.tanh(v/.015))/inertia
            v += acceleration*.001
            q += v*.001
        if not np.isfinite(np.r_[q,v]).all():
            raise AssertionError('Nonfinite mathematical plant state')
    error = np.array([x['p']-x['q'] for x in history])
    evaluated = np.array([x['t'] >= 0. for x in history])
    tail = np.array([x['t'] >= 9. for x in history])
    return dict(true_gravity_scale=true_gravity_scale, gravity_compensation=compensated,
                reference_error_deg_p95=np.degrees(np.percentile(abs(error[evaluated]),95,axis=0)).tolist(),
                settled_error_deg=np.degrees(np.mean(error[tail],axis=0)).tolist(),
                hold_bias_peak_nm=abs(np.array([x['hold_bias'] for x in history])).max(axis=0).tolist(),
                handoff_saturated_samples=sum(x['saturated'] for x in history),
                fast_stop_command_checks=len(release_checks),startup_support_assumed_s=startup_support_s)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidate', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--continuous-integration', action='store_true')
    ap.add_argument('--deps-dir',type=Path,help='Also keep the synchronized shaper used in the latest hardware test')
    args = ap.parse_args()
    if args.deps_dir:sys.path.insert(0,str(args.deps_dir.resolve()))
    # The ordinary loader MUST continue rejecting this offline candidate.
    try:
        GravityFF(args.candidate)
    except ValueError as error:
        if 'not been validated' not in str(error):
            raise
    else:
        raise AssertionError('Offline model unexpectedly passed hardware validation gate')
    model = GravityFF(args.candidate, allow_unvalidated=True)
    native = pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH);data = native.createData()
    rng = np.random.default_rng(71)
    for _ in range(100):
        q = rng.uniform(C.ARM_LOWER+.1, C.ARM_UPPER-.1)
        np.testing.assert_allclose(model.torque(q), pin.computeGeneralizedGravity(native,data,np.r_[q,0.,0.])[:6], atol=1e-10)
    results = [run(model, scale, enabled,continuous_integration=args.continuous_integration,
                   synchronized=bool(args.deps_dir)) for scale in (.85,1.,1.15) for enabled in (False,True)]
    for scale in (.85,1.,1.15):
        before, after = [r for r in results if r['true_gravity_scale']==scale]
        assert after['reference_error_deg_p95'][1] < before['reference_error_deg_p95'][1]
        assert after['reference_error_deg_p95'][2] < before['reference_error_deg_p95'][2]
    report = dict(source=str(args.candidate), candidate_sha256=hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
        results=results, gravity_identity_cases=100, model_gate_rejects_unvalidated=True,
        continuous_integration=args.continuous_integration,synchronized_shaper=bool(args.deps_dir),
        hardware_validated=False, runtime_changed=False,
        limitations=['Mathematical plant uses assumed inertia/damping/friction, not a real-arm identification.',
                     'Gravity mismatch0.85..1.15 is a stress fixture; reduced error is not physical acceptance.',
                     'Continuous-integration fixtures assume external support during the same first8seconds for both controllers; errors are assessed after that startup interval.',
                     'Reference speed zero and continuous supporting torque at release are tested separately from physical stopping distance.',
                     'No physical robot commands or simulation-asset changes.'])
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

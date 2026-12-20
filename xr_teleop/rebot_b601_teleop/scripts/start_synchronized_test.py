#!/usr/bin/env python3
"""Preflight and launch the explicitly requested supervised real-arm test."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys

from start_recording import PACKAGE, ROOT, PROFILES, check_profile


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--deps-dir', type=Path, required=True)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--base-camera-only', action='store_true', help='Explicit controller test with base camera; not a complete dual-camera training capture.')
    ap.add_argument('--load-model', type=Path, help='Optional continuous-load candidate; no change to ordinary profiles.')
    ap.add_argument('--progress-candidate',action='store_true',help='Opt-in task-direction reference and per-joint load residual; offline candidate, not a live tuning switch.')
    ap.add_argument('--friction-model',type=Path,help='Optional identified J2/J3 friction and carried-friction transfer candidate.')
    ap.add_argument('--feedback-batch',action='store_true',help='Explicit ordered native feedback candidate; rejects unsupported SDK before opening devices.')
    ap.add_argument('--feedback-sdk-library',type=Path,help='Optional isolated candidate library; does not install or replace the existing SDK.')
    ap.add_argument('--feedback-timeout-ms',type=float,default=4.)
    ap.add_argument('--feedback-skew-ms',type=float,default=2.)
    ap.add_argument('--feedback-total-timeout-ms',type=float,help='Opt-in whole-group retry once inside this shared host budget, at most20ms.')
    ap.add_argument('--supervised-model-validation', action='store_true', help='Explicit supervised experiment with an offline-only model; never marks it hardware validated.')
    args = ap.parse_args()
    if args.supervised_model_validation and args.load_model is None:
        ap.error('--supervised-model-validation requires --load-model')
    if args.progress_candidate and args.load_model is None:
        ap.error('--progress-candidate requires --load-model')
    if args.friction_model and not args.progress_candidate:
        ap.error('--friction-model requires --progress-candidate')
    if args.feedback_sdk_library is not None and not args.feedback_batch:
        ap.error('--feedback-sdk-library requires --feedback-batch')
    if args.feedback_total_timeout_ms is not None and not args.feedback_batch:
        ap.error('--feedback-total-timeout-ms requires --feedback-batch')
    profile_path = PROFILES['tcp_limit_guard']
    profile = json.loads(profile_path.read_text())
    changed = check_profile(profile)
    if changed:
        ap.error('Runtime source fingerprints changed: '+', '.join(changed))
    deps = args.deps_dir.resolve()
    sys.path.insert(0, str(deps))
    import ruckig
    if ruckig.__version__ != '0.19.4':
        ap.error('Offline-checked optional dependency is ruckig0.19.4')
    feedback_info=None
    if args.feedback_batch:
        import ctypes
        sys.path.insert(0,str(PACKAGE))
        from rebot_b601_teleop.feedback_acquisition import NativeFeedbackReader
        library=ctypes.CDLL(str(args.feedback_sdk_library.resolve())) if args.feedback_sdk_library else None
        reader=NativeFeedbackReader(timeout_s=args.feedback_timeout_ms/1000,
            maximum_skew_s=args.feedback_skew_ms/1000,_lib=library,
            total_timeout_s=None if args.feedback_total_timeout_ms is None else args.feedback_total_timeout_ms/1000)
        feedback_info={**reader.describe(),'hardware_validated':False}
        if not feedback_info['library_path'] or not feedback_info['library_sha256']:
            ap.error('Feedback candidate requires a resolvable library file and fingerprint')
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    telemetry = PACKAGE/'logs'/f'sync_test_{stamp}.csv'
    notes = profile['record_notes']+' Supervised sync time/adaptive40-200ms test. IK step guard disabled. Starts frozen; X toggles freeze; A only freezes. 70percent support-budget threshold is diagnostic-only; no extra amplitude envelope or load-warning freeze. Existing physical joint guards and command-payload limits retained. Fixed-feedback replay found support-handoff saturation; physical response unvalidated.'
    load_info = None
    friction_info = None
    entry = 'teleop_synchronized_test.py'
    if args.load_model:
        sys.path.insert(0, str(PACKAGE))
        from rebot_b601_teleop.gravity_ff import GravityFF
        model_path = args.load_model.resolve()
        # Preflight checks only the mathematical schema/fingerprint. The live
        # launch still requires validation or an explicitly selected experiment.
        GravityFF(model_path, allow_unvalidated=True)
        model_data = json.loads(model_path.read_text())
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        load_info = dict(path=str(model_path), sha256=digest,
            hardware_validated=model_data.get('validated_for_hardware') is True,
            supervised_model_validation=args.supervised_model_validation,
            gravity_mask=[0,1,1,1,0,0], startup_rate_nm_s=2., minimum_startup_s=1.,
            residual_retirement='measured_pose_departure_only')
        load_info.update(xr_motion_gate=False, target_input='completed_robot_joint_target',
                         stop_policy='explicit_enter_hold_latched_until_resume')
        entry = 'teleop_load_support_test.py'
        notes = ('Supervised continuous-load candidate: current-posture gravity active in tracking/hold/resume, '
                 'J2/J3/J4; startup blend2Nm/s with minimum1s. Only residual support is transferred; '
                 'residual retirement uses measured pose, not XR buttons. Last valid gravity is retained on a model fault. '
                 'Resume accepts new robot targets without XR motion callbacks or a movement threshold. '
                 'Explicit stops latch until resume; repeated normal targets settle through the shaper. '
                 'XR adapter publishes fresh completed targets and anchors each new engagement to measured joints. '
                 'Same kp/kd/ki, velocity/acceleration/jerk limits and synchronized time/adaptive40-200ms shaper '
                 'as the prior synchronized test. IK step guard disabled. Starts frozen; X unlocks after support ready; '
                 'A only freezes. No additional amplitude limit. Support warning is diagnostic-only. '
                 f'Model sha256={digest}; hardware_validated={load_info["hardware_validated"]}; '
                 f'explicit_supervised_validation={args.supervised_model_validation}.')
        load_info['progress_candidate']=args.progress_candidate
        if args.progress_candidate:
            load_info['residual_retirement']='per_joint_measured_load_during_reference_progress'
            load_info['progress_version']=3
            from rebot_b601_teleop.pose_error_ik import DEFAULT_REGULARIZATION, DEFAULT_SECONDARY_WEIGHT, DEFAULT_SECONDARY_ERROR_SCALE
            load_info['ik_policy']='pose_error_descent_with_error_scaled_secondary_task'
            load_info['ik_qp_regularization']=DEFAULT_REGULARIZATION
            load_info['ik_secondary_weight_max']=DEFAULT_SECONDARY_WEIGHT
            load_info['ik_secondary_error_scale']=DEFAULT_SECONDARY_ERROR_SCALE
            load_info['velocity_feedback']='mass_modal_velocity_error_first_three_axes'
            notes+=' PROGRESS CANDIDATE V3: retains V2 task-direction reference, reference-gated residual support and first-three-axis modal velocity feedback. Manipulability weight is0.03*pose_error_squared/(pose_error_squared+0.05^2), zero at a satisfied target; QP joint-velocity regularization0.001. Nonlinear pose-error descent is validated; failed solves roll back. XR engagement seeds joint/Cartesian references from one feedback snapshot; IK warm starts its own published target. Repeated Cartesian goals can finish validated convergence. No input deadband or additional amplitude limit. Existing gains and trajectory limits retained. Hardware unvalidated.'
    if args.friction_model:
        from rebot_b601_teleop.motion_friction import load_motion_friction
        launch_args=profile['launch_args'];urdf=launch_args[launch_args.index('--urdf-path')+1]
        friction,friction_info=load_motion_friction(args.friction_model.resolve(),urdf,allow_unvalidated=True)
        friction_info.update(friction.describe())
        load_info['progress_version']=(6 if friction.rate_policy!='velocity_envelope' else
                                       5 if any(friction.load_coefficient) else 4)
        notes+=(' V4 identified kinetic-friction candidate: J2/J3 only, Coulomb coefficients'
                f'{friction.coulomb.tolist()}Nm, coverage{friction.coverage}, dynamic-rate{friction.rate}Nm/s, '
                f'carried-friction-transfer-rate{friction.transfer_rate}Nm/s. Direction-consistent carried friction '
                'is separated from load residual and replaced by motion assist before measured breakaway. '
                'Same-direction inherited friction consumes the same assist budget; explicit stops remove dynamic assist immediately. '
                'No button-dependent torque law, gain changes or new movement-amplitude limit. Hardware unvalidated.')
        if any(friction.load_coefficient):
            notes+=(' V5 load-dependent friction: Fc(q)=Fc0+load_coefficient*abs(nominal_URDF_gravity(q)); '
                    f'load_coefficient={friction.load_coefficient.tolist()}. The load feature is independent of fitted gravity FF. '
                    'Carried friction retirement includes the already-transferred static share; a fixed reference retains support. '
                    'Effective coefficients, nominal loads and transfer states are logged with full precision. Hardware unvalidated.')
        if friction.rate_policy=='force_slew_zero_velocity_reset':
            notes+=(' V6 explicit friction policy: force_slew_zero_velocity_reset. The force budget builds '
                    'by at most rate*dt once per control tick after the current reference is available; '
                    'zero reference velocity clears the motion term immediately. Carried support is '
                    'retired against this same current-frame budget. No follow-button input. '
                    'This model is an offline candidate; conditional improvement is not hardware acceptance.')
    if args.base_camera_only:
        notes += ' BASE CAMERA ONLY: wrist D405 not enumerated. This is a controller test, NOT a complete dual-camera training episode.'
    if feedback_info:
        notes+=' Ordered feedback batch v1: host decoder cache sequence/time bounds, no state interpolation. Incomplete feedback latches supported hold; SDK and physical tracking remain hardware-unvalidated.'
    command = [sys.executable, '-u', str(PACKAGE/'scripts'/entry),
               *profile['launch_args'], '--telemetry-path', str(telemetry),
               '--task-text', 'supervised synchronized trajectory test', '--record-notes', notes]
    if args.base_camera_only:
        command.append('--no-camera2')
    if load_info:
        command += ['--load-model', load_info['path'], '--expected-load-model-hash', load_info['sha256']]
        if args.supervised_model_validation:
            command.append('--supervised-model-validation')
        if args.progress_candidate:command.append('--progress-candidate')
    if friction_info:
        command+=['--friction-model',friction_info['path'],'--expected-friction-model-hash',friction_info['sha256']]
    if feedback_info:
        command+=['--feedback-batch','--feedback-timeout-ms',str(args.feedback_timeout_ms),
                  '--feedback-skew-ms',str(args.feedback_skew_ms),'--feedback-sdk-hash',feedback_info['library_sha256']]
        if args.feedback_total_timeout_ms is not None:command+=['--feedback-total-timeout-ms',str(args.feedback_total_timeout_ms)]
    extra = ['rebot_b601_teleop/hardware_lifecycle.py','rebot_b601_teleop/mit_delivery.py',
             'rebot_b601_teleop/synchronized_reference_shaper.py',
             'rebot_b601_teleop/supervised_sync_test.py', 'scripts/teleop_synchronized_test.py',
             'scripts/start_synchronized_test.py']
    if load_info:
        extra += ['rebot_b601_teleop/continuous_load_support.py',
                  'rebot_b601_teleop/continuous_load_test.py','scripts/teleop_load_support_test.py']
        if args.progress_candidate:
            extra+=['rebot_b601_teleop/task_space_reference_shaper.py','rebot_b601_teleop/modal_velocity_feedback.py',
                    'rebot_b601_teleop/pose_error_ik.py']
    if friction_info:extra+=['rebot_b601_teleop/motion_friction.py']
    if feedback_info:extra+=['rebot_b601_teleop/feedback_acquisition.py','rebot_b601_teleop/feedback_record.py']
    manifest = dict(profile=str(profile_path.relative_to(ROOT)), source_sha256={
        **profile['source_sha256'], **{str((PACKAGE/p).relative_to(ROOT)):hashlib.sha256((PACKAGE/p).read_bytes()).hexdigest() for p in extra}},
        dependency=ruckig.__version__, dependency_path=ruckig.__file__, telemetry=str(telemetry),
        camera_scope='base_only_controller_test' if args.base_camera_only else 'dual_camera',
        continuous_load_support=load_info,
        identified_friction=friction_info,
        feedback_acquisition=feedback_info,
        live_launch_allowed=(load_info is None or load_info['hardware_validated'] or args.supervised_model_validation)
            and (friction_info is None or friction_info['hardware_validated'] or args.supervised_model_validation)
            and (feedback_info is None or args.supervised_model_validation),
        status='Explicitly requested supervised real-arm test; hardware validation pending')
    print(json.dumps(manifest, indent=2), flush=True)
    display_command=(['env','MOTORBRIDGE_LIB='+feedback_info['library_path'],*command] if feedback_info else command)
    print(shlex.join(display_command), flush=True)
    if args.dry_run:
        return
    if not manifest['live_launch_allowed']:
        ap.error('Load model is not hardware validated; live launch refused. A supervised validation experiment must be explicitly selected.')
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            argv = path.read_bytes().split(b'\0')
        except (OSError, ProcessLookupError):
            continue
        if argv and b'python' in Path(os.fsdecode(argv[0])).name.encode() and any(
                Path(os.fsdecode(a)).name in ('teleop_real.py','teleop_synchronized_test.py','teleop_load_support_test.py') for a in argv[1:] if a):
            ap.error(f'Controller already running: PID{path.parent.name}')
    telemetry.parent.mkdir(exist_ok=True)
    telemetry.with_suffix('.manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    env = os.environ.copy()
    if feedback_info:env['MOTORBRIDGE_LIB']=feedback_info['library_path']
    env['PYTHONPATH'] = str(deps)+(os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    os.chdir(PACKAGE)
    os.execve(sys.executable, command, env)


if __name__ == '__main__':
    main()

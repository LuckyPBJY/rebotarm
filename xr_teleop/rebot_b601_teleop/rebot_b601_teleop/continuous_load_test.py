"""Dedicated supervised load-support entry. Never selected by normal profiles."""
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import meshcat.transformations as tf

from . import config as C
from .continuous_load_support import ContinuousLoadJointController
from .gravity_ff import GravityFF
from .supervised_sync_test import SupervisedSyncTestController


@dataclass(frozen=True)
class CompletedArmInput:
    active: bool
    target: np.ndarray
    goal: np.ndarray
    completed_ns: int
    feedback_sequence: int

    def __iter__(self):return iter((self.active,self.target))
    def __getitem__(self,index):return (self.active,self.target)[index]


def replace_joint_controller(old, model, *, progress_candidate=False, motion_friction=None,
                             tracking_response=False,coordinated_execution=False):
    """Preserve the exact existing reference generator, gains and limits."""
    if old._last_command is not None or any(abs(old.hold_bias) > 1e-12) or any(abs(old.integ) > 1e-12):
        raise ValueError('Install continuous-load support before enable; active controllers cannot be replaced')
    integral_ratio = float(old.tau_max[0]/old.command_tau_limit[0])
    if not all(abs(old.tau_max-old.command_tau_limit*integral_ratio) < 1e-12):
        raise ValueError('Unsupported nonuniform integral-limit ratio')
    feedback=None
    inertia=None
    task_feedback=None
    if coordinated_execution:
        if (not tracking_response or motion_friction is None
                or not getattr(motion_friction,'guard_consistent_baseline',False)
                or not getattr(motion_friction,'reference_only',False)):
            raise ValueError('Coordinated execution requires tracking response, consistent friction guards and reference-only friction')
        from .task_velocity_feedback import TaskVelocityFeedback
        task_feedback=TaskVelocityFeedback(model.model)
        from .equilibrium_motion_ff import EquilibriumMotionFeedforward
    if tracking_response:
        if not progress_candidate:raise ValueError('Tracking response requires the progress controller')
        from .inertial_feedforward import InertialFeedforward
        inertia=InertialFeedforward(model.model)
    if progress_candidate:
        from .modal_velocity_feedback import ModalVelocityFeedback
        feedback=ModalVelocityFeedback(model.model)
    new = ContinuousLoadJointController(model, gravity_mask=(0,1,1,1,0,0),
        residual_metric='reference_gated_joint_load' if progress_candidate else 'global_pose',
        velocity_feedback=feedback,
        motion_friction=motion_friction,
        inertial_feedforward=inertia,
        **({'task_velocity_feedback':task_feedback,
            'equilibrium_motion_ff':EquilibriumMotionFeedforward(),
            'reference_velocity_mode':'endpoint'} if task_feedback is not None else {}),
        kp=old.kp.copy(), kd=old.kd.copy(), ki=old.ki.copy(),
        vmax=old.shaper_vmax, omega=old.shaper.omega.copy(),
        amax=old.shaper.amax.copy(), jmax=old.shaper.jmax.copy(),
        tau_max=old.command_tau_limit.copy(), integral_limit_ratio=integral_ratio,
        integral_deadband=old.integral_deadband,
        rest_gate_enable=old.rest_gate_enable, rest_v=old.rest_v, rest_v_cmd=old.rest_v_cmd,
        rest_delay=old.rest_delay, rest_ki_scale=old.rest_ki_scale, rest_ramp=old.rest_ramp,
        friction_comp=old.friction_comp, friction_fc=old.friction_fc.copy(),
        friction_ke=old.friction_ke, friction_eps_e=old.friction_eps_e,
        friction_kv=old.friction_kv, friction_eps_v=old.friction_eps_v,
        friction_rate=old.friction_rate, dynamic_friction_rate=old.dynamic_friction_rate,
        joint_lower=old.joint_lower.copy(), joint_upper=old.joint_upper.copy(),
        limit_margin=old.limit_margin, limit_lead_max=old.limit_lead_max,
        use_shaper=old.use_shaper, substeps=old.substeps,
        enable_hold_transfer=old.enable_hold_transfer, hold_release_rate=old.hold_release_rate,
        smooth_velocity_limit=old.smooth_velocity_limit, continuous_limit_guard=old.continuous_limit_guard)
    new.shaper = old.shaper
    if progress_candidate:
        from .task_space_reference_shaper import TaskSpaceReferenceShaper
        previous=old.shaper
        if not hasattr(previous,'synchronization'):
            raise ValueError('Progress candidate requires the synchronized reference baseline')
        new.shaper=TaskSpaceReferenceShaper(previous.vmax,previous.amax,previous.jmax,
            omega=previous.omega,lower=old.joint_lower,upper=old.joint_upper,
            synchronization=previous.synchronization,
            target_filter_tau=.02 if tracking_response else previous.target_filter_tau,
            target_filter_tau_max=previous.target_filter_tau_max,
            filter_speed_scale=previous.filter_speed_scale,filter_velocity_tau=previous.filter_velocity_tau,
            model=model.model,frame_name=C.TCP_FRAME_NAME,direction_guard=True)
    return new


class ContinuousLoadTestController(SupervisedSyncTestController):
    _TELE_HEADER = (SupervisedSyncTestController._TELE_HEADER.rstrip('\n')
        + ',load_activation,load_ready,load_fault,residual_weight'
        + ''.join(f',gmodel{i}' for i in range(1,7))
        + ''.join(f',gapplied{i}' for i in range(1,7))
        + ''.join(f',residual_weight{i}' for i in range(1,7))
        + ',reference_dt_exact'
        + ''.join(f',{field}{i}' for field in ('reference_p_exact','reference_v_exact','reference_a_exact','target_exact') for i in range(1,7))
        + ''.join(f',velocity_feedback_tau{i}' for i in range(1,7))
        + ''.join(f',velocity_feedback_d{r}{c}' for r,c in ((1,1),(1,2),(1,3),(2,2),(2,3),(3,3)))
        + ',velocity_feedback_fault'
        + ',ik_pose_cost_before,ik_pose_cost_after,ik_pose_step_rad,ik_pose_backtracks'
        + ',ik_pose_rejected,ik_pose_rejected_total,ik_pose_stationary_total,ik_pose_regularization,ik_pose_secondary_weight'
        + ',identified_friction_enabled'
        + ''.join(f',identified_friction_dynamic{i}' for i in range(1,7))
        + ''.join(f',identified_friction_carried{i}' for i in range(1,7))
        + ''.join(f',identified_friction_direction{i}' for i in range(1,7))
        + ''.join(f',{field}{i}' for field in ('identified_friction_effective_fc','identified_friction_nominal_load',
            'identified_friction_origin','identified_friction_weight','identified_friction_guard_scale') for i in range(1,7))
        + ',input_completed_ns,input_feedback_sequence,input_age_ms,ik_cycle_prev_ms'
        + ''.join(f',inertial_ff{i}' for i in range(1,7))
        + ',inertial_ff_scale,inertial_ff_fault\n')

    def __init__(self, *args, load_model_path, supervised_model_validation=False,
                 expected_model_hash=None, progress_candidate=False,
                 friction_model_path=None, expected_friction_model_hash=None,
                 finish_action_on_release=False, tracking_response=False,coordinated_execution=False, **kwargs):
        # Model loading, schema/fingerprint and validation checks all happen
        # before the base constructor can open any device.
        if tracking_response and not progress_candidate:
            raise ValueError('Tracking response requires the progress controller')
        path = Path(load_model_path).resolve()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected_model_hash is not None and digest != expected_model_hash:
            raise ValueError('Load model changed after launch preflight')
        urdf = kwargs.get('robot_urdf_path', C.DEFAULT_REAL_URDF_PATH)
        model = GravityFF(path, urdf_path=urdf,
                          allow_unvalidated=bool(supervised_model_validation))
        motion_friction=None
        self._friction_model_metadata=None
        if friction_model_path is not None:
            if not progress_candidate:raise ValueError('Identified friction requires the progress candidate')
            from .motion_friction import load_motion_friction
            motion_friction,self._friction_model_metadata=load_motion_friction(friction_model_path,urdf,
                expected_hash=expected_friction_model_hash,allow_unvalidated=bool(supervised_model_validation))
        if progress_candidate:
            # Resolve all optional numerical imports before opening devices.
            from .task_space_reference_shaper import TaskSpaceReferenceShaper  # noqa: F401
            from .modal_velocity_feedback import ModalVelocityFeedback  # noqa: F401
        if coordinated_execution:
            if (not tracking_response or motion_friction is None
                    or not getattr(motion_friction,'guard_consistent_baseline',False)
                    or not getattr(motion_friction,'reference_only',False)):
                raise ValueError('Coordinated execution requires tracking response, consistent friction guards and reference-only friction')
            # Optional model/frame validation before any device constructor.
            from .task_velocity_feedback import TaskVelocityFeedback
            TaskVelocityFeedback(model.model)
            self._TELE_HEADER=(self._TELE_HEADER.rstrip('\n')
                + ''.join(f',task_velocity_feedback_tau{i}' for i in range(1,7))
                + ',task_velocity_feedback_scale,task_velocity_feedback_fault'
                + ''.join(f',equilibrium_motion_tau{i}' for i in range(1,7))
                + ''.join(f',equilibrium_motion_preload{i}' for i in range(1,7))
                + ',equilibrium_motion_fault\n')
        self._progress_candidate=bool(progress_candidate)
        self._finish_action_on_release=bool(finish_action_on_release)
        self._tracking_response=bool(tracking_response)
        self._coordinated_execution=bool(coordinated_execution)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('Load model changed while it was being loaded')
        self._load_model_metadata = dict(path=str(path), sha256=digest,
            hardware_validated=json.loads(path.read_text()).get('validated_for_hardware') is True,
            supervised_model_validation=bool(supervised_model_validation))
        self._load_ready_reported = False
        self._load_fault_reported = False
        self._completed_arm_input = (False, None)
        self._completed_cartesian_goal = None
        super().__init__(*args, **kwargs)
        try:
            self.joint_controller = replace_joint_controller(self.joint_controller, model,progress_candidate=progress_candidate,
                                                             motion_friction=motion_friction,
                                                             tracking_response=tracking_response,
                                                             coordinated_execution=coordinated_execution)
            self.joint_controller.reset(self._q_meas)
        except Exception:
            if self.robot is not None:
                self.robot.close()
            raise

    def _start_hardware(self):
        # Fresh startup feedback is read before motor enable; failure prevents
        # enable. A later startup failure explicitly closes the opened interface.
        try:
            q, _, _ = self.robot.read_state()
            self.joint_controller.gravity_support.validate_pose(q[:6])
            super()._start_hardware()
            # Startup is explicitly frozen. Latch the same low-level hold used
            # by later stops, so the first measured-pose engagement transfers
            # the supporting spring torque instead of silently unloading it.
            self.joint_controller.enter_hold(self._q_meas)
        except Exception:
            self.robot.close()
            raise
        print('[连续承重] 正在渐进接入姿态重力补偿，完成前保持冻结。', flush=True)

    def _placo_setup(self):
        super()._placo_setup()
        if self._progress_candidate:
            from .pose_error_ik import PoseErrorIK
            self.solver = PoseErrorIK(self.solver, self.placo_robot,
                self.effector_task['right_arm'], C.ARM_JOINT_NAMES,
                C.ARM_LOWER, C.ARM_UPPER, self._manipulability_tasks,
                frame_name=self.manipulator_config['right_arm']['link_name'])
            print('[IK V3] 可操作度权重随位姿误差平方降至0；QP正则化0.001，按非线性误差下降接受解。', flush=True)

    def _action_reference(self):
        """Last consumed upper-level action; feedback only seeds first startup."""
        target = getattr(self, '_hold_target', None)
        if target is None:
            target = getattr(self, '_last_q_target', None)
        if target is None:
            feedback = (getattr(self, '_ik_cycle_feedback', None)
                        or getattr(self, '_feedback_record_snapshot', None))
            target = feedback['obs']['qpos'][:6] if feedback is not None else self._q_meas
        result = np.asarray(target, float).copy()
        if result.shape != (6,) or not np.isfinite(result).all():
            raise ValueError('Invalid retained action reference')
        return result

    def _seed_ik(self, target, *, reset_derivatives=True):
        for i,name in enumerate(C.ARM_JOINT_NAMES):
            self.placo_robot.state.q[self._joint_idx[name]] = target[i]
        if reset_derivatives:
            self.placo_robot.state.qd[:] = 0.
            self.placo_robot.state.qdd[:] = 0.
        self.placo_robot.update_kinematics()

    def _update_robot_state(self):
        # Capture the retained action once. Joint publication, Cartesian FK
        # and the relative XR anchor must all use this same reference.
        self._ik_cycle_feedback = getattr(self, '_feedback_record_snapshot', None)
        self._ik_cycle_action_anchor = self._action_reference()
        super()._update_robot_state()
        active, target = self._completed_arm_input
        # Preserve ordinary tracking's derivative state. Reset only when
        # entering a fresh anchor, matching the existing engagement reset.
        self._seed_ik(self._ik_cycle_action_anchor, reset_derivatives=not active)
        self._ik_cycle_action_pose = np.asarray(self.placo_robot.get_T_world_frame(
            self.manipulator_config['right_arm']['link_name']),float).copy()
        if self._progress_candidate:
            if active and target is not None:
                self._seed_ik(target, reset_derivatives=False)

    def _get_link_pose(self, link_name):
        anchor = getattr(self, '_ik_cycle_action_pose', None)
        if (anchor is not None
                and link_name == self.manipulator_config['right_arm']['link_name']):
            return anchor[:3,3].copy(), tf.quaternion_from_matrix(anchor)
        return super()._get_link_pose(link_name)

    def _pre_ik_update(self):
        jc = self.joint_controller
        if jc.load_support_ready:
            was_frozen = self._frozen
            super()._pre_ik_update()
            if was_frozen and not self._frozen:
                # A fresh relative target must be anchored by the XR adapter,
                # rather than hidden behind a low-level movement-intent gate.
                for field in ('ref_ee_xyz','ref_ee_quat','ref_controller_xyz','ref_controller_quat'):
                    values = getattr(self, field, {})
                    if 'right_arm' in values:
                        values['right_arm'] = None
                self._completed_arm_input = (False, None)
                self._completed_cartesian_goal = None
            return
        x = self.xr_client.get_button_state_by_name('X')
        if x and not self._prev_x_button:
            if jc.load_support_fault:
                print(f'[连续承重] 模型故障已锁存，保持支撑冻结：{jc.load_support_fault}', flush=True)
            else:
                print(f'[连续承重] 启动补偿接入中：{jc.gravity_support.frame.activation:.0%}，暂不解除冻结。', flush=True)
        self._prev_x_button = x
        self._frozen = True

    def _process_xr_pose(self, xr_pose, src_name):
        # Keep relative XR mapping in this input adapter. Bypass the legacy
        # hardware override that derives a2mm/1degree movement-intent flag.
        from xrobotoolkit_teleop.common.base_teleop_controller import BaseTeleopController
        if (self._progress_candidate and src_name == 'right_arm'
                and self.ref_controller_xyz[src_name] is None):
            anchor = getattr(self, '_ik_cycle_action_anchor', None)
            self._seed_ik(self._action_reference() if anchor is None else anchor)
        return BaseTeleopController._process_xr_pose(self, xr_pose, src_name)

    def _update_ik(self):
        started=time.monotonic_ns()
        super()._update_ik()
        self._publish_completed_arm_input()
        self._last_ik_cycle_ms=(time.monotonic_ns()-started)/1e6

    def _publish_completed_arm_input(self):
        active = bool(self.active.get('right_arm', False)) and not self._frozen
        previous_active, previous_target = self._completed_arm_input
        goal = np.r_[self._ik_target_pos, self._ik_target_quat].copy()
        if active and (goal.shape != (7,) or not np.isfinite(np.asarray(goal, float)).all()):
            raise ValueError('Invalid completed Cartesian input')
        target = self._ik_joint_target.copy()
        if active and not previous_active:
            # First frame of a newly anchored relative input has zero delta.
            # Publish the retained action, not measured feedback or an extra
            # IK correction performed during the first zero-delta XR frame.
            anchor = getattr(self, '_ik_cycle_action_anchor', None)
            target = self._action_reference() if anchor is None else anchor.copy()
        elif (active and not self._progress_candidate
              and np.array_equal(goal, self._completed_cartesian_goal)):
            # Re-solving an identical Cartesian goal must not produce joint
            # drift. Any actual goal change, including tiny ones, is accepted.
            target = previous_target.copy()
        if target.shape != (6,) or not np.isfinite(target).all():
            raise ValueError('Invalid completed robot target')
        self._completed_cartesian_goal = goal
        target.setflags(write=False);goal.setflags(write=False)
        feedback=(getattr(self,'_ik_cycle_feedback',None) or getattr(self,'_feedback_record_snapshot',None) or {})
        # One atomic object is the publication point for both target spaces.
        self._completed_arm_input = CompletedArmInput(active,target,goal,time.monotonic_ns(),int(feedback.get('sequence',-1)))

    def _command_target_input(self):
        # A press cannot consume the previous engagement's IK result while a
        # new solve is in progress. A release/freeze can stop immediately.
        snapshot=self._completed_arm_input
        active, target = snapshot
        self._command_input_snapshot=snapshot
        return bool(active and self.active.get('right_arm', False)), target

    def _target_pose_for_recording(self):
        snapshot=getattr(self,'_command_input_snapshot',None)
        if isinstance(snapshot,CompletedArmInput):
            return dict(ee_pos=snapshot.goal[:3].copy(),ee_quat=snapshot.goal[3:].copy(),
                valid=bool(snapshot.active and getattr(self,'_was_following',False)
                    and not self._frozen and not getattr(self,'_returning',False)))
        result=super()._target_pose_for_recording();result['valid']=False
        return result

    def _telemetry_tick(self, cmd, gripper_cmd, following):
        jc = self.joint_controller
        if jc.load_support_fault:
            self._frozen = True
            self._hold_target = cmd.pos.copy()
            self._tracking_motion_requested = False
            following = False
            if not self._load_fault_reported:
                self._load_fault_reported = True
                print(f'[连续承重] 模型异常，已保留上次有效补偿并进入保持：{jc.load_support_fault}', flush=True)
        elif jc.load_support_ready and not self._load_ready_reported:
            self._load_ready_reported = True
            print('[连续承重] 姿态重力补偿已全程接入。保持手柄静止、松开跟随键后按X解除冻结。', flush=True)
        super()._telemetry_tick(cmd, gripper_cmd, following)

    def _extra_telemetry_values(self):
        jc = self.joint_controller
        frame = jc.gravity_support.frame
        target=getattr(self,'_last_q_target',None)
        if target is None:target=jc.shaper.p
        exact=[getattr(self,'_last_control_dt',0.),*jc.shaper.p,*jc.shaper.v,*jc.shaper.a,*target]
        feedback=jc.velocity_feedback
        damping=([*feedback.applied,*(feedback.matrix[r,c] for r,c in ((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))),int(bool(feedback.fault))]
                 if feedback is not None else [0.]*13)
        solver = getattr(self, 'solver', None)
        diagnostics = getattr(solver, 'last', {}) if self._progress_candidate else {}
        counts = getattr(solver, 'counts', {}) if self._progress_candidate else {}
        ik_values = [diagnostics.get(k, 0.) for k in
                     ('cost_before','cost_after','step_rad','backtracks','rejected')]
        ik_values[4] = int(bool(ik_values[4]))
        ik_values += [counts.get('rejected',0), counts.get('stationary',0),
                      diagnostics.get('regularization',0.),diagnostics.get('secondary_weight',0.)]
        friction=jc.motion_friction
        friction_values=([1,*[format(float(x),'.17g') for x in np.r_[friction.dynamic,friction.carried,
            friction.last_direction,friction.effective_coulomb,friction.nominal_load,friction.origin,
            friction.weights,friction.guard_scale]]] if friction is not None else [0]*49)
        snapshot=getattr(self,'_command_input_snapshot',None)
        input_values=([snapshot.completed_ns,snapshot.feedback_sequence,(time.monotonic_ns()-snapshot.completed_ns)/1e6,
            getattr(self,'_last_ik_cycle_ms',0.)] if isinstance(snapshot,CompletedArmInput) else [0,-1,0.,getattr(self,'_last_ik_cycle_ms',0.)])
        inertia=jc.inertial_feedforward
        inertial_values=([*inertia.applied,inertia.scale,int(bool(inertia.fault))]
                         if inertia is not None else [0.]*8)
        task=jc.task_velocity_feedback
        task_values=([*task.applied,task.budget_scale,int(bool(task.fault))]
                     if task is not None else [])
        equilibrium=jc.equilibrium_motion_ff
        equilibrium_values=([*equilibrium.applied,*equilibrium.preload,int(bool(equilibrium.fault))]
                            if equilibrium is not None else [])
        return [frame.activation, int(jc.load_support_ready), int(bool(jc.load_support_fault)),
                jc._residual_weight, *frame.raw.tolist(), *frame.applied.tolist(),
                *jc._residual_joint_weights.tolist(),*[format(float(x),'.17g') for x in exact],*damping,*ik_values,*friction_values,*input_values,*inertial_values,*task_values,*equilibrium_values]

    def _live_controller_json(self):
        info = json.loads(super()._live_controller_json())
        info['hold_resume_policy']='explicit_resume_without_xr_motion_gate'
        info['xr_reference_source']='retained_action_fk'
        info['dynamic_tracking_response']=dict(enabled=getattr(self,'_tracking_response',False),
            inertial_feedforward=None if self.joint_controller.inertial_feedforward is None else self.joint_controller.inertial_feedforward.describe(),
            hardware_validated=False)
        if self.joint_controller.task_velocity_feedback is not None:
            info['task_velocity_feedback']=self.joint_controller.task_velocity_feedback.describe()
            info['equilibrium_motion_ff']=self.joint_controller.equilibrium_motion_ff.describe()
            info['reference_velocity_mode']=self.joint_controller.reference_velocity_mode
        if getattr(self,'_tracking_response',False):
            info['supervised_sync_test'].update(target_filter_tau_s=self.joint_controller.shaper.target_filter_tau,
                target_filter_tau_max_s=self.joint_controller.shaper.target_filter_tau_max)
        info['xr_motion_threshold_m']=None
        info['xr_motion_threshold_rad']=None
        info['continuous_load_support'] = {**self.joint_controller.load_support_description(),
                                            'model':self._load_model_metadata,
                                            'mask':self.joint_controller.gravity_support.mask.tolist()}
        info['target_input_contract'] = dict(xr_motion_gate=False,
            input='completed_robot_joint_target',
            feedback_requirements=['joint_position','joint_velocity','control_period'],
            stop='explicit_enter_hold_until_resume',
            repeated_target='ordinary_trajectory_settling',
            xr_adapter='retained_action_fk_engagement_anchor_and_atomic_completed_target',
            model_inference_entry_implemented=False)
        info['target_input_contract']['startup_explicit_hold']=True
        info['target_input_contract']['atomic_joint_cartesian_publication']=True
        info['target_input_contract']['normal_xr_release'] = (
            'finish_last_consumed_action_without_reference_reset'
            if getattr(self, '_finish_action_on_release', False) else 'fast_supported_hold')
        if self._progress_candidate:
            info['target_input_contract']['repeated_cartesian_goal'] = 'continue_pose_error_descent_to_fixed_point'
        info['progress_candidate']=dict(enabled=self._progress_candidate,
            version=(10 if self.joint_controller.equilibrium_motion_ff is not None else
                     9 if self.joint_controller.task_velocity_feedback is not None else
                     8 if getattr(self.joint_controller.motion_friction,'guard_consistent_baseline',False) else
                     7 if self.joint_controller.motion_friction.rate_policy=='execution_mixed' else
                     6 if self.joint_controller.motion_friction.rate_policy!='velocity_envelope' else
                     5 if np.any(self.joint_controller.motion_friction.load_coefficient) else 4)
                if self.joint_controller.motion_friction is not None else 3,
            reference='task_direction_guard_with_validated_native_continuation' if self._progress_candidate else 'synchronized_time_adaptive',
            residual_metric=self.joint_controller.residual_metric,
            velocity_feedback=None if self.joint_controller.velocity_feedback is None else self.joint_controller.velocity_feedback.describe(),
            task_gain=15. if self._progress_candidate else None,
            hardware_validated=False,reference_exact_telemetry=True)
        if self._progress_candidate:
            info['pose_error_ik'] = self.solver.describe()
        if self.joint_controller.motion_friction is not None:
            info['identified_friction']={**self.joint_controller.motion_friction.describe(),
                'model':self._friction_model_metadata}
        return json.dumps(info)

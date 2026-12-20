"""Opt-in continuous gravity support with residual-only mode handoffs.

No hardware imports. The model must be preloaded by the caller; ordinary model
validation remains in GravityFF. Startup blends support from zero. A model fault
latches the last valid contribution and requests a powered hold, never zero FF.
"""
from dataclasses import dataclass
import numpy as np

from .joint_controller import JointController


@dataclass(frozen=True)
class GravityFrame:
    raw: np.ndarray
    applied: np.ndarray
    activation: float
    activation_delta: np.ndarray


class GravityBlend:
    def __init__(self, model, mask, payload_limits, startup_rate=2., minimum_startup_s=1.):
        self.model = model
        self.mask = np.asarray(mask, float).copy()
        self.payload_limits = np.asarray(payload_limits, float).copy()
        self.startup_rate = float(startup_rate)
        self.minimum_startup_s = float(minimum_startup_s)
        if (self.mask.shape != (6,) or self.payload_limits.shape != (6,)
                or not np.isfinite(np.r_[self.mask, self.payload_limits, startup_rate, minimum_startup_s]).all()
                or np.any((self.mask < 0) | (self.mask > 1)) or np.any(self.payload_limits <= 0)
                or self.startup_rate <= 0 or self.minimum_startup_s <= 0):
            raise ValueError('Invalid continuous-load support configuration')
        self.frame = GravityFrame(np.zeros(6), np.zeros(6), 0., np.zeros(6))
        self.fault = None
        self.initialized = False

    def validate_pose(self, q):
        q = np.asarray(q, float).reshape(-1)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError('Gravity support requires six finite joint positions')
        value = np.asarray(self.model.torque(q.copy()), float)
        if value.shape != (6,) or not np.isfinite(value).all():
            raise ValueError('Gravity model returned invalid torque')
        raw = self.mask*value
        if np.any(abs(raw) > self.payload_limits):
            raise ValueError('Gravity model exceeds command-payload budget')
        return raw.copy()

    def reset(self, q):
        raw = self.validate_pose(q)
        self._initialize(raw)

    def _initialize(self, raw):
        self.frame = GravityFrame(raw, np.zeros(6), 0., np.zeros(6))
        self.fault = None
        self.initialized = True

    @property
    def ready(self):
        return self.initialized and self.fault is None and self.frame.activation >= 1.

    def prepare(self, q, dt):
        if not self.initialized:
            raise RuntimeError('Reset continuous gravity support before stepping')
        if self.fault is not None:
            return self.frame
        raw = self.validate_pose(q)
        increment = min(float(dt)/self.minimum_startup_s,
                        self.startup_rate*float(dt)/max(float(np.max(abs(raw))), .1))
        activation = min(1., self.frame.activation+increment)
        return GravityFrame(raw, activation*raw, activation,
                            (activation-self.frame.activation)*raw)

    def fail(self, reason):
        # Keep the previous immutable frame. No automatic retry or zeroing.
        self.fault = str(reason)


class ContinuousLoadJointController(JointController):
    def __init__(self, model, *, gravity_mask=(0,1,1,1,0,0), startup_rate=2.,
                 minimum_startup_s=1., residual_pose_scale=np.radians(5.),
                 residual_metric='global_pose', residual_load_fraction=.2, residual_load_floor_nm=.5,
                 velocity_feedback=None, motion_friction=None, inertial_feedforward=None,
                 task_velocity_feedback=None, equilibrium_motion_ff=None, **kwargs):
        if kwargs.get('n', 6) != 6:
            raise ValueError('Continuous-load candidate is for the six-axis arm')
        kwargs.pop('n', None)
        if 'gravity_ff_scale' in kwargs or 'gravity_ff_mask' in kwargs:
            raise ValueError('Gravity contribution is owned by the continuous support provider')
        self.residual_pose_scale = float(residual_pose_scale)
        if not np.isfinite(self.residual_pose_scale) or self.residual_pose_scale <= 0:
            raise ValueError('Residual pose scale must be finite and positive')
        if (residual_metric not in ('global_pose','joint_load','commanded_joint_load','reference_gated_joint_load')
                or not np.isfinite([residual_load_fraction,residual_load_floor_nm]).all()
                or min(residual_load_fraction,residual_load_floor_nm)<=0):
            raise ValueError('Invalid residual support metric')
        self.residual_metric=residual_metric
        self.residual_load_fraction=float(residual_load_fraction)
        self.residual_load_floor_nm=float(residual_load_floor_nm)
        self.velocity_feedback=velocity_feedback
        self.motion_friction=motion_friction
        self.task_velocity_feedback=task_velocity_feedback
        self.equilibrium_motion_ff=equilibrium_motion_ff
        self.inertial_feedforward=inertial_feedforward
        super().__init__(6, gravity_ff_scale=1., gravity_ff_mask=gravity_mask, **kwargs)
        if not self.enable_hold_transfer or not self.continuous_limit_guard:
            raise ValueError('Continuous-load controller requires hold transfer and continuous joint guards')
        self.gravity_support = GravityBlend(model, gravity_mask, self.command_tau_limit,
                                             startup_rate, minimum_startup_s)
        self._residual_origin = np.zeros(6)
        self._residual_pose = np.zeros(6)
        self._residual_weight = 1.
        self._residual_joint_weights = np.ones(6)
        self._residual_gravity_anchor = np.zeros(6)
        self._residual_reference_pose=np.zeros(6)
        self._residual_reference_gravity_anchor=np.zeros(6)
        self._reference_gravity=np.zeros(6)
        self._retirement_ref_pose=np.zeros(6)
        self._retirement_ref_gravity=np.zeros(6)
        self._startup_anchor = np.zeros(6)
        self._activation_transfer = False
        self._load_fault_held = False
        self._friction_measured_velocity=np.zeros(6)
        self._friction_nominal_data=None
        self._pending_friction_retirement=None
        self._retirement_in_assembly=False
        self._nominal_gravity_raw=np.zeros(6)

    @property
    def load_support_ready(self):
        return self.gravity_support.ready and self.load_support_fault is None

    @property
    def load_support_fault(self):
        return (self.gravity_support.fault
                or (self.velocity_feedback.fault if self.velocity_feedback is not None else None)
                or (self.task_velocity_feedback.fault if self.task_velocity_feedback is not None else None)
                or (self.equilibrium_motion_ff.fault if self.equilibrium_motion_ff is not None else None)
                or (self.inertial_feedforward.fault if self.inertial_feedforward is not None else None))

    def reset(self, q):
        q = np.asarray(q, float).reshape(-1)
        raw = self.gravity_support.validate_pose(q)  # evaluate before changing state
        reference_raw=(self.gravity_support.validate_pose(np.clip(q,self.joint_lower,self.joint_upper))
                       if self.residual_metric in ('commanded_joint_load','reference_gated_joint_load') else raw)
        super().reset(q)
        self.gravity_support._initialize(raw)
        self._residual_origin = np.zeros(6)
        self._residual_pose = q.copy()
        self._residual_weight = 1.
        self._residual_joint_weights = np.ones(6)
        self._residual_gravity_anchor = raw.copy()
        self._residual_reference_pose=self.shaper.p.copy()
        self._residual_reference_gravity_anchor=reference_raw.copy()
        self._reference_gravity=reference_raw.copy()
        self._retirement_ref_pose=self.shaper.p.copy()
        self._retirement_ref_gravity=reference_raw.copy()
        if self.velocity_feedback is not None:self.velocity_feedback.reset()
        if self.motion_friction is not None:self.motion_friction.reset()
        if self.task_velocity_feedback is not None:self.task_velocity_feedback.reset()
        if self.equilibrium_motion_ff is not None:self.equilibrium_motion_ff.reset()
        if self.inertial_feedforward is not None:self.inertial_feedforward.reset()
        self._update_motion_load(q)
        self._friction_measured_velocity=np.zeros(6)
        self._startup_anchor = self.shaper.p.copy()
        self._activation_transfer = False
        self._load_fault_held = False
        self._pending_friction_retirement=None
        self._retirement_in_assembly=False

    def _gravity_torque(self, q):
        return self.gravity_support.frame.applied.copy()

    def _update_motion_load(self,q):
        needs_load=self.motion_friction is not None and np.any(self.motion_friction.load_coefficient)
        needs_guard=self._continuous_guard.inward_reserve
        if not needs_load and not needs_guard:return
        # Keep this feature tied to the unmodified URDF. It must not change
        # when a separately fitted gravity feedforward model is selected.
        import pinocchio as pin
        model=self.gravity_support.model.model
        if self._friction_nominal_data is None:self._friction_nominal_data=model.createData()
        load=pin.computeGeneralizedGravity(model,self._friction_nominal_data,np.r_[q,0.,0.])[:6].copy()
        self._nominal_gravity_raw=load.copy()
        if self.motion_friction is not None:self.motion_friction.update_load(load)
        self._sync_guard_support()

    def _sync_guard_support(self):
        if self._continuous_guard.inward_reserve:
            activation=self.gravity_support.frame.activation
            self._continuous_guard.gravity_reference=self._nominal_gravity_raw*activation
            self._continuous_guard.reserve_activation=float(activation)

    def _remember_residual(self, q):
        self._residual_origin = self.hold_bias.copy()
        self._residual_pose = np.asarray(q, float).copy()
        self._residual_weight = 1.
        self._residual_joint_weights = np.ones(6)
        self._residual_reference_pose=self.shaper.p.copy()
        self._retirement_ref_pose=self.shaper.p.copy()
        # The provider owns model failures; remembering a hold must remain
        # possible with its last valid gravity during a latched model fault.
        self._residual_gravity_anchor=self.gravity_support.frame.raw.copy()
        if self.residual_metric in ('joint_load','commanded_joint_load','reference_gated_joint_load'):
            try:
                self._residual_gravity_anchor=self.gravity_support.validate_pose(q)
            except Exception:
                pass
        self._residual_reference_gravity_anchor=self._reference_gravity.copy()
        if self.residual_metric in ('commanded_joint_load','reference_gated_joint_load'):
            try:
                self._residual_reference_gravity_anchor=self.gravity_support.validate_pose(self.shaper.p)
            except Exception:
                pass
        self._retirement_ref_gravity=self._residual_reference_gravity_anchor.copy()

    def seed_residual(self, q, bias):
        q = np.asarray(q, float).reshape(-1)
        bias = np.asarray(bias, float).reshape(-1)
        if (q.shape != (6,) or bias.shape != (6,) or not np.isfinite(np.r_[q,bias]).all()
                or np.any(abs(bias) > self.hold_bias_limit)):
            raise ValueError('Invalid residual-support seed')
        self.hold_bias = bias.copy()
        self._remember_residual(q)
        self._activation_transfer = not self.load_support_ready

    def enter_hold(self, q_meas):
        self._pending_friction_retirement=None
        was_holding = self._holding
        had_command = self._last_command is not None
        reference_velocity = self._last_command.vel.copy() if had_command else np.zeros(6)
        measured_velocity = getattr(self,'_friction_measured_velocity',np.zeros(6))
        equilibrium=self.equilibrium_motion_ff
        settled=(equilibrium is not None and equilibrium.quiet_elapsed>=equilibrium.quiet_s
                 and self.load_support_ready and had_command
                 and equilibrium.quiet_pose is not None
                 and max(abs(np.asarray(q_meas,float)-equilibrium.quiet_pose))<2*25./65535
                 and max(abs(reference_velocity))<1e-4 and max(abs(measured_velocity))<.02)
        # Capture the preceding accepted MIT drive BEFORE spring/static torque
        # transfers into hold_bias. Remove the NEW static/carried shares below;
        # moving friction already replaces those shares and cannot pay twice.
        residual=self._holding_residual(q_meas,measured_velocity,remove_friction=False) if settled else None
        super().enter_hold(q_meas)
        if not was_holding:
            self._update_motion_load(q_meas)
            if self.motion_friction is not None:
                self.motion_friction.capture(self.hold_bias,reference_velocity,measured_velocity)
            self._remember_residual(q_meas)
            self._startup_anchor = self.shaper.p.copy()
            # As model activation grows, replace already-transferred support
            # instead of adding the same load a second time.
            self._activation_transfer = had_command and not self.load_support_ready
            if equilibrium is not None:
                equilibrium.invalidate()
                if settled:
                    carried=np.zeros(6) if self.motion_friction is None else self.motion_friction.carried
                    equilibrium.capture(self.shaper.p,residual-self._fric_static-carried,self.kp,q_meas)

    def _holding_residual(self,q,velocity,*,remove_friction=True):
        command=self._last_command
        if command is None:return np.zeros(6)
        residual=(command.kp*(command.pos-np.asarray(q,float))
                  +np.clip(command.kd,0.,5.)*(command.vel-np.asarray(velocity,float))
                  +command.tau-self.gravity_support.frame.applied)
        if remove_friction:
            residual=residual-self._fric_static
            if self.motion_friction is not None:residual=residual-self.motion_friction.carried
        return residual

    def resume_tracking(self, q_meas=None):
        """Resume a target stream, without requiring XR motion callbacks.

        The optional measured rebase preserves the support accumulated while
        stopped. The caller supplies a fresh, correctly anchored robot target;
        the joint controller does not infer intent from buttons or XR motion.
        """
        if self.load_support_fault:
            raise RuntimeError('Load-support fault is latched; reset before resuming')
        super().resume_tracking(q_meas)
        self._awaiting_tracking_motion = False
        self._resume_anchor = None

    def set_tracking_motion(self, requested):
        """Compatibility diagnostic only; never gates motion or torque."""
        self._tracking_motion_requested = bool(requested)

    def _advance_hold_bias(self, q_meas, dt):
        if self.load_support_fault or self._activation_transfer:
            return
        if (self.motion_friction is not None
                and self.motion_friction.rate_policy=='force_slew_zero_velocity_reset'
                and not self._retirement_in_assembly):
            # The base calls this before shaping. The slew policy must account
            # for replacement force from this frame's accepted reference, not
            # spend its force buildup or retire support using the old speed.
            self._pending_friction_retirement=(np.asarray(q_meas,float).copy(),float(dt))
            return
        # Only actual pose departure retires local residual support. No button,
        # follow flag or requested-motion callback is used. Returning to an old
        # pose cannot resurrect a retired friction/load estimate.
        enabled=np.ones(6,dtype=bool)
        if self.residual_metric in ('joint_load','commanded_joint_load','reference_gated_joint_load'):
            if self.residual_metric=='commanded_joint_load':
                # Actual uncommanded sag must not retire the very torque that
                # supports a stationary reference. Retirement follows the
                # generated reference, never a teleop button or measured drift.
                pose=self.shaper.p;anchor=self._residual_reference_pose
                gravity=self._reference_gravity;gravity_anchor=self._residual_reference_gravity_anchor
            else:
                pose=q_meas;anchor=self._residual_pose
                gravity=self.gravity_support.frame.raw;gravity_anchor=self._residual_gravity_anchor
            pose_distance=(pose-anchor)/self.residual_pose_scale
            load_scale=np.maximum(abs(gravity_anchor)*self.residual_load_fraction,
                                  self.residual_load_floor_nm)
            load_distance=(gravity-gravity_anchor)/load_scale
            weights=np.exp(-pose_distance**2-load_distance**2)
            # Only axes with an explicit gravity contribution retain local
            # load residuals. Preserve legacy retirement for the other axes,
            # whose transferred bias is chiefly friction/transient feedback.
            global_weight=float(np.exp(-np.sum(pose_distance**2)))
            weights=np.where(self.gravity_support.mask>0,weights,global_weight)
            if self.residual_metric=='reference_gated_joint_load':
                changed=abs(self.shaper.p-self._retirement_ref_pose)>1e-9
                load_changed=abs(self._reference_gravity-self._retirement_ref_gravity)>1e-7
                enabled=np.where(self.gravity_support.mask>0,changed|load_changed,np.any(changed))
                self._retirement_ref_pose=self.shaper.p.copy()
                self._retirement_ref_gravity=self._reference_gravity.copy()
            self._residual_joint_weights=np.where(enabled,np.minimum(self._residual_joint_weights,weights),self._residual_joint_weights)
            self._residual_weight=float(np.min(self._residual_joint_weights))
            desired=self._residual_origin*self._residual_joint_weights
        else:
            distance = np.linalg.norm((q_meas-self._residual_pose)/self.residual_pose_scale)
            self._residual_weight = min(self._residual_weight, float(np.exp(-distance*distance)))
            self._residual_joint_weights[:]=self._residual_weight
            desired = self._residual_origin*self._residual_weight
        if self.motion_friction is not None:
            self.hold_bias=self.motion_friction.retire(self.hold_bias,self._residual_origin,
                self._residual_joint_weights,enabled,self.shaper.v,self.shaper.amax,
                self.friction_ke*self.friction_fc,dt,self.hold_release_rate)
        else:
            self.hold_bias += np.where(enabled,np.clip(desired-self.hold_bias,
                                      -self.hold_release_rate*dt, self.hold_release_rate*dt),0.)

    def step(self, q_target, q_meas, dt, v_meas=None):
        q = np.asarray(q_meas, float).reshape(-1)
        target = np.asarray(q_target, float).reshape(-1)
        if (q.shape != (6,) or target.shape != (6,) or not np.isfinite(np.r_[q,target,dt]).all()
                or dt <= 0 or dt > self.shaper.max_dt):
            raise ValueError('Invalid continuous-load control input')
        if not self.gravity_support.initialized:
            raise RuntimeError('Reset continuous-load controller before stepping')
        self._prepare_support(q,dt,v_meas)
        if self.load_support_fault:
            if not self._load_fault_held:
                self.enter_hold(q)
                self._load_fault_held = True
            target = self.shaper.p.copy()
        elif not self.load_support_ready:
            target = self._startup_anchor.copy()
        elif self._holding:
            # enter_hold is an explicit source-independent stop request. Keep
            # its reference even if an upstream producer keeps publishing.
            # A stationary ordinary target does not request this fast stop.
            target = self.shaper.p.copy()
        command = super().step(target, q, dt, v_meas)
        return self._postprocess_mit_command(command,q,v_meas,dt)

    def hold_command(self,q_meas,dt,v_meas=None,*,refresh=True):
        q=np.asarray(q_meas,float).reshape(-1)
        if q.shape!=(6,) or not np.isfinite(np.r_[q,dt]).all() or dt<=0:
            raise ValueError('Invalid continuous-support hold input')
        if not self.gravity_support.initialized:raise RuntimeError('Reset support before holding')
        if refresh:self._prepare_support(q,dt,v_meas)
        command=super().hold_command(q,dt,v_meas)
        if self.load_support_fault:self._load_fault_held=True
        return self._postprocess_mit_command(command,q,v_meas,dt)

    def _prepare_support(self,q,dt,v_meas):
        self._pending_friction_retirement=None
        self._update_motion_load(q)
        if self.motion_friction is not None:
            self.motion_friction.begin_frame(dt)
            lower,upper=self._continuous_guard.weights(q)
            # Proximal assist changes the wrist's coupled acceleration too.
            # Fade only this optional assist when ANY existing physical guard
            # buffer is active; never shrink the reference's legal travel.
            self.motion_friction.set_guard_weights(lower,upper)
        if self.velocity_feedback is not None:
            self.velocity_feedback.prepare(q,v_meas,self.kp,self.kd,dt)
        if self.task_velocity_feedback is not None:
            self.task_velocity_feedback.prepare(q,v_meas,dt,
                None if self.velocity_feedback is None else self.velocity_feedback.matrix,
                np.clip(self.kd[:3],0.,5.))
        if v_meas is not None:
            velocity=np.asarray(v_meas,float).reshape(-1)
            self._friction_measured_velocity=(velocity.copy() if velocity.shape==(6,) and np.isfinite(velocity).all() else np.zeros(6))
            if self.motion_friction is not None:self.motion_friction.observe_velocity(self._friction_measured_velocity)
        if self.gravity_ff_scale != 1.:
            self.gravity_ff_scale = 1.
            self.gravity_support.fail('Unsupported live change to gravity scaling')
        if not self.load_support_fault:
            try:
                frame = self.gravity_support.prepare(q, dt)
                reference_raw=(self.gravity_support.validate_pose(self.shaper.p)
                               if self.residual_metric in ('commanded_joint_load','reference_gated_joint_load') else frame.raw)
                bias = self.hold_bias-frame.activation_delta if self._activation_transfer else self.hold_bias.copy()
                if np.any(abs(bias) > self.hold_bias_limit+1e-9):
                    raise ValueError('Startup handoff exceeds residual-support budget')
                if self._activation_transfer:
                    self.hold_bias = bias
                    self._remember_residual(q)
                self.gravity_support.frame = frame
                self._reference_gravity=reference_raw.copy()
                if self.load_support_ready:
                    self._activation_transfer = False
            except Exception as error:
                self.gravity_support.fail(error)
        self._sync_guard_support()

        if self.equilibrium_motion_ff is not None and self._last_command is not None:
            # Both continuous inference and teleop learn a local equilibrium
            # only from a quiet reference plus quiet measured feedback.
            self.equilibrium_motion_ff.observe(self.shaper.p,self._last_command.vel,q,
                self._friction_measured_velocity,self._holding_residual(q,self._friction_measured_velocity),
                self.kp,dt,ready=self.load_support_ready and v_meas is not None)

    def _postprocess_mit_command(self,command,q,v_meas,dt):
        if self.limit_guard_emergency:
            if self.motion_friction is not None:
                self.motion_friction.reset()
                # The parent cleared its legacy dynamic-friction state after
                # rebasing. Recompute the support decomposition using this
                # stopped state; do not fold a canceled friction correction
                # into persistent load support for the next tick.
                extra=self._extra_tracking_torque(q,np.zeros(6),v_meas,dt)
                gff=self._gravity_torque(q)
                self.hold_bias=np.clip(command.tau-gff-extra,-self.hold_bias_limit,self.hold_bias_limit)
                self.limit_guard_correction=command.tau-(gff+self.hold_bias+extra)
            # The base controller rebased/clipped residual support. Do not let
            # the local estimate grow back toward the rejected bias next cycle.
            self._remember_residual(q)
        return command

    def _extra_tracking_torque(self,q_meas,v_ref,v_meas,dt):
        torque=np.zeros(6) if self.velocity_feedback is None else self.velocity_feedback.torque(v_ref)
        if self.task_velocity_feedback is not None:
            torque=torque+self.task_velocity_feedback.torque(v_ref)
        if self.equilibrium_motion_ff is not None:
            torque=torque+self.equilibrium_motion_ff.torque(self.shaper.p,v_ref,dt,q_meas)
        if self.inertial_feedforward is not None:
            # An explicit supported stop has zero accepted derivatives even
            # when a producer retains an outstanding higher-level action.
            acceleration=np.zeros(6) if self._holding or self.limit_guard_emergency else self.shaper.a
            torque=torque+self.inertial_feedforward.torque(q_meas,v_ref,acceleration)
        if self.motion_friction is not None:
            self.motion_friction.set_static_friction(self._fric_static)
            if self.motion_friction.rate_policy=='force_slew_zero_velocity_reset':
                self.motion_friction.advance_dynamic(v_ref,self.shaper.amax,self.friction_ke*self.friction_fc)
                pending=self._pending_friction_retirement
                self._pending_friction_retirement=None
                if pending is not None:
                    self._retirement_in_assembly=True
                    try:self._advance_hold_bias(*pending)
                    finally:self._retirement_in_assembly=False
            torque=torque+self.motion_friction.correction(v_ref,self.shaper.amax,
                self.friction_ke*self.friction_fc,self._fric_dynamic)
        return torque

    def describe(self):
        return {**super().describe(), 'continuous_load_support': self.load_support_description()}

    def load_support_description(self):
        frame = self.gravity_support.frame
        return dict(activation=frame.activation, ready=self.load_support_ready,
                    fault=self.load_support_fault, raw_gravity_nm=frame.raw.tolist(),
                    applied_gravity_nm=frame.applied.tolist(),
                    startup_rate_nm_s=self.gravity_support.startup_rate,
                    minimum_startup_s=self.gravity_support.minimum_startup_s,
                    residual_pose_scale_rad=self.residual_pose_scale,
                    residual_weight=self._residual_weight,
                    retirement={'joint_load':'per_joint_pose_and_modeled_load_change',
                                'commanded_joint_load':'per_joint_reference_and_modeled_load_change',
                                'reference_gated_joint_load':'per_joint_measured_load_during_reference_progress',
                                'global_pose':'measured_pose_departure_only'}[self.residual_metric],
                    residual_metric=self.residual_metric,residual_joint_weights=self._residual_joint_weights.tolist(),
                    residual_load_fraction=self.residual_load_fraction,residual_load_floor_nm=self.residual_load_floor_nm,
                    local_load_axes=(self.gravity_support.mask>0).tolist(),
                    velocity_feedback=None if self.velocity_feedback is None else self.velocity_feedback.describe(),
                    task_velocity_feedback=None if self.task_velocity_feedback is None else self.task_velocity_feedback.describe(),
                    equilibrium_motion_ff=None if self.equilibrium_motion_ff is None else self.equilibrium_motion_ff.describe(),
                    inertial_feedforward=None if self.inertial_feedforward is None else self.inertial_feedforward.describe(),
                    motion_friction=None if self.motion_friction is None else self.motion_friction.describe(),
                    xr_motion_gate=False, target_stream_requires_button_callbacks=False,
                    stop_policy='explicit_enter_hold_latched_until_resume',
                    constant_target_policy='normal_shaper_settling')

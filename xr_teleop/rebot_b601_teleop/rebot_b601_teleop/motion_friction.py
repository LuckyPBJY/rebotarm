"""Optional identified kinetic-friction assist and explicit carried friction.

No button inputs and no measured-state replacement. Gravity/load support is
owned by the existing controller. Only a bounded, direction-consistent part of
transferred support is treated as friction, which can be replaced by new
motion assist before the measured joint has overcome its starting resistance.
"""
import numpy as np
import hashlib
import json
from pathlib import Path


def load_motion_friction(path, urdf_path, *, expected_hash=None, allow_unvalidated=False):
    path=Path(path);payload=path.read_bytes();digest=hashlib.sha256(payload).hexdigest()
    if expected_hash is not None and digest != expected_hash:
        raise ValueError('Friction model changed after preflight')
    data=json.loads(payload)
    execution_schemas=('identified_execution_friction_v3','identified_execution_friction_v4','identified_execution_friction_v5')
    if data.get('schema') not in ('identified_motion_friction_v1','identified_load_friction_v2',*execution_schemas):
        raise ValueError('Unsupported friction model schema')
    if data['schema']=='identified_load_friction_v2' and data.get('load_feature')!='abs_nominal_urdf_gravity':
        raise ValueError('Unsupported friction load feature')
    if data.get('urdf_sha256') != hashlib.sha256(Path(urdf_path).read_bytes()).hexdigest():
        raise ValueError('Friction model URDF fingerprint mismatch')
    if not allow_unvalidated and data.get('validated_for_hardware') is not True:
        raise ValueError('Friction model has not been validated for hardware')
    policy=data.get('rate_policy','velocity_envelope')
    if policy=='execution_mixed' and data['schema'] not in execution_schemas:
        raise ValueError('Mixed execution policy requires the execution friction schema')
    if data['schema']=='identified_motion_friction_v1' and policy!='velocity_envelope':
        raise ValueError('Legacy friction schema cannot select a different rate policy')
    model_class=MotionFriction
    extra={}
    if data['schema'] in execution_schemas:
        from .execution_friction import ExecutionFriction
        model_class=ExecutionFriction
        extra=dict(execution_axes=data['execution_axes'],execution_coverage=data['execution_coverage'],
            execution_rate=data['execution_rate_nm_s'],breakaway_extra=data['breakaway_extra_nm'],
            breakaway_velocity=data['breakaway_velocity_rad_s'],velocity_error_scale=data.get('velocity_error_scale_rad_s',.08),
            directional_guard=data['directional_guard'],
            guard_consistent_baseline=data['schema']!='identified_execution_friction_v3')
        if data['schema']=='identified_execution_friction_v5':
            from .reference_execution_friction import ReferenceExecutionFriction
            model_class=ReferenceExecutionFriction
    model=model_class(data['coulomb_nm'],coverage=data['coverage'],rate=data['rate_nm_s'],
                         transfer_rate=data['transfer_rate_nm_s'],eps_v=data['eps_v'],
                         load_coefficient=data.get('load_coefficient') if data['schema']=='identified_load_friction_v2' else None,
                         retire_static_share=data['schema']=='identified_load_friction_v2',rate_policy=policy,**extra)
    if (np.any(model.coulomb[[0,3,4,5]] != 0) or np.any(model.coulomb > 10)
            or np.any(model.load_coefficient[[0,2,3,4,5]]!=0) or np.any(model.load_coefficient>1)):
        raise ValueError('This friction candidate supports only J2/J3')
    return model,dict(path=str(path.resolve()),sha256=digest,
                      hardware_validated=data.get('validated_for_hardware') is True)


class MotionFriction:
    def __init__(self, coulomb_nm, *, coverage=.8, rate=12., transfer_rate=4., eps_v=.02, transfer_enabled=True,
                 load_coefficient=None,retire_static_share=False,rate_policy='velocity_envelope'):
        self.coulomb = np.asarray(coulomb_nm, float).copy()
        self.load_coefficient=(np.zeros(6) if load_coefficient is None else np.asarray(load_coefficient,float).copy())
        self.retire_static_share=bool(retire_static_share)
        self.coverage = float(coverage); self.rate = float(rate)
        self.transfer_rate = float(transfer_rate); self.eps_v = float(eps_v)
        self.transfer_enabled = bool(transfer_enabled)
        if rate_policy not in ('velocity_envelope','force_slew_zero_velocity_reset','execution_mixed'):
            raise ValueError('Unsupported friction rate policy')
        self.rate_policy=rate_policy
        if (self.coulomb.shape != (6,) or self.load_coefficient.shape!=(6,)
                or not np.isfinite(np.r_[self.coulomb,self.load_coefficient,coverage,rate,transfer_rate,eps_v]).all()
                or np.any(self.coulomb < 0) or np.any(self.load_coefficient<0)
                or not 0 < coverage <= 1 or min(rate,transfer_rate,eps_v) <= 0):
            raise ValueError('Invalid identified friction configuration')
        self.mask = (self.coulomb > 0)|(self.load_coefficient>0)
        self.reset()

    def reset(self):
        self.origin = np.zeros(6); self.carried = np.zeros(6)
        self.weights = np.ones(6); self.dynamic = np.zeros(6)
        self.last_direction = np.zeros(6)
        self.guard_scale = np.ones(6)
        self.nominal_load=np.zeros(6)
        self.effective_coulomb=self.coulomb.copy()
        self.slew_budget=np.zeros(6);self._frame_dt=None;self._frame_advanced=False
        self._guard_lower=np.zeros(6);self._guard_upper=np.zeros(6)
        self._current_static=np.zeros(6)

    def set_guard_weights(self, lower, upper):
        self._guard_lower=np.asarray(lower,float).copy()
        self._guard_upper=np.asarray(upper,float).copy()
        self.guard_scale[:]=float(np.min(1.-np.maximum(lower,upper)))

    def set_static_friction(self, current):
        self._current_static=np.asarray(current,float).copy()

    def begin_frame(self,dt):
        """One control frame, independent of input source or follow buttons."""
        if not np.isfinite(dt) or dt<=0:raise ValueError('Invalid friction frame period')
        self._frame_dt=float(dt);self._frame_advanced=False

    def update_load(self,nominal_gravity):
        load=np.asarray(nominal_gravity,float)
        if load.shape!=(6,) or not np.isfinite(load).all():raise ValueError('Invalid nominal friction load')
        self.nominal_load=abs(load)
        self.effective_coulomb=self.coulomb+self.load_coefficient*self.nominal_load

    def observe_velocity(self, measured_velocity):
        moving=abs(measured_velocity)>.03
        self.last_direction=np.where(moving,np.sign(measured_velocity),self.last_direction)

    def capture(self, bias, reference_velocity, measured_velocity):
        if not self.transfer_enabled:
            self.origin[:]=0.;self.carried[:]=0.;self.weights[:]=1.;return
        bias = np.asarray(bias, float)
        self.observe_velocity(measured_velocity)
        direction = np.where(self.last_direction != 0,self.last_direction,
                             np.where(abs(reference_velocity) > .03,np.sign(reference_velocity),0.))
        known = np.where(direction*bias > 0,
                         np.sign(bias)*np.minimum(abs(bias),self.coverage*self.effective_coulomb), 0.)
        # A second rebase after settling must not relabel a previously known
        # carried friction as a new gravity/load estimate.
        retained = np.where(self.carried*bias > 0,
                            np.sign(bias)*np.minimum(abs(bias),abs(self.carried)),0.)
        self.origin = np.where(self.mask,np.where(direction != 0,known,retained),0.)
        self.carried = self.origin.copy();self.weights[:] = 1.

    def desired_dynamic(self, v_ref, amax, static_ceiling):
        amplitude = np.maximum(self.coverage*self.effective_coulomb-static_ceiling,0.)
        if self.rate_policy=='force_slew_zero_velocity_reset':
            return self.guard_scale*np.where(self.mask,amplitude*np.tanh(v_ref/self.eps_v),0.)
        envelope = self.rate*abs(v_ref)/amax
        return self.guard_scale*np.where(self.mask,np.clip(amplitude*np.tanh(v_ref/self.eps_v),-envelope,envelope),0.)

    def advance_dynamic(self,v_ref,amax,static_ceiling):
        """Advance once at command assembly, after the current reference step."""
        target=self.desired_dynamic(v_ref,amax,static_ceiling)
        if self.rate_policy=='velocity_envelope':return target
        if self._frame_dt is None and np.any(target):
            raise RuntimeError('Begin friction frame before advancing motion assist')
        aligned=np.maximum(0.,self.slew_budget*np.sign(target))
        if not self._frame_advanced:
            # Bound only force buildup. Slowing, reversing, an explicit zero
            # velocity or physical-guard taper removes assistance immediately.
            aligned+=self.rate*(self._frame_dt or 0.)
            self._frame_advanced=True
        self.slew_budget=np.sign(target)*np.minimum(abs(target),aligned)
        return self.slew_budget.copy()

    def retire(self, bias, residual_origin, residual_weights, enabled, v_ref, amax, static_ceiling, dt, load_rate):
        before = self.carried.copy()
        # The caller chooses a consistent already-advanced budget. Retirement
        # never spends buildup itself; ordinary legacy retirement remains pure.
        dynamic = (self.slew_budget.copy() if self.rate_policy!='velocity_envelope'
                   else self.desired_dynamic(v_ref,amax,static_ceiling))
        replacing=abs(dynamic)
        if self.retire_static_share:
            # The old static term was already folded into the captured bias.
            # Keeping it as an opposing friction floor while a new static term
            # builds repeats the same friction. Retire against the full moving
            # friction budget, with the same zero-speed and limit taper.
            replacing+=self.guard_scale*static_ceiling*np.tanh(abs(v_ref)/self.eps_v)
        replacement = np.clip(1.-replacing/np.maximum(abs(self.origin),1e-12),0.,1.)
        weights = np.minimum(residual_weights,replacement)
        self.weights = np.where(enabled,np.minimum(self.weights,weights),self.weights)
        desired_carried = self.origin*self.weights
        self.carried += np.where(enabled,np.clip(desired_carried-self.carried,
            -self.transfer_rate*dt,self.transfer_rate*dt),0.)
        load_bias = bias-before
        desired_load = (residual_origin-self.origin)*residual_weights
        load_bias += np.where(enabled,np.clip(desired_load-load_bias,-load_rate*dt,load_rate*dt),0.)
        return load_bias+self.carried

    def correction(self, v_ref, amax, static_ceiling, previous_dynamic):
        wanted = self.advance_dynamic(v_ref,amax,static_ceiling)
        # A retained friction torque already assisting this direction consumes
        # the same budget. Do not add a second full assist while its slower
        # continuity transfer is still completing.
        inherited = np.maximum(0.,self.carried*np.sign(wanted))
        self.dynamic = np.sign(wanted)*np.maximum(0.,abs(wanted)-inherited)
        return np.where(self.mask,self.dynamic-previous_dynamic,0.)

    def describe(self):
        return dict(type='identified_motion_friction',coulomb_nm=self.coulomb.tolist(),coverage=self.coverage,
            load_coefficient=self.load_coefficient.tolist(),effective_coulomb_nm=self.effective_coulomb.tolist(),
            nominal_load_nm=self.nominal_load.tolist(),retire_static_share=self.retire_static_share,
            rate_nm_s=self.rate,transfer_rate_nm_s=self.transfer_rate,eps_v=self.eps_v,
            rate_policy=self.rate_policy,slew_budget_nm=self.slew_budget.tolist(),
            rate_semantics=('force_buildup_limit_with_immediate_motion_release' if self.rate_policy!='velocity_envelope'
                            else 'reference_velocity_envelope_lipschitz_bound'),
            transfer_enabled=self.transfer_enabled,
            carried_nm=self.carried.tolist(),carried_origin_nm=self.origin.tolist(),
            dynamic_nm=self.dynamic.tolist(),limit_guard_scale=self.guard_scale.tolist(),uses_buttons=False)

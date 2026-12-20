"""Reference-only J3 moving-friction budget; velocity feedback is separate.

The inherited assembly replaces legacy static/carried friction exactly once.
Actual velocity may inform a settled-state transfer, but cannot modulate the
moving force. This avoids an unbudgeted measured-velocity feedback loop.
"""
import numpy as np
from .execution_friction import ExecutionFriction


class ReferenceExecutionFriction(ExecutionFriction):
    reference_only = True

    def __init__(self, *args, **kwargs):
        if not kwargs.get('directional_guard', True) or not kwargs.get('guard_consistent_baseline', True):
            raise ValueError('Reference friction requires consistent directional guards')
        kwargs['guard_consistent_baseline'] = True
        super().__init__(*args, **kwargs)

    def desired_dynamic(self, v_ref, amax, static_ceiling):
        # Retain the other axes and the established inward physical guard.
        # The parent's measured-velocity calculation is overwritten on J3.
        wanted = super().desired_dynamic(v_ref, amax, static_ceiling)
        v = np.asarray(v_ref, float)
        blend = np.tanh(abs(v)/self.eps_v)
        boost = self.breakaway_extra*np.exp(-(v/self.breakaway_velocity)**2)
        total = self.guard_scale*np.sign(v)*blend*(self.execution_coverage*self.effective_coulomb+boost)
        wanted[self.execution_axes] = total[self.execution_axes]
        self.breakaway = np.where(self.execution_axes, boost*blend, 0.)
        return wanted

    def describe(self):
        info = super().describe()
        info.pop('velocity_error_scale_rad_s', None)
        return {**info, 'type': 'reference_execution_friction', 'reference_only': True,
                'extra_assist_gate': 'reference_velocity',
                'breakaway_decay_source': 'reference_speed',
                'moving_measured_velocity_gain': 0.,
                'velocity_match_restores_legacy_friction': False}

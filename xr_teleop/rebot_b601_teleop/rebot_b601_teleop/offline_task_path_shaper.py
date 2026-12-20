"""Offline-only path-direction experiment; no hardware entry selects this.

The requested IK pose is the task endpoint, independent of endpoint filtering.
Look ahead on the native path, remove joint-distance vetoes on Cartesian
corrections, and try signed Cartesian displacement constraints. Every proposed
prefix and native terminal continuation still passes the existing physical
motion checks. Infeasible/rejected corrections are exposed, not called fixed.
"""
from .task_space_reference_shaper import TaskSpaceReferenceShaper
from .offline_continuation_shaper import ContinuationTaskReferenceShaper
import numpy as np


class TaskPathReferenceShaper(TaskSpaceReferenceShaper):
    def __init__(self, *args, **kwargs):
        kwargs.update(task_endpoint='requested', joint_distance_guard=False,
                      direction_guard=True, direction_constraints=True, lookahead_s=.2)
        super().__init__(*args, **kwargs)


class TaskPathContinuationShaper(ContinuationTaskReferenceShaper):
    def __init__(self, *args, **kwargs):
        kwargs.update(task_endpoint='requested', joint_distance_guard=False,
                      direction_guard=True, direction_constraints=True, lookahead_s=.2)
        super().__init__(*args, **kwargs)


class FeedbackTaskPathShaper(TaskPathContinuationShaper):
    """Experimental common target-progress factor from real joint tracking error.

    This changes only how far the endpoint advances in a planning update.
    It neither clamps legal travel nor substitutes/reanchors measured state.
    The unmodified requested IK pose remains the Cartesian task objective.
    Native analytic limits still govern all physical reference derivatives.
    No button state, accumulated stop timer or error-triggered freeze exists.
    """
    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self._feedback_pose = None
        self._full_request = None
        self.progress_factor = 1.

    def prepare_feedback(self, q, kp, resistance_nm):
        q,kp,resistance=[np.asarray(x,float) for x in (q,kp,resistance_nm)]
        if (any(x.shape!=(6,) for x in (q,kp,resistance))
                or not np.isfinite(np.r_[q,kp,resistance]).all()
                or np.any(kp<=0) or np.any(resistance<=0)):
            raise ValueError('Progress feedback requires finite measured pose and positive stiffness/resistance scales')
        self._feedback_pose = q.copy()
        self._feedback_stiffness = kp.copy()
        self._resistance_scale = resistance.copy()

    def _requested_pose_target(self, requested):
        return self._full_request if self._full_request is not None else requested

    def step(self, target, dt):
        target=self._vector(target,'target')
        if self._feedback_pose is None:
            raise RuntimeError('Prepare measured feedback before progressing the candidate')
        # Compliance under the configured resistance is a scale, not an error
        # boundary. One factor applies to the whole endpoint; every legal goal
        # remains reachable even when steady tracking error is nonzero.
        pressure=np.max(abs(self._feedback_stiffness*(self.p-self._feedback_pose))/self._resistance_scale)
        factor=float(1./np.hypot(1.,pressure))
        self._full_request=np.clip(target,self.lower,self.upper)
        staged=self.p+factor*(self._full_request-self.p)
        try:
            result=super().step(staged,dt)
            self.progress_factor=factor
            self.last_diagnostic['feedback_progress_factor']=factor
            return result
        finally:
            self._full_request=None

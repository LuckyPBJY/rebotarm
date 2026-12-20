"""Continuous, one-sided MIT drive protection near real-arm joint limits.

Instead of moving a position reference at a measured-position threshold, limit
the non-damping part of MIT drive using a feedforward correction. The position
trajectory and its velocity therefore remain a pair. Effective protocol gains
must be used: DM MIT kd is clipped to5 even when the caller requests20.
This is a command-law bound, not a hardware force measurement or safety proof.
"""
from __future__ import annotations
import numpy as np


class ContinuousLimitGuard:
    def __init__(self,lower,upper,margin,lead,*,inward_reserve=False):
        self.lower=np.asarray(lower,dtype=float).copy()
        self.upper=np.asarray(upper,dtype=float).copy()
        self.margin=float(margin);self.lead=float(lead)
        self.inward_reserve=bool(inward_reserve)
        self.gravity_reference=np.zeros_like(self.lower)
        self.reserve_activation=1.
        if (self.lower.shape!=self.upper.shape or not np.isfinite(np.r_[self.lower,self.upper,self.margin,self.lead]).all()
            or self.margin<=0 or self.lead<=0 or self.lead>self.margin
            or np.any(self.upper-self.lower<=4*self.margin)):
            raise ValueError('Invalid continuous joint-limit guard bounds')

    def weights(self,q):
        q=np.asarray(q,dtype=float)
        def blend(distance):
            x=np.clip((2*self.margin-distance)/self.margin,0.,1.)
            return x*x*(3.-2.*x)
        return blend(q-self.lower),blend(self.upper-q)

    def apply(self,p,v,q,kp,kd_effective,ff):
        """Return corrected FF and diagnostics; retain measured-speed damping.

        Actual motor torque is drive-kd_effective*v_measured. Do not cancel that
        damping with the host velocity estimate. All other outward drive terms,
        including transferred support and friction, pass through this guard.
        """
        p,v,q,kp,kd,ff=[np.asarray(x,dtype=float) for x in (p,v,q,kp,kd_effective,ff)]
        if any(x.shape!=self.lower.shape for x in (p,v,q,kp,kd,ff)) or not np.isfinite(np.r_[p,v,q,kp,kd,ff]).all():
            raise ValueError('Guard requires finite per-joint vectors')
        wl,wu=self.weights(q)
        drive=kp*(p-q)+kd*v+ff
        def cap(distance):
            x=np.clip((distance-self.margin)/self.margin,0.,1.)
            finite=x<1.
            growth=np.zeros_like(x)
            np.divide(x*x,(1.-x)**2,out=growth,where=finite)
            result=kp*np.minimum(self.lead,np.maximum(distance,0.))+np.maximum(kp,1.)*self.margin*growth
            return np.where(finite,result,np.inf)
        # An absolute cap is idempotent: transferring its already-limited drive
        # into a hold bias must not apply a second fractional force reduction.
        cap_up=cap(self.upper-q);cap_down=-cap(q-self.lower)
        reserve_lower=np.zeros_like(q);reserve_upper=np.zeros_like(q)
        if self.inward_reserve:
            # Use the existing physical buffer and lead only. A zero outward
            # cap at the boundary cannot resist an unmodelled outward load;
            # retain a bounded inward drive there. References are unchanged.
            gravity=np.asarray(self.gravity_reference,float)
            if (gravity.shape!=q.shape or not np.isfinite(gravity).all()
                    or not np.isfinite(self.reserve_activation) or not 0<=self.reserve_activation<=1):
                raise ValueError('Invalid physical guard support reference')
            reserve_lower=self.reserve_activation*kp*self.lead*np.clip(1.-(q-self.lower)/self.margin,0.,1.)**2
            reserve_upper=self.reserve_activation*kp*self.lead*np.clip(1.-(self.upper-q)/self.margin,0.,1.)**2
            # Bound excess drive relative to nominal gravity. Do not discard
            # the torque needed simply to balance the arm's weight.
            cap_down=cap_down+gravity+reserve_lower+kp*np.maximum(self.lower-q,0.)
            cap_up=cap_up+gravity-reserve_upper-kp*np.maximum(q-self.upper,0.)
        safe=np.clip(drive,cap_down,cap_up)
        return ff+(safe-drive),dict(weight_lower=wl,weight_upper=wu,drive_before=drive,drive_after=safe,correction=safe-drive,
                                   drive_lower=cap_down,drive_upper=cap_up,
                                   inward_reserve_lower=reserve_lower,inward_reserve_upper=reserve_upper)

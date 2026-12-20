#!/usr/bin/env python3
"""Offline checks of calibration trajectory, dwell eligibility and abort support."""
from collections import deque
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from collect_static_support import curve, hold_transfer, settled, stalled_axes, KP,KD


def main():
    a=np.zeros(6);b=np.array([.5,-1.,-.8,.2,-.1,.3])
    times=np.arange(0,70,.001)
    values=[curve(a,b,t) for t in times]
    p=np.array([x[0] for x in values]);v=np.array([x[1] for x in values])
    assert abs(v).max()<=.030001
    assert abs(np.diff(v,axis=0)/.001).max()<=.05001
    assert np.all(p<=np.maximum(a,b)+1e-12) and np.all(p>=np.minimum(a,b)-1e-12)
    assert np.allclose(p[0],a) and np.allclose(p[-1],b)
    assert np.allclose(v[0],0) and np.allclose(v[-1],0)
    q=np.array([.01,-1,-.7,.2,.1,.3]);ref=q+np.array([.01,.1,-.1,.02,0,0]);vel=np.ones(6)*.02;bias=np.array([.1,8.,-5.,1.,0,0])
    new_ref,new_bias=hold_transfer(q,ref,vel,bias)
    actual_v=np.ones(6)*.01
    before=KP*(ref-q)+KD*(vel-actual_v)+bias
    after=KP*(new_ref-q)-KD*actual_v+new_bias
    assert np.allclose(before,after),'Abort must preserve spring/velocity support'
    static=deque((t,q.copy(),np.zeros(6),bias.copy()) for t in np.arange(0,2,.02))
    assert settled(static,q,1.98)
    assert not settled(list(static)[:20],q,.38),'Short dwell rejected'
    assert not settled(static,q+.03,1.98),'Static tracking error rejected'
    moving=[(t,q.copy()+np.array([.01*t,0,0,0,0,0]),np.zeros(6),bias.copy()) for t in np.arange(0,2,.02)]
    assert not settled(moving,q,1.98),'Position drift rejected despite zero velocity field'
    bad_velocity=[(t,p,np.ones(6)*.1,tau) for t,p,v,tau in static]
    assert not settled(bad_velocity,q,1.98)
    timer=np.zeros(6)
    for _ in range(30):timer=stalled_axes(np.ones(6)*np.radians(1),np.zeros(6),timer,.02)
    assert timer.max()>.5,'Stuck joint must abort before accumulating large preload'
    assert not stalled_axes(np.ones(6)*np.radians(1),np.ones(6)*.03,timer,.02).any()
    assert not stalled_axes(np.ones(6)*np.radians(.2),np.zeros(6),timer,.02).any()
    print('PASS: coordinated speed/acceleration, endpoint rest, no overshoot, bumpless hold, drift/short/velocity/error dwell rejection, stuck-joint windup guard. No hardware API.')


if __name__=='__main__':main()

"""Original-frame repeated breakaway events; no interpolation or button input."""
import numpy as np

from fit_timed_friction_model import POSITION_CODE
from audit_native_actuator_response import wire_value


def observed_events(capture):
    t,q,v=capture['t'],capture['q'][:,2],capture['v'][:,2]
    events=[];last=-1.
    for i in range(1,len(t)):
        if t[i]>capture['original_first_stop_s']+1e-9:break
        if abs(v[i])<.06 or abs(v[i-1])>=.06 or t[i]-last<.3:continue
        direction=int(np.sign(v[i]));quiet=None
        for end in range(i-1,max(-1,int(np.searchsorted(t,t[i]-.2))-1),-1):
            begin=int(np.searchsorted(t,t[end]-.08,side='right')-1)
            if begin<0:continue
            if max(abs(v[begin:end+1]))<=.025 and np.ptp(q[begin:end+1])<=2*POSITION_CODE+2e-6:
                quiet=end;break
        if quiet is None:continue
        confirm=int(np.searchsorted(t,t[i]+.12))
        if confirm>=len(t) or direction*(q[confirm]-q[quiet])<2*POSITION_CODE:continue
        end=min(len(t),int(np.searchsorted(t,t[i]+.25,side='right')))
        peak=i+int(np.argmax(direction*v[i:end]))
        events.append(dict(original_onset_row=i,preceding_quiet_row=quiet,original_peak_row=peak,
            onset_s=float(t[i]),preceding_quiet_s=float(t[quiet]),peak_s=float(t[peak]),direction=direction,
            peak_speed_rad_s=float(direction*v[peak]),window_begin_s=float(t[quiet]-.05),window_end_s=float(t[end-1])))
        last=t[i]
    return events


def compare_events(t,model_velocity,events):
    """Compare velocities already represented in the recorded feedback format."""
    result=[]
    for event in events:
        mask=(t>=event['window_begin_s'])&(t<=event['window_end_s'])
        ids=np.flatnonzero(mask);signed=event['direction']*model_velocity[ids]
        peak=float(max(signed));fast=ids[signed>=.06]
        onset=float(t[fast[0]]) if len(fast) else None
        timing=onset is not None and abs(onset-event['onset_s'])<=.1
        peak_error=abs(peak/event['peak_speed_rad_s']-1.)
        result.append(dict(**event,predicted_onset_s=onset,predicted_peak_speed_rad_s=peak,
            relative_peak_error=peak_error,direction_time_and_peak_matched=bool(timing and peak_error<=.2)))
    return result


def constraint_loss(capture,model_q,model_v,events):
    """Compare continuous model states through the SAME final feedback codec.

    Inputs are unencoded physical model states. Original observations are not
    modified. J3/4340P uses the reviewed16-bit position and12-bit +/-10rad/s
    velocity mapping. Raw-state bin residuals can still guide other optimizer
    terms, but discrete event penalties must match the final acceptance test.
    """
    model_q=wire_value(model_q,-12.5,12.5,16)
    model_v=wire_value(model_v,-10.,10.,12)
    t=capture['t'];q,v=capture['q'][:,2],capture['v'][:,2]
    moving=(abs(v)>.015)|(abs(model_v)>.015)
    q95=float(np.percentile(abs(np.degrees(model_q-q)),95))
    vrms=float(np.sqrt(np.mean((model_v[moving]-v[moving])**2))) if np.any(moving) else 0.
    penalty=(max(0.,q95-.75)/.1)**2+(max(0.,vrms-.03)/.005)**2
    details=compare_events(t,model_v,events)
    for e in details:
        penalty+=(max(0.,e['relative_peak_error']-.2)/.1)**2/max(len(details),1)
        # A smooth local speed target guides the optimizer even if it has not
        # crossed the onset threshold yet; the final timing gate stays strict.
        near=(t>=e['onset_s']-.1)&(t<=e['onset_s']+.1)
        attained=float(max(e['direction']*model_v[near]))
        penalty+=(max(0.,.06-attained)/.01)**2/max(len(details),1)
        before=(t>=e['window_begin_s'])&(t<e['onset_s']-.1)
        if np.any(before):penalty+=(max(0.,float(max(e['direction']*model_v[before]))-.06)/.01)**2/max(len(details),1)
    critical=np.flatnonzero(abs(v)>.2)
    if len(critical):
        epoch=t[critical[0]];direction=np.sign(v[critical[0]])
        near=abs(t-epoch)<=.1;early=t<epoch-.1
        penalty+=(max(0.,.2001-float(max(direction*model_v[near])))/.01)**2
        if np.any(early):penalty+=(max(0.,float(max(abs(model_v[early])))-.1999)/.01)**2
    return float(penalty)

"""Real recording provenance; unavailable cache timing stays explicitly unknown."""
import numpy as np

FEEDBACK_DEFINITION=(
    'Host decoder/cache provenance, not motor hardware acquisition timestamps. '
    'complete=0 never denotes a fresh full-arm observation. '
    'raw_* retain the attempted batch values; missing axes remainNaN. '
    'On acquisition failure ordinary obs retains its last complete snapshot and '
    'its original read timestamp/feedback_sequence; fault=1 marks the held data. '
    'No observed state is interpolated or rewritten. '
    'Absent legacy provenance: known=0, sequence=0, time bounds=-1.'
    ' Optional acquisition attempts are recorded separately, at most2; flattened '
    'attempt arrays contain attempt1 axes1..7 followed by attempt2 axes1..7. '
    'Main raw values and time bounds always belong to the last actual attempt, '
    'never a merged or interpolated state. Acquisition times include both attempts.'
)
FEEDBACK_SPEC={
    'known':((),np.uint8),'complete':((),np.uint8),'fault':((),np.uint8),
    'status':((),np.int16),'read_start_ns':((),np.int64),'read_end_ns':((),np.int64),
    'native_elapsed_ns':((),np.uint64),'capture_offset_ns':((),np.uint64),
    **{n:((7,),np.uint8) for n in ('valid','fresh','request_submitted','request_error','motor_status')},
    **{n:((7,),np.uint64) for n in ('update_sequence','decoded_age_ns')},
    **{n:((7,),np.int64) for n in ('decoded_time_lower_ns','decoded_time_upper_ns')},
    **{n:((7,),np.float64) for n in ('raw_position','raw_velocity','raw_torque')},
    'attempt_count':((),np.uint8),'acquisition_start_ns':((),np.int64),'acquisition_end_ns':((),np.int64),
    'attempt_status':((2,),np.int16),'attempt_read_start_ns':((2,),np.int64),'attempt_read_end_ns':((2,),np.int64),
    'attempt_complete':((2,),np.uint8),
    'attempt_fresh':((14,),np.uint8),'attempt_update_sequence':((14,),np.uint64),
    'attempt_decoded_time_lower_ns':((14,),np.int64),'attempt_decoded_time_upper_ns':((14,),np.int64),
    **{n:((14,),np.float64) for n in ('attempt_raw_position','attempt_raw_velocity','attempt_raw_torque')},
}


def feedback_values(values=None):
    values=values or {};result={}
    for name,(shape,dtype) in FEEDBACK_SPEC.items():
        default=(np.full(shape,np.nan) if np.issubdtype(dtype,np.floating) else
                 np.full(shape,-1) if name in ('status','decoded_time_lower_ns','decoded_time_upper_ns','attempt_status',
                                               'attempt_decoded_time_lower_ns','attempt_decoded_time_upper_ns') else
                 np.full(shape,np.iinfo(np.uint64).max) if name=='decoded_age_ns' else np.zeros(shape))
        result[name]=np.asarray(values.get(name,default),dtype=dtype).copy()
    return result


def feedback_snapshot(frame,*,fault=False,read_start_ns=None,read_end_ns=None):
    result=feedback_values();result['fault']=np.uint8(fault)
    if frame is None:
        result['read_start_ns']=np.int64(read_start_ns or 0)
        result['read_end_ns']=np.int64(read_end_ns or 0)
        return result
    if frame.position.shape!=(7,):raise ValueError('Recording requires all seven feedback axes')
    result.update(known=np.uint8(1),complete=np.uint8(frame.complete),status=np.int16(frame.status),
        read_start_ns=np.int64(frame.read_start_ns),read_end_ns=np.int64(frame.read_end_ns),
        native_elapsed_ns=np.uint64(frame.native_elapsed_ns),capture_offset_ns=np.uint64(frame.capture_offset_ns))
    for name,field in dict(valid='valid',fresh='fresh',request_submitted='request_submitted',request_error='request_error',
        motor_status='motor_status',update_sequence='sequence',decoded_age_ns='decoded_age_ns',
        decoded_time_lower_ns='decoded_time_lower_ns',decoded_time_upper_ns='decoded_time_upper_ns',
        raw_position='position',raw_velocity='velocity',raw_torque='torque').items():
        result[name]=np.asarray(getattr(frame,field),dtype=FEEDBACK_SPEC[name][1]).copy()
    attempts=frame.attempts or (frame,)
    if len(attempts)>2:raise ValueError('Feedback recording supports at most two attempts')
    result['attempt_count']=np.uint8(len(attempts))
    result['acquisition_start_ns']=np.int64(frame.acquisition_start_ns or frame.read_start_ns)
    result['acquisition_end_ns']=np.int64(frame.acquisition_end_ns or frame.read_end_ns)
    for i,attempt in enumerate(attempts):
        for name,field in (('attempt_status','status'),('attempt_read_start_ns','read_start_ns'),('attempt_read_end_ns','read_end_ns')):
            result[name][i]=getattr(attempt,field)
        result['attempt_complete'][i]=int(attempt.complete)
        for name,field in dict(attempt_fresh='fresh',attempt_update_sequence='sequence',
            attempt_decoded_time_lower_ns='decoded_time_lower_ns',attempt_decoded_time_upper_ns='decoded_time_upper_ns',
            attempt_raw_position='position',attempt_raw_velocity='velocity',attempt_raw_torque='torque').items():
            result[name][i*7:(i+1)*7]=getattr(attempt,field)
    return result

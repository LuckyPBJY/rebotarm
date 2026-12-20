"""Optional ordered native feedback batch, without observation interpolation.

Only an explicitly selected SDK exposing this additive ABI can use the reader.
The installed legacy SDK is never silently treated as provenance-capable.
Reported times bound host cache decoding, not motor hardware sampling.
"""
from dataclasses import dataclass,replace
import ctypes as ct
import json
import hashlib
from pathlib import Path
import time
import numpy as np

UNKNOWN_AGE=np.iinfo(np.uint64).max


class _Provenance(ct.Structure):
    _fields_=[('update_sequence',ct.c_uint64),('decoded_age_ns',ct.c_uint64)]


class _Batch(ct.Structure):
    _fields_=[('status',ct.c_uint32),('count',ct.c_uint32),
              ('requested_mask',ct.c_uint64),('request_error_mask',ct.c_uint64),
              ('fresh_mask',ct.c_uint64),('elapsed_ns',ct.c_uint64),('capture_offset_ns',ct.c_uint64)]


@dataclass(frozen=True)
class FeedbackFrame:
    position: np.ndarray
    velocity: np.ndarray
    torque: np.ndarray
    temperature_mos: np.ndarray
    temperature_rotor: np.ndarray
    motor_status: np.ndarray
    valid: np.ndarray
    sequence: np.ndarray
    decoded_age_ns: np.ndarray
    decoded_time_lower_ns: np.ndarray
    decoded_time_upper_ns: np.ndarray
    fresh: np.ndarray
    request_submitted: np.ndarray
    request_error: np.ndarray
    status: int
    read_start_ns: int
    read_end_ns: int
    native_elapsed_ns: int
    capture_offset_ns: int
    complete: bool
    issues: tuple
    attempts: tuple = ()
    acquisition_start_ns: int = 0
    acquisition_end_ns: int = 0

    def __post_init__(self):
        for name,value in vars(self).items():
            if isinstance(value,np.ndarray):
                value=value.copy();value.setflags(write=False);object.__setattr__(self,name,value)

    def require_complete(self):
        if not self.complete:raise FeedbackAcquisitionError(self)
        return self


class FeedbackAcquisitionError(RuntimeError):
    def __init__(self,frame=None,reason=None):
        self.frame=frame
        super().__init__('Feedback batch incomplete: '+(', '.join(frame.issues) if frame is not None else str(reason)))


class NativeFeedbackReader:
    def __init__(self,*,timeout_s=.004,maximum_skew_s=.002,expected_library_hash=None,
                 total_timeout_s=None,_lib=None,_clock_ns=time.monotonic_ns):
        if (not np.isfinite([timeout_s,maximum_skew_s]).all() or not 0<maximum_skew_s<=timeout_s<=.02):
            raise ValueError('Feedback budget must satisfy0<skew<=timeout<=20ms')
        self.timeout_us=int(round(timeout_s*1e6));self.skew_us=int(round(maximum_skew_s*1e6))
        if self.skew_us<1 or self.timeout_us<1:raise ValueError('Feedback budgets require at least one microsecond')
        if total_timeout_s is not None and (not np.isfinite(total_timeout_s) or not timeout_s<total_timeout_s<=.02):
            raise ValueError('Retry budget must exceed attempt timeout and remain within20ms')
        self.total_timeout_us=None if total_timeout_s is None else int(round(total_timeout_s*1e6))
        from motorbridge.abi import CState,get_abi
        self._state_type=CState;self._clock_ns=_clock_ns
        lib=get_abi().lib if _lib is None else _lib
        try:
            lib.motor_abi_capabilities_json.restype=ct.c_char_p
            lib.motor_abi_capabilities_json.argtypes=[]
            capabilities=json.loads(lib.motor_abi_capabilities_json())
            feature=capabilities['features']['damiao_feedback_batch_v1']
            expected=dict(decoder_sequence=True,common_snapshot_cutoff=True,hardware_sample_timestamp=False,
                          capture_offset_relative_to_ffi_start=True,state_size_bytes=ct.sizeof(CState),
                          provenance_size_bytes=ct.sizeof(_Provenance),batch_size_bytes=ct.sizeof(_Batch))
            if any(feature.get(k)!=v for k,v in expected.items()):raise ValueError('Unsupported feedback batch layout or time semantics')
            read=lib.motor_controller_read_damiao_feedback_v1
        except (AttributeError,KeyError,TypeError,json.JSONDecodeError) as error:
            raise ValueError('Selected SDK lacks ordered feedback batch v1; no device may be opened for this candidate') from error
        read.argtypes=[ct.c_void_p,ct.POINTER(ct.c_uint16),ct.c_uint32,ct.c_uint32,ct.c_uint32,
                       ct.POINTER(CState),ct.POINTER(_Provenance),ct.POINTER(_Batch)]
        read.restype=ct.c_int32;self._read=read;self.capabilities=feature.copy()
        name=getattr(lib,'_name',None)
        path=Path(name).resolve() if name and Path(name).is_file() else None
        self.library_path=None if path is None else str(path)
        self.library_sha256=None if path is None else hashlib.sha256(path.read_bytes()).hexdigest()
        if expected_library_hash is not None and self.library_sha256!=expected_library_hash:
            raise ValueError('Feedback SDK library changed after launch preflight')

    def describe(self):
        return dict(protocol='damiao_feedback_batch_v1',timeout_s=self.timeout_us/1e6,
                    total_timeout_s=None if self.total_timeout_us is None else self.total_timeout_us/1e6,
                    maximum_attempts=1 if self.total_timeout_us is None else 2,
                    retry_policy='none' if self.total_timeout_us is None else 'whole_group_once_with_remaining_host_budget',
                    library_path=self.library_path,library_sha256=self.library_sha256,
                    maximum_decoder_skew_s=self.skew_us/1e6,time_source='host_decoder_cache',
                    motor_hardware_timestamp=False,observations_interpolated=False,
                    unsupported_sdk_policy='reject_before_device_open',
                    incomplete_batch_policy='explicit_error_with_raw_partial_frame')

    def read(self,controller,motor_ids):
        first=self._read_once(controller,motor_ids)
        if self.total_timeout_us is None:return first
        deadline=first.read_start_ns+self.total_timeout_us*1000
        now=int(self._clock_ns())
        retryable={'native_status_1','not_all_axes_fresh','host_deadline_exceeded',
                   'decoder_skew_exceeded','cache_age_upper_bound_exceeded'}
        if first.complete or not set(first.issues)<=retryable or now>=deadline:
            final=first;attempts=(first,)
        else:
            remaining=(deadline-now)//1000
            if remaining<1:
                final=first;attempts=(first,)
            else:
                next_frame=self._read_once(controller,motor_ids,timeout_us=min(self.timeout_us,remaining),deadline_ns=deadline)
                final=first if next_frame is None else next_frame
                attempts=(first,) if next_frame is None else (first,next_frame)
                now=int(self._clock_ns())
        issues=final.issues
        if now>=deadline:issues=issues+('acquisition_deadline_exceeded',)
        return replace(final,complete=final.complete and now<deadline,issues=issues,attempts=attempts,
                       acquisition_start_ns=first.read_start_ns,acquisition_end_ns=now)

    def _read_once(self,controller,motor_ids,*,timeout_us=None,deadline_ns=None):
        timeout_us=self.timeout_us if timeout_us is None else int(timeout_us)
        raw=np.asarray(motor_ids)
        if (raw.ndim!=1 or not 1<=len(raw)<=64 or raw.dtype.kind not in 'iu'
                or np.any(raw<0) or np.any(raw>65535) or len(np.unique(raw))!=len(raw)):
            raise ValueError('Expected unique integer motor IDs')
        n=len(raw);ids=(ct.c_uint16*n)(*map(int,raw));states=(self._state_type*n)()
        provenance=(_Provenance*n)();batch=_Batch()
        try:ptr=controller._require_open()
        except Exception as error:raise FeedbackAcquisitionError(reason='controller unavailable') from error
        start=int(self._clock_ns())
        if deadline_ns is not None:
            timeout_us=min(timeout_us,(deadline_ns-start)//1000)
            if timeout_us<1:return None
        skew_us=min(self.skew_us,timeout_us)
        try:result=self._read(ptr,ids,n,timeout_us,skew_us,states,provenance,ct.byref(batch))
        except Exception as error:raise FeedbackAcquisitionError(reason='native acquisition call raised') from error
        end=int(self._clock_ns())
        if result!=0:raise FeedbackAcquisitionError(reason='native call failed; no state published')
        if batch.count!=n:raise FeedbackAcquisitionError(reason='native count mismatch; no state published')
        requested=np.array([bool(batch.requested_mask&(1<<j)) for j in range(n)])
        errors=np.array([bool(batch.request_error_mask&(1<<j)) for j in range(n)])
        fresh=np.array([bool(batch.fresh_mask&(1<<j)) for j in range(n)])
        present=np.array([bool(s.has_value) for s in states])
        values=np.array([[s.pos,s.vel,s.torq,s.t_mos,s.t_rotor] for s in states],float)
        valid=present&np.isfinite(values).all(axis=1)
        # Reject malformed data for control, but retain every reported field
        # for diagnosis. Only a genuinely absent packet has no raw values.
        values[~present]=np.nan
        sequence=np.array([m.update_sequence for m in provenance],dtype=np.uint64)
        age=np.array([m.decoded_age_ns for m in provenance],dtype=np.uint64)
        known=present&(sequence>0)&(age<np.iinfo(np.int64).max)
        lower=np.full(n,-1,dtype=np.int64);upper=lower.copy();issues=[]
        elapsed=end-start;native=int(batch.elapsed_ns);offset=int(batch.capture_offset_ns)
        time_valid=0<=offset<=native<=elapsed
        if time_valid:
            # Native call start lies within[start,end-native]. Keep that whole
            # interval: no single guessed timestamp, no adjusted joint value.
            lower[known]=start+offset-age[known].astype(np.int64)
            upper[known]=end-native+offset-age[known].astype(np.int64)
        else:issues.append('invalid_native_time_bounds')
        if batch.status!=0:issues.append(f'native_status_{int(batch.status)}')
        if any(int(mask)&~((1<<n)-1) for mask in (batch.requested_mask,batch.request_error_mask,batch.fresh_mask)):
            issues.append('invalid_native_axis_mask')
        if not np.all(valid):issues.append('missing_or_invalid_samples')
        if not np.all(known):issues.append('unknown_cache_provenance')
        if not np.all(fresh):issues.append('not_all_axes_fresh')
        if not np.all(requested) or np.any(errors):issues.append('feedback_request_not_fully_submitted')
        if elapsed>timeout_us*1000 or elapsed<0:issues.append('host_deadline_exceeded')
        if time_valid and np.all(known):
            if np.any(lower<0):issues.append('invalid_decoder_time_bounds')
            if int(age.max())-int(age.min())>skew_us*1000:issues.append('decoder_skew_exceeded')
            if np.any(end-lower>timeout_us*1000):issues.append('cache_age_upper_bound_exceeded')
        return FeedbackFrame(values[:,0],values[:,1],values[:,2],values[:,3],values[:,4],
            np.array([s.status_code for s in states],np.uint8),valid,sequence,age,lower,upper,
            fresh,requested,errors,int(batch.status),start,end,native,offset,not issues,tuple(issues))

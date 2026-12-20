"""Explicit local J3 trial; never selected by normal teleoperation profiles.

Preload one calibrated J3 candidate and the original friction law for a later
J2-only diagnostic. Profile selection requires stationary supported hold after
completion; it changes neither the current supporting force nor motion targets.
No measured-speed/hardware fault can be cleared by selecting a profile.
"""
import copy
import hashlib
import json
from pathlib import Path
import queue
import io
import itertools
import pinocchio as pin

import numpy as np

from .joint_probe_owner import ProbeOwner
from .recoverable_probe_owner import RecoverableProbeOwner
from .low_speed_friction_candidate import LowSpeedFrictionCandidate
from .motion_friction import MotionFriction
from . import config as C
from .joint_velocity_damping import JointVelocityDamping


def clone_baseline(model):
    return MotionFriction(model.coulomb,coverage=model.coverage,rate=model.rate,
        transfer_rate=model.transfer_rate,eps_v=model.eps_v,transfer_enabled=model.transfer_enabled,
        load_coefficient=model.load_coefficient,retire_static_share=model.retire_static_share,rate_policy=model.rate_policy)


class LocalLoadCorrection:
    def __init__(self,baseline,offset):
        self.baseline=baseline;self.model=baseline.model;self.offset=np.zeros(6);self.offset[2]=float(offset)
    def torque(self,q):return self.baseline.torque(q)+self.offset


def configure_trial(controller,calibration_dir,*,initial_profile='J3_C085'):
    if controller._last_command is not None:raise ValueError('Configure a trial before enable only')
    if initial_profile not in ('J3_C085','J3_KINETIC','J3_KINETIC_D2','J3_KINETIC_D5'):raise ValueError('Unknown initial profile')
    directory=Path(calibration_dir).resolve()
    report_path=directory/'local_plant_candidate_comparison.json';resolved_path=directory/'resolved_support_candidate_comparison.json'
    paths=[report_path,resolved_path,directory/'resolved_support_stress_comparison.json',directory/'probe_arrays.npz',directory/'breakaway_analysis.json']
    kinetic_profile=initial_profile.startswith('J3_KINETIC')
    damping_gain=2. if initial_profile=='J3_KINETIC_D2' else 5. if initial_profile=='J3_KINETIC_D5' else 0.
    if kinetic_profile:paths.append(directory/'kinetic_support_stress_comparison.json')
    elif initial_profile!='J3_C085':raise ValueError('Unknown initial profile')
    if damping_gain:paths.append(directory/'damping_support_stress_comparison.json')
    if damping_gain and (directory/'physical_reproduction_validation.json').exists():paths.append(directory/'physical_reproduction_validation.json')
    payload={p.name:p.read_bytes() for p in paths}
    report=json.loads(payload[report_path.name]);resolved=json.loads(payload[resolved_path.name])
    stress=json.loads(payload['resolved_support_stress_comparison.json'])
    if kinetic_profile:
        stress=json.loads(payload['kinetic_support_stress_comparison.json'])
        if stress.get('kinetic_only_candidate') is not True:raise ValueError('Kinetic trial lacks its own uncertainty review')
    raw=np.load(io.BytesIO(payload['probe_arrays.npz']));center=raw['q'][0].copy()
    analysis=json.loads(payload['breakaway_analysis.json'])
    if analysis['nominal_urdf_sha256']!=hashlib.sha256(Path(C.DEFAULT_REAL_URDF_PATH).read_bytes()).hexdigest():
        raise ValueError('Calibration URDF differs from the real-arm model')
    if center.shape!=(6,) or not np.isfinite(center).all():raise ValueError('Invalid local calibration center')
    if not report['baseline_reproduction_gate_passed'] or not resolved['baseline_reproduction_gate_passed']:
        raise ValueError('Local model has not passed its declared held-out reproduction gate')
    if (not stress.get('uncertainty_stress') or not stress.get('candidate_within_existing_probe_guards')
            or len(stress.get('candidate_comparisons',[]))<34
            or stress.get('maximum_initial_support_transfer_error_nm',1.)>1e-9):
        raise ValueError('Resolved support candidate has not passed its uncertainty stress review')
    best=report['selected_on_slow_training_only']
    cases=stress['candidate_comparisons']
    for case in cases:
        if (not case.get('candidate') or not case.get('resolved_local_support') or case.get('coverage')!=.85
                or case.get('additional_damping')!=0. or case.get('actual_peak_speed_rad_s',1.)>.2
                or case.get('maximum_reference_error_deg',10.)>6.5 or case.get('guard_rows',1)!=0
                or case.get('initial_same_pose_support_transfer_error_nm',1.)>1e-9):
            raise ValueError('A stress case fails the unchanged probe guards')
    for delay,mi,ds,dg,vw in itertools.product((0,1),(.7,1.3),(-.15,.15),(-.25,.25),(.7,1.3)):
        expected=(delay,best['inertia_scale']*mi,best['static_force_nm']+ds,dg,best['velocity_weakening_width_rad_s']*vw)
        if not any(np.allclose([case['feedback_delay_ticks'],case['inertia_scale'],case['static_force_nm'],
                case['plant_load_offset_delta_nm'],case['velocity_weakening_width_rad_s']],expected,rtol=0,atol=1e-10) for case in cases):
            raise ValueError('Uncertainty stress is missing a required corner')
    for source,expected_hash in stress.get('source_sha256',{}).items():
        if hashlib.sha256(Path(source).read_bytes()).hexdigest()!=expected_hash:
            raise ValueError('Uncertainty stress source changed; review it again')
    for key in ('effective_local_load_offset_nm','kinetic_friction_nm'):
        if not np.isclose(report[key],resolved[key],rtol=0,atol=1e-12) or not np.isclose(report[key],stress[key],rtol=0,atol=1e-12):
            raise ValueError('Calibration reports disagree')
    params=dict(kinetic=float(report['kinetic_friction_nm']),static=float(best['static_force_nm']),
        width=float(best['velocity_weakening_width_rad_s']),offset=float(report['effective_local_load_offset_nm']),coverage=.85)
    if not (0<params['kinetic']<=params['static']<=3.5 and abs(params['offset'])<=1. and .005<=params['width']<=.1):
        raise ValueError('Local parameters outside reviewed trial range')
    baseline=clone_baseline(controller.motion_friction)
    candidate=LowSpeedFrictionCandidate(baseline,kinetic_j3=params['kinetic'],static_j3=params['static'],
        coverage=params['coverage'],velocity_width=params['width'])
    if kinetic_profile:
        coulomb=baseline.coulomb.copy();coulomb[2]=params['kinetic']
        candidate=MotionFriction(coulomb,coverage=params['coverage'],rate=baseline.rate,
            transfer_rate=baseline.transfer_rate,eps_v=.005,transfer_enabled=baseline.transfer_enabled,
            load_coefficient=baseline.load_coefficient,retire_static_share=True,rate_policy='force_slew_zero_velocity_reset')
    controller.gravity_support.model=LocalLoadCorrection(controller.gravity_support.model,params['offset'])
    controller.motion_friction=candidate
    available_damping=[]
    physical_reproduction=json.loads(payload['physical_reproduction_validation.json']) if 'physical_reproduction_validation.json' in payload else {}
    if damping_gain:
        damping_review=json.loads(payload['damping_support_stress_comparison.json'])
        if damping_review.get('damping_gain_trial') is not True or damping_review.get('kinetic_only_candidate') is not True:raise ValueError('Missing damping review')
        for source,expected_hash in damping_review.get('source_sha256',{}).items():
            if hashlib.sha256(Path(source).read_bytes()).hexdigest()!=expected_hash:raise ValueError('Damping review source changed')
        for gain in (2.,5.):
            selected=[r for r in damping_review['candidate_comparisons'] if r['additional_damping']==gain]
            if len(selected)>=18 and all(r['actual_peak_speed_rad_s']<=.2 and r['maximum_reference_error_deg']<=6.5 and r['guard_rows']==0 for r in selected):available_damping.append(gain)
        if damping_gain not in available_damping:raise ValueError('Requested damping exceeds reviewed model guards')
        controller.velocity_feedback=JointVelocityDamping(controller.velocity_feedback,damping_gain)
    profile=dict(kind='experimental_local_J3_velocity_weakening_v1',hardware_validated=False,
        calibration_dir=str(directory),calibration_center_rad=center.tolist(),parameters=params,
        initial_profile=initial_profile,preloaded_profiles=[initial_profile,'J2_BASELINE']+(['J3_KINETIC_D5'] if damping_gain and 5. in available_damping else []),
        additional_damping_gain=damping_gain,reviewed_damping_gains=available_damping,
        live_trial_allowed=not damping_gain or physical_reproduction.get('all_physical_reproduction_cases_passed') is True,
        physical_reproduction_passed=physical_reproduction.get('all_physical_reproduction_cases_passed',False),
        friction_policy='kinetic_force_slew_without_measured_speed_boost' if kinetic_profile else 'velocity_weakening_force_slew',
        unchanged=['Kp','Kd','Ki','motion_limits','URDF','gripper_calibration'],
        start_qualification='nominal_path_inertia_and_projected_load_uncertainty_envelope',nominal_inertia_ratio_range=[.7,1.3],
        projected_load_offset_uncertainty_nm=.25,
        calibrated_residual_is_subset_of_hold_bias=True,
        J2_BASELINE_means='Original friction policy; experimental J3 load correction and any selected software damping remain active',
        calibration_sha256={name:hashlib.sha256(data).hexdigest() for name,data in payload.items()},
        source_files=[str(Path(__file__).resolve()),str(Path(__file__).with_name('low_speed_friction_candidate.py')),
            str(Path(__file__).with_name('recoverable_probe_owner.py')),str(Path(__file__).with_name('joint_velocity_damping.py'))])
    nominal=controller.gravity_support.model.model
    nominal_data=nominal.createData()
    nominal_mass=float(pin.crba(nominal,nominal_data,np.r_[center,0.,0.])[2,2])
    nominal_load=float(pin.computeGeneralizedGravity(nominal,nominal_data,np.r_[center,0.,0.])[2])
    controller.local_trial=dict(metadata=profile,baseline=baseline,candidate=candidate,center=center,parameters=params,
        nominal=nominal,nominal_data=nominal_data,nominal_mass=nominal_mass,nominal_load=nominal_load)
    return copy.deepcopy(profile)


class J3LocalTrialOwner(RecoverableProbeOwner):
    probe_joint_order=(2,)
    extra_csv_columns=('experiment_profile','profile_generation','software_damping_gain')

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if not hasattr(self.c,'local_trial'):raise ValueError('Explicit calibrated controller configuration required')
        self.trial=self.c.local_trial;self.profile=self.trial['metadata']['initial_profile'];self.profile_generation=0
        self.profile_requests=queue.SimpleQueue();self.profile_events=[]

    def request(self,action):
        action=str(action).upper()
        if action.startswith('PROFILE_'):self.profile_requests.put(action.removeprefix('PROFILE_'))
        else:super().request(action)

    def _check_local_start(self):
        nominal=self.trial['nominal'];data=self.trial['nominal_data'];joint=2 if self.profile.startswith('J3_') else 1
        checks=[]
        for displacement in np.linspace(-self.settings.amplitude_rad,self.settings.amplitude_rad,9):
            q=self.frame.position[:6].copy();q[joint]+=displacement
            mass=float(pin.crba(nominal,data,np.r_[q,0.,0.])[2,2])
            load=float(pin.computeGeneralizedGravity(nominal,data,np.r_[q,0.,0.])[2])
            ratio=mass/self.trial['nominal_mass']
            projected=abs(self.trial['parameters']['offset']*(load-self.trial['nominal_load'])/max(abs(self.trial['nominal_load']),1.))
            if not .7<=ratio<=1.3 or projected>.25:
                raise ValueError('Nominal test path exceeds reviewed inertia/load uncertainty envelope')
            checks.append(dict(inertia_ratio=ratio,projected_load_offset_change_nm=projected))
        self.nominal_path_checks=checks

    def _start(self):
        self._check_local_start()
        super()._start()

    def _geometry_result(self):
        previous=self.probe
        ProbeOwner._geometry_result(self)
        if self.probe is None or self.probe is previous:return
        joint=2 if self.profile.startswith('J3_') else 1
        self.probe.legs=tuple(leg for leg in self.probe.legs if leg.joint==joint)
        if len(self.probe.legs)!=8:raise RuntimeError('Local profile lost reviewed probe legs')
        if self.profile.startswith('J3_'):
            bias=float(self.c.hold_bias[2]);bound=self.trial['parameters']['coverage']*self.trial['parameters']['kinetic']
            if abs(bias)>bound:
                self.fault('local_residual_outside_calibrated_static_bound');return
            # The identified load is already in gravity_support.model. This
            # bounded remainder becomes labelled friction, never extra torque.
            self.c.motion_friction.origin[2]=bias;self.c.motion_friction.carried[2]=bias
            self.c.motion_friction.weights[2]=1.

    def _select_profile(self,name):
        damping_change=name=='J3_KINETIC_D5' and self.profile=='J3_KINETIC_D2' and 5. in self.trial['metadata']['reviewed_damping_gains']
        if not damping_change and (name!='J2_BASELINE' or not self.profile.startswith('J3_')):raise ValueError('Only reviewed preloaded diagnostic transitions are allowed')
        if (self.phase!='complete_hold' or self.reason!='complete' or self.fatal_recovery_reasons
                or not self._stationary_hold() or not self.snapshot.get('observation_current')
                or self.history.fault or not np.all(self.history.final_accepted)):
            raise ValueError('Profile selection requires a successfully completed healthy stationary block')
        if np.max(abs(self.command.vel))>1e-10 or not self.c._holding:raise ValueError('Supported zero-velocity hold required')
        if damping_change:
            feedback=self.c.velocity_feedback;before=feedback.torque(np.zeros(6)).copy()
            feedback.gain=5.;after=feedback.torque(np.zeros(6)).copy();delta=after-before
            self.c.hold_bias-=delta;self.c._residual_origin-=delta
            self.profile=name;self.profile_generation+=1
            self.profile_events.append(dict(profile=name,host_mono_ns=int(self.clock_ns()),starts_motion=False,same_pose_force_transfer=True));return
        baseline=clone_baseline(self.trial['baseline']);old=self.c.motion_friction
        baseline.last_direction=old.last_direction.copy()
        # At zero reference velocity both dynamic corrections are zero. Keep
        # the entire held force; merely retain a bounded friction attribution.
        cap=baseline.coverage*baseline.effective_coulomb
        baseline.carried=np.sign(old.carried)*np.minimum(abs(old.carried),cap)
        baseline.origin=baseline.carried.copy()
        self.c.motion_friction=baseline;self.c._pending_friction_retirement=None
        self.profile=name;self.profile_generation+=1
        self.profile_events.append(dict(profile=name,host_mono_ns=int(self.clock_ns()),starts_motion=False))

    def _extra_record_values(self):return (self.profile,self.profile_generation,getattr(self.c.velocity_feedback,'gain',0.))

    def tick(self):
        super().tick()
        if self.released or self.release_failed:return
        while not self.profile_requests.empty():
            name=self.profile_requests.get()
            try:self._select_profile(name)
            except Exception as error:self.profile_events.append(dict(rejected=str(error),host_mono_ns=int(self.clock_ns())))
            self.profile_events=self.profile_events[-16:]
        self.snapshot.update(experiment_profile=self.profile,profile_generation=self.profile_generation,
            software_damping_gain=getattr(self.c.velocity_feedback,'gain',0.),
            planned_joint_order=[3 if self.profile.startswith('J3_') else 2],planned_legs=8,
            profile_events=list(self.profile_events))

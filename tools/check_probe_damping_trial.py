#!/usr/bin/env python3
"""Fit a conditional one-axis plant, then compare candidates on own feedback.

The five other axes are held in this mathematical fixture. Static/kinetic force
parameters are trained on the .02rad/s passes; .04rad/s passes are held out.
Neither this fixture nor an improved candidate proves physical acceptance.
"""
import argparse,csv,json,itertools,os,sys,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares

PACKAGE=Path(__file__).resolve().parents[1]/'xr_teleop/rebot_b601_teleop'
sys.path[:0]=[str(PACKAGE),str(PACKAGE/'scripts'),'/tmp/rebotarm_shaper_eval_deps']
from prepare_joint_identification import build_recorded_controller
from rebot_b601_teleop.continuous_load_support import GravityFrame
from rebot_b601_teleop.joint_controller import Command
from rebot_b601_teleop.low_speed_friction_candidate import LowSpeedFrictionCandidate,AdditionalJ3VelocityFeedback


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--capture',type=Path,required=True)
    ap.add_argument('--reuse-baseline',action='store_true')
    ap.add_argument('--resolved-support',action='store_true')
    ap.add_argument('--stress-resolved',action='store_true')
    args=ap.parse_args()
    out=args.capture/'diagnosis';observed=dict(np.load(out/'probe_arrays.npz'));audit=json.loads((out/'breakaway_analysis.json').read_text())
    manifest=json.loads((args.capture/'manifest.json').read_text());plan=json.loads(Path(manifest['source_plan']).read_text())
    rows=[]
    with (args.capture/'raw.csv').open() as stream:
        for row in csv.DictReader(stream):
            if row['phase']=='sampling':rows.append(row)
            elif rows:break
    def vector(r,name):return np.array([float(r[f'{name}{j}']) for j in range(1,7)])
    q0=observed['q'][0];targets=observed['target'];times=observed['t'];leg=observed['leg']
    controller_dt=np.array([float(r.get('probe_control_dt',r['control_dt'])) for r in rows])
    dt=np.r_[np.diff(times),np.median(np.diff(times))]
    training=leg<4;validation=leg>=4
    v=observed['v'][:,2];dynamic=observed['dynamic'][:,2]
    good=training&np.isfinite(dynamic)&(abs(dynamic)<.3)&(abs(v)>.015)
    design=np.c_[np.ones(sum(good)),np.sign(v[good])]
    response=observed['tau'][good,2]-observed['gravity'][good,2]-dynamic[good]
    if min(sum(v[good]>0),sum(v[good]<0))<6:raise ValueError('Insufficient independent slow-pass training samples')
    fit=least_squares(lambda p:design@p-response,[-.45,1.85],bounds=([-3.,0.],[3.,8.]),loss='soft_l1',f_scale=.15)
    offset,kinetic=map(float,fit.x)
    slow_events=[event for event in audit['breakaway_events'] if event['leg'] in (0,2)]
    first_positive=next(e for e in slow_events if e['direction']==1)
    first_negative=next(e for e in slow_events if e['direction']==-1)
    static=.5*(first_positive['pre_motion_torque_minus_nominal_gravity_nm']-first_negative['pre_motion_torque_minus_nominal_gravity_nm'])
    model=pin.buildModelFromUrdf(plan['urdf_path']);data=model.createData()
    inertia_nominal=float(pin.crba(model,data,np.r_[q0,0.,0.])[2,2])
    def gravity(position):return float(pin.computeGeneralizedGravity(model,data,np.r_[position,0.,0.])[2])
    gcos=gravity(q0);delta=.1;plus=q0.copy();minus=q0.copy();plus[2]+=delta;minus[2]-=delta
    gsin=(gravity(plus)-gravity(minus))/(2*np.sin(delta))
    for angle in np.linspace(-.11,.11,11):
        check=q0.copy();check[2]+=angle
        np.testing.assert_allclose(gravity(check),gcos*np.cos(angle)+gsin*np.sin(angle),atol=1e-10)
    def run(inertia_scale,static_force,delay,candidate=False,coverage=.85,damping=0.,velocity_width=.02,
            resolved_support=False,plant_load_offset_delta=0.,model_static_force=None,model_velocity_width=None):
        c=build_recorded_controller(plan['controller_live'],plan['controller_info'],plan['urdf_path'])
        local_correction=np.zeros(6)
        if candidate:
            c.motion_friction=LowSpeedFrictionCandidate(c.motion_friction,kinetic_j3=kinetic,
                static_j3=kinetic,
                coverage=coverage,velocity_width=velocity_width if model_velocity_width is None else model_velocity_width)
            c.velocity_feedback=AdditionalJ3VelocityFeedback(c.velocity_feedback,damping)
        if resolved_support:
            original=c.gravity_support.model;local_correction[2]=offset
            c.gravity_support.model=SimpleNamespace(model=original.model,
                torque=lambda q:original.torque(q)+local_correction)
        c.reset(q0);raw=c.gravity_support.validate_pose(q0)
        initial_bias=vector(rows[0],'hold_bias')-local_correction
        c.gravity_support.frame=GravityFrame(raw,raw,1.,np.zeros(6));c.seed_residual(q0,initial_bias)
        c.motion_friction.origin=vector(rows[0],'friction_carried');c.motion_friction.carried=c.motion_friction.origin.copy()
        if resolved_support:
            if abs(initial_bias[2])>coverage*kinetic:raise ValueError('Unexplained initial support exceeds local kinetic-friction bound')
            c.motion_friction.origin[2]=initial_bias[2];c.motion_friction.carried[2]=initial_bias[2]
        transfer_error=float(np.max(abs(raw+initial_bias-vector(rows[0],'gravity')-vector(rows[0],'hold_bias'))))
        c._last_command=Command(*[vector(rows[0],name) for name in ('reference','velocity_ff','kp','kd','torque_ff')]);c._holding=False
        position=q0.copy();velocity=np.zeros(6);past=[(position.copy(),velocity.copy())];positions=[];velocities=[];reference=[];forces=[];guards=0
        for i,target in enumerate(targets):
            positions.append(position[2]);velocities.append(velocity[2])
            measured,mv=past[max(0,len(past)-1-delay)]
            command=c.step(target,measured,float(controller_dt[i]),mv);guards+=int(c.limit_guard_emergency)
            if c.load_support_fault:raise RuntimeError(c.load_support_fault)
            reference.append(command.pos[2]);forces.append(command.tau[2]);kd=min(command.kd[2],5.)
            substeps=max(1,int(np.ceil(dt[i]/.002)));h=dt[i]/substeps;mass=inertia_nominal*inertia_scale
            for _ in range(substeps):
                angle=position[2]-q0[2];g=gcos*np.cos(angle)+gsin*np.sin(angle)+offset+plant_load_offset_delta
                drive=command.kp[2]*(command.pos[2]-position[2])+kd*command.vel[2]+command.tau[2]
                drive=np.clip(drive-kd*velocity[2],-c.command_tau_limit[2],c.command_tau_limit[2])+kd*velocity[2]
                rhs=mass*velocity[2]+h*(drive-g)
                # Velocity weakening also acts before the joint is completely
                # stopped; a static/constant-kinetic switch alone misses the
                # observed early resticking and overpredicts pulse travel.
                dry=static_force if abs(velocity[2])<.004 else kinetic+(static_force-kinetic)*np.exp(-(velocity[2]/velocity_width)**2)
                velocity[2]=np.sign(rhs)*max(abs(rhs)-h*dry,0.)/(mass+h*kd)
                position[2]+=h*velocity[2]
            past.append((position.copy(),velocity.copy()))
        positions=np.array(positions);velocities=np.array(velocities);reference=np.array(reference)
        error=np.degrees(positions-observed['q'][:,2]);tracking=np.degrees(reference-positions)
        result=dict(inertia_scale=inertia_scale,static_force_nm=static_force,feedback_delay_ticks=delay,
            candidate=candidate,coverage=coverage if candidate else None,additional_damping=damping,
            velocity_weakening_width_rad_s=velocity_width,
            resolved_local_support=resolved_support,plant_load_offset_delta_nm=plant_load_offset_delta,
            initial_same_pose_support_transfer_error_nm=transfer_error,
            slow_training_position_error_deg_p50_p95=np.percentile(abs(error[training]),[50,95]).tolist(),
            fast_heldout_position_error_deg_p50_p95=np.percentile(abs(error[validation]),[50,95]).tolist(),
            actual_peak_speed_rad_s=float(abs(velocities).max()),
            slow_peak_speed_rad_s=float(abs(velocities[training]).max()),
            fast_peak_speed_rad_s=float(abs(velocities[validation]).max()),
            maximum_reference_error_deg=float(abs(tracking).max()),guard_rows=guards,
            ranking_cost_slow_training=float(np.mean(error[training]**2)))
        return result,dict(q3=positions,v3=velocities,reference3=reference,ff3=np.array(forces))
    baseline=[];best_arrays=None;best=None
    if args.reuse_baseline:
        previous=json.loads((out/'local_plant_candidate_comparison.json').read_text());old=previous['selected_on_slow_training_only']
        for key,value in [('effective_local_load_offset_nm',offset),('kinetic_friction_nm',kinetic)]:
            np.testing.assert_allclose(previous[key],value,atol=1e-12,rtol=0)
        best,best_arrays=run(old['inertia_scale'],old['static_force_nm'],0,velocity_width=old['velocity_weakening_width_rad_s'])
        for key in ('ranking_cost_slow_training','maximum_reference_error_deg','actual_peak_speed_rad_s'):
            np.testing.assert_allclose(best[key],old[key],atol=1e-9,rtol=0)
        baseline=previous['baseline_grid'];print('reproduced_baseline',json.dumps(best),flush=True)
    else:
        for inertia_scale,static_delta,velocity_width in itertools.product((.5,1.,2.),(-.15,0.,.15),(.015,.03,.06)):
            result,arrays=run(inertia_scale,static+static_delta,0,velocity_width=velocity_width)
            baseline.append(result);print('baseline',json.dumps(result),flush=True)
            if best is None or result['ranking_cost_slow_training']<best['ranking_cost_slow_training']:best=result;best_arrays=arrays
    comparisons=[];candidate_arrays={}
    if args.stress_resolved:
        if not args.resolved_support:raise ValueError('Stress mode requires resolved support')
        cases=[(delay,.85,damping,1.,0.,0.,1.) for delay,damping in itertools.product((0,1),(2.,5.))]
        cases += [(delay,.85,damping,mi,ds,dg,.7) for delay,damping,mi,ds,dg in itertools.product((0,1),(2.,5.),(.7,1.3),(-.15,.15),(-.25,.25))]
    else:
        basic=itertools.product((0,1),(.85,1.),(0.,)) if args.resolved_support else itertools.product((0,1),(.6,.85,1.),(0.,5.,10.))
        cases=[(*item,1.,0.,0.,1.) for item in basic]
    for case_index,(delay,coverage,damping,mi,ds,dg,vw) in enumerate(cases):
        result,arrays=run(best['inertia_scale']*mi,best['static_force_nm']+ds,delay,True,coverage,damping,
            velocity_width=best['velocity_weakening_width_rad_s']*vw,resolved_support=args.resolved_support,
            plant_load_offset_delta=dg,model_static_force=best['static_force_nm'],model_velocity_width=best['velocity_weakening_width_rad_s'])
        comparisons.append(result);print('candidate',json.dumps(result),flush=True)
        candidate_arrays[f'case{case_index}_delay{delay}_coverage{coverage:g}_damping{damping:g}']=arrays
    validation_peak=float(abs(observed['v'][validation,2]).max())
    reproduction=(best['fast_heldout_position_error_deg_p50_p95'][1]<.75
        and abs(best['fast_peak_speed_rad_s']/validation_peak-1.)<.5
        and best['maximum_reference_error_deg']>3. and best['actual_peak_speed_rad_s']>.1)
    report=dict(hardware_commands_issued=False,simulation_assets_modified=False,observed_states_replaced=False,
        hardware_validated=False,candidate_promoted=False,baseline_reproduction_gate_passed=reproduction,
        resolved_local_support_trial=args.resolved_support,
        kinetic_only_candidate=True,
        damping_gain_trial=True,
        uncertainty_stress=args.stress_resolved,
        candidate_within_existing_probe_guards=all(r['actual_peak_speed_rad_s']<=.2 and r['maximum_reference_error_deg']<=6.5 and r['guard_rows']==0 for r in comparisons),
        maximum_initial_support_transfer_error_nm=max(r['initial_same_pose_support_transfer_error_nm'] for r in comparisons),
        source_sha256={str(Path(__file__).resolve()):hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            str(PACKAGE/'rebot_b601_teleop/low_speed_friction_candidate.py'):hashlib.sha256((PACKAGE/'rebot_b601_teleop/low_speed_friction_candidate.py').read_bytes()).hexdigest()},
        training_legs=[0,1,2,3],heldout_legs=[4,5,6],
        effective_local_load_offset_nm=offset,kinetic_friction_nm=kinetic,static_friction_from_slow_first_breakaways_nm=static,
        nominal_single_axis_inertia_kg_m2=inertia_nominal,slow_force_training_rows=int(sum(good)),
        baseline_grid=baseline,selected_on_slow_training_only=best,candidate_comparisons=comparisons,
        limitations=['Five other axes are mathematically locked; reflected drive inertia/compliance and torque-loop dynamics are not separately identified.',
            'The fitted local offset combines load-model error, torque bias and possible friction asymmetry; it is not certified gravity.',
            'Velocity weakening uses a previous-substep coefficient; this conditional discretization is not a unique friction-state identification.',
            'No measurement quantization, contact or temperature model is identified.',
            'Candidate changes force-slew friction semantics; J2 has no physical qualification.',
            'Even a passed local model-reproduction gate cannot certify real-arm performance or the full teleoperation goal.'])
    stem='resolved_support_candidate' if args.resolved_support else 'local_plant_candidate'
    if args.stress_resolved:stem='resolved_support_stress'
    stem=stem.replace('resolved_support','kinetic_support')
    if args.stress_resolved:stem='damping_support_stress'
    (out/(stem+'_comparison.json')).write_text(json.dumps(report,indent=2)+'\n')
    packed={'t':times,'observed_q3':observed['q'][:,2],'observed_v3':observed['v'][:,2]}
    packed.update({'baseline_'+key:value for key,value in best_arrays.items()})
    for case,arrays in candidate_arrays.items():packed.update({case+'_'+key:value for key,value in arrays.items()})
    np.savez_compressed(out/(stem+'_arrays.npz'),**packed)


if __name__=='__main__':main()

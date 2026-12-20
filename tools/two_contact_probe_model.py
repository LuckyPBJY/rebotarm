"""Recorded-input wrapper for an offline motor/load two-contact hypothesis."""
import csv
from pathlib import Path

import numpy as np
from two_contact_integration import integrate
from fit_timed_friction_model import POSITION_CODE,VELOCITY_CODE

PARAMETER_ORDER=['link_inertia_scale','effective_load_bias_nm','transmission_stiffness_nm_rad',
    'transmission_damping_nm_s_rad','motor_kinetic_nm','motor_static_excess_nm',
    'load_kinetic_nm','load_static_excess_nm','host_alignment_offset_s','initial_load_friction_share']


def decode(p):
    out=np.array(p,dtype=float).copy();out[2:4]=np.exp(out[2:4]);return out


class Prepared:
    def __init__(self,capture):
        self.capture=capture;self.registers={};origin=int(capture['ns'][0]);end=int(capture['ns'][-1])
        path=Path(capture['folder'])/'output_positions.csv'
        rows=[]
        if path.exists():
            with path.open() as f:
                for row in csv.DictReader(f):
                    if row['error']:continue
                    middle=(int(row['host_start_ns'])+int(row['host_end_ns']))//2
                    if origin<=middle<=end:rows.append((middle,row))
        for rid in (80,81):
            chosen=[(ns,r) for ns,r in rows if int(r['rid'])==rid]
            self.registers[rid]=dict(t=np.array([(ns-origin)*1e-9 for ns,r in chosen]),
                value=np.array([float(r['value']) for ns,r in chosen]),
                query_id=[int(r['query_id']) for ns,r in chosen])
        self.epochs=np.unique(np.r_[capture['t'],self.registers[80]['t'],self.registers[81]['t']])
        self.native_indices=np.searchsorted(self.epochs,capture['t'])
        for record in self.registers.values():record['indices']=np.searchsorted(self.epochs,record['t'])

    def evolve(self,lib,p,rotor,rotor_damping,step=.0003):
        c=self.capture;scale,bias,stiffness,damping,fm,em,fl,el,delay,share=decode(p)
        qm=float(c['q'][0,2]+POSITION_CODE/2);vm=float(c['v'][0,2]+VELOCITY_CODE/2)
        if abs(vm)<2e-6:vm=0.
        origin=float(c['q'][0,2]);gc,gs=c['gravity_coefficients'];tau0=float(c['tau'][0,2]+28/4095)
        ql=qm
        for _ in range(50):
            angle=ql-origin;g=gc*np.cos(angle)+gs*np.sin(angle)+bias
            dg=-gc*np.sin(angle)+gs*np.cos(angle)
            error=stiffness*(qm-ql)-(1-share)*g-share*tau0
            delta=np.clip(error/(stiffness+(1-share)*dg),-.1,.1);ql+=delta
            if abs(delta)<1e-12:break
        constants=[rotor,c['mass'][0,2,2]*scale,stiffness,damping,qm,vm,ql,vm,origin,gc,gs,bias,
            fm,fm+em,fl,fl+el,rotor_damping,0.]
        states=integrate(lib,self.epochs,c['command_t']+delay,c['command'],constants,step)
        return dict(native=states[self.native_indices],
            pm=states[self.registers[80]['indices'],0],
            xout=states[self.registers[81]['indices'],2],all_states=states,
            initial_motor_q=qm,initial_load_q=ql)


def fit_observation_operator(prepared,result):
    """Two nuisance sensor-map coefficients; never applied to saved states."""
    observed=prepared.registers[81]['value'];load=result['xout'];centre=float(prepared.capture['q'][0,2])
    if not len(observed):raise ValueError('Actual output-position replies required')
    x=np.c_[np.ones(len(load)),load-centre]
    coeff=np.linalg.lstsq(x,observed-load,rcond=None)[0]
    # This is a declared identification search bound, not encoder accuracy.
    coeff[1]=np.clip(coeff[1],-.2,.2)
    coeff[0]=float(np.mean(observed-load-coeff[1]*(load-centre)))
    return dict(offset_at_centre_rad=float(coeff[0]),gain_delta=float(coeff[1]),centre_rad=centre,
        independently_calibrated=False)


def observation_prediction(load,operator):
    return load+operator['offset_at_centre_rad']+operator['gain_delta']*(load-operator['centre_rad'])

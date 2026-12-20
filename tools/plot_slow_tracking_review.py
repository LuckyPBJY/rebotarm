#!/usr/bin/env python3
"""Plot untouched J2/J3 observations and model-dependent force diagnostics."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--analysis-dir',type=Path,required=True)
    ap.add_argument('--window',type=float,nargs=2,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();b=dict(np.load(a.analysis_dir/'analysis_arrays.npz'))
    tele=dict(np.load(a.analysis_dir/'telemetry_arrays.npz'));dyn=dict(np.load(a.analysis_dir/'derived_dynamics.npz'))
    t=b['t'];ids=np.flatnonzero((t>=a.window[0])&(t<=a.window[1]))
    G=dyn['G' if 'G' in dyn else 'gravity'];H=dyn['H' if 'H' in dyn else 'dynamic']
    fig,axes=plt.subplots(3,2,figsize=(13,9),sharex=True,layout='constrained')
    for column,j in enumerate((1,2)):
        x=t[ids];p=tele[f'reference_p_exact{j+1}'];v=tele[f'qvel{j+1}'];vr=tele[f'reference_v_exact{j+1}']
        ax=axes[0,column];ax.plot(x,np.degrees(b['q'][ids,j]),'.-',label='Raw encoder position',ms=4)
        ax.plot(x,np.degrees(p[ids]),'.-',label='Execution reference',ms=3);ax.set_ylabel('Joint angle (deg)');ax.set_title(f'J{j+1}')
        ax=axes[1,column];ax.plot(x,v[ids],'.-',label='Raw reported velocity',ms=4)
        ax.plot(x,vr[ids],'.-',label='Reference velocity',ms=3);ax.axhline(0,color='.7',lw=.8);ax.set_ylabel('Velocity (rad/s)')
        modal=tele[f'velocity_feedback_tau{j+1}'];motion=tele[f'identified_friction_dynamic{j+1}']
        applied=tele[f'gapplied{j+1}'];bias=b['bias'][:,j]
        static=b['ff'][:,j]-applied-bias-modal-motion
        residual=b['torque'][:,j]-G[:,j]-H[:,j]
        ax=axes[2,column];ax.plot(x,residual[ids],'.-',label='Reported torque - Gnom - H',ms=4)
        ax.plot(x,bias[ids],label='Transferred support bias')
        ax.plot(x,(static+motion)[ids],label='Static + motion assist')
        ax.plot(x,modal[ids],label='Modal velocity feedback')
        ax.axhline(0,color='.7',lw=.8);ax.set_ylabel('Torque diagnostic (Nm)');ax.set_xlabel('Episode host time (s)')
    for ax in axes.flat:ax.grid(alpha=.25);ax.legend(fontsize=8,loc='best')
    fig.suptitle('Slow execution-reference tracking: J3 remains near one encoder bin while J2 moves\n'
                 'Untouched host-cadence data; model torque residuals are conditional, per-motor sample time is unknown',fontsize=12)
    a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=150);plt.close(fig)
    print(a.output)


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Export raw-time micromotion review; no filtering or state interpolation."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--analysis-dir',type=Path,required=True)
    ap.add_argument('--start',type=float,default=155.018);ap.add_argument('--joint',type=int,default=3)
    a=ap.parse_args();b=dict(np.load(a.analysis_dir/'analysis_arrays.npz'))
    tele=dict(np.load(a.analysis_dir/'telemetry_arrays.npz'));t=b['t'];j=a.joint-1
    take=(t>=a.start-1)&(t<=a.start+2);u=t[take]
    q=b['q'][take,j];p=b['p'][take,j];v=tele[f'qvel{a.joint}'][take];vr=b['v'][take,j]
    fig,ax=plt.subplots(4,1,figsize=(12,10),sharex=True)
    ax[0].plot(u,np.degrees(q),'.-',label='observed joint angle',ms=3)
    ax[0].plot(u,np.degrees(p),label='commanded reference');ax[0].set_ylabel('deg')
    ax[1].plot(u,v,'.-',label='reported velocity',ms=3);ax[1].plot(u,vr,label='commanded velocity');ax[1].set_ylabel('rad/s')
    ax[2].plot(u,b['torque'][take,j],'.-',label='motor reported torque',ms=3)
    ax[2].plot(u,b['ff'][take,j],label='MIT feedforward');ax[2].set_ylabel('Nm')
    core=(u>=a.start)&(u<=a.start+1);center=u[core].mean();x=u[core]-center
    trend=np.c_[np.ones(len(x)),x,x*x,x*x*x]
    for y,label in ((q,'observed cubic residual'),(p,'reference cubic residual'),(q-p,'tracking-error cubic residual')):
        values=y[core];residual=values-trend@np.linalg.lstsq(trend,values,rcond=None)[0]
        ax[3].plot(u[core],np.degrees(residual),'.-',label=label,ms=3)
    ax[3].set_ylabel('deg');ax[3].set_xlabel('recorded time / s')
    for axis in ax:
        axis.axvspan(a.start,a.start+1,alpha=.10,color='orange');axis.grid(alpha=.25);axis.legend(loc='best')
    fig.suptitle(f'J{a.joint} raw observations and commands; short-window spectral candidate is not proof of oscillation')
    fig.tight_layout();out=a.analysis_dir/f'J{a.joint}_microvibration_raw_review'
    fig.savefig(out.with_suffix('.png'),dpi=150);fig.savefig(out.with_suffix('.svg'));plt.close(fig)
    report=dict(hardware_actions=False,observations_interpolated=False,start_s=a.start,joint=a.joint,
        raw_window_s=[float(u[0]),float(u[-1])],candidate_window_s=[float(u[core][0]),float(u[core][-1])],
        observed_velocity_sign_changes=int(sum(np.diff(np.sign(v[core]))!=0)),
        reference_velocity_sign_changes=int(sum(np.diff(np.sign(vr[core]))!=0)),
        following_constant=bool(np.all(b['following'][take]==b['following'][take][0])),
        limitation='A short cubic residual can contain commanded trajectory curvature; inspect raw traces before identifying sustained motor oscillation.')
    out.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()

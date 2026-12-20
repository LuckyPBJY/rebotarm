#!/usr/bin/env python3
"""Plot immutable measured tracking and effective load-friction diagnostics."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_reference_geometry(p):
    path=p/'reference_geometry_diagnosis/reference_geometry.npz'
    if not path.exists():return
    g=np.load(path);r=np.load(path.with_name('replay_arrays.npz'));t=g['t']
    mask=(t>54.1)&(t<55.05);i=int(np.argmin(abs(t-54.6177)));j=int(np.argmin(abs(t-54.8377)))
    fig,ax=plt.subplots(3,1,figsize=(12,9),sharex=True,layout='constrained')
    for name,label in [('requested','Pico Cartesian goal'),('raw_ik','Raw IK endpoint'),
                       ('filtered_ik','Filtered IK endpoint'),('reference','Recorded/exactly replayed reference')]:
        ax[0].plot(t[mask],g[name][mask,2]*1000,label=label)
    ax[0].set_ylabel('Reference geometry Z (mm)');ax[0].legend(ncol=2)
    ax[1].plot(t[mask],g['actual'][mask,2]*1000,label='Original measured joints FK',color='black')
    ax[1].plot(t[mask],g['reference'][mask,2]*1000,label='Original reference',color='#b76930')
    ax[1].set_ylabel('Original motion Z (mm)');ax[1].legend()
    ax[2].plot(t[mask],g['reference'][mask,2]*1000,label='Original reference',color='#b76930')
    candidate=p/'task_detour_fixed_feedback/reference_geometry.npz'
    if candidate.exists():
        trial=np.load(candidate);ax[2].plot(t[mask],trial['reference'][mask,2]*1000,label='Detour trial reference, SAME old feedback',color='#267aa5')
    blocked=r['task_decision']=='joint_distance_increased'
    ax[2].scatter(t[mask&blocked],g['reference'][mask&blocked,2]*1000,marker='x',s=14,color='red',label='Task proposal blocked by joint-distance condition')
    ax[2].set_ylabel('Reference-only experiment Z (mm)');ax[2].legend(ncol=2);ax[2].set_xlabel('Episode time (s)')
    for row in ax:
        row.axvspan(t[i],t[j],color='#f5c882',alpha=.2);row.grid(alpha=.2)
    fig.suptitle('Reference-path diagnosis; bottom panel is NOT a new physical-motion prediction')
    fig.savefig(p/'reference_geometry_diagnosis.png',dpi=150);fig.savefig(p/'reference_geometry_diagnosis.svg');plt.close(fig)
    summary=dict(window_s=[float(t[i]),float(t[j])],
        delta_z_mm={name:float((g[name][j,2]-g[name][i,2])*1000) for name in
                    ('requested','raw_ik','filtered_ik','native_reference','reference','actual')},
        joint_distance_rejections_54p4_to55p0=int(np.sum(blocked&(t>54.4)&(t<55.))),
        joint_distance_rejections_all=int(np.sum(blocked)),
        limitation='Counterfactual references use immutable original measured feedback; actual robot motion is not predicted.')
    if candidate.exists():summary['trial_reference_delta_z_mm']=float((trial['reference'][j,2]-trial['reference'][i,2])*1000)
    (p/'reference_geometry_summary.json').write_text(json.dumps(summary,indent=2)+'\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--analysis-dir',type=Path,required=True);a=ap.parse_args();p=a.analysis_dir
    b=np.load(p/'analysis_arrays.npz');d=np.load(p/'telemetry_arrays.npz');t=b['t'];f=b['following']
    plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.2})
    for lo,hi,name in [(53.6,55.7,'j2_high_load_lag'),(80.4,81.5,'release_braking'),(18.6,19.8,'small_input_engagement')]:
        m=(t>=lo)&(t<=hi);start=np.flatnonzero(m)[0];fig,ax=plt.subplots(4,1,figsize=(12,10),sharex=True,layout='constrained')
        for key,label in [('goal','Recorded Cartesian target'),('reference','Generated reference'),('actual','Measured joints FK')]:
            ax[0].plot(t[m],1000*(b[key][m,2]-b['actual'][start,2]),label=label)
        ax[0].set_ylabel('TCP height delta (mm)');ax[0].legend(ncol=3)
        for j,color in [(1,'#1a65a8'),(2,'#bd693b')]:
            ax[1].plot(t[m],np.degrees(b['q'][m,j]-b['q'][start,j]),color=color,label=f'J{j+1} measured')
            ax[1].plot(t[m],np.degrees(b['p'][m,j]-b['q'][start,j]),color=color,ls='--',label=f'J{j+1} reference')
        ax[1].set_ylabel('Joint displacement (deg)');ax[1].legend(ncol=4)
        ax[2].plot(t[m],b['torque'][m,1],label='J2 reported torque');ax[2].plot(t[m],b['gravity'][m,1],label='J2 nominal gravity')
        ax[2].plot(t[m],b['bias'][m,1],label='J2 transferred bias');ax[2].plot(t[m],d['identified_friction_dynamic2'][m],label='J2 dynamic assist')
        ax[2].set_ylabel('Torque (N m)');ax[2].legend(ncol=2)
        for j in (2,3):ax[3].plot(t[m],d[f'qvel{j}'][m],label=f'J{j} measured velocity')
        ax[3].plot(t[m],b['v'][m,1],ls='--',label='J2 desired velocity');ax[3].set_ylabel('Velocity (rad/s)');ax[3].legend(ncol=3);ax[3].set_xlabel('Episode time (s)')
        for index in np.flatnonzero(f[1:]!=f[:-1])+1:
            if lo<t[index]<hi:
                for row in ax:row.axvline(t[index],color='#158a65' if f[index] else '#bc5249',ls=':',alpha=.6)
        fig.suptitle('Recorded V4 real data; green=engage, red=release; position from joint FK')
        fig.savefig(p/f'{name}.png',dpi=140);fig.savefig(p/f'{name}.svg');plt.close(fig)
    if (p/'load_dependent_fit/support_fit_report.json').exists():
        fit=json.loads((p/'load_dependent_fit/support_fit_report.json').read_text())['joint2_effective_load_fit'];w=np.array(fit['parameters'])
        h=np.load(p/'derived_dynamics.npz');v=d['qvel2'];mask=f&(abs(v)>.05)&(abs(v)<.7)&(abs(h['H'][:,1])<.3)&(np.max(abs(h['acc']),axis=1)<3.)
        for i in np.flatnonzero(f[1:]!=f[:-1])+1:mask[abs(t-t[i])<.15]=False
        G=h['G'][:,1];y=b['torque'][:,1]-h['H'][:,1]-w[0]*G-w[1]
        fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
        for direction,color in [(1,'#2266a9'),(-1,'#ba6535')]:
            m=mask&(np.sign(v)==direction);ax.scatter(abs(G[m]),y[m],s=8,alpha=.25,color=color,label=f'Measured direction {direction:+d}')
            x=np.linspace(0,max(abs(G[mask])),100);ax.plot(x,direction*(w[2]+w[3]*x),color=color,linewidth=2)
        ax.set_xlabel('Absolute nominal J2 gravity torque (N m)');ax.set_ylabel('Effective odd resistance after nuisance gravity fit (N m)')
        ax.set_title('J2 load-dependent friction; motor torque units, low-dynamic samples only');ax.legend()
        fig.savefig(p/'j2_load_dependent_friction.png',dpi=140);fig.savefig(p/'j2_load_dependent_friction.svg');plt.close(fig)
    plot_reference_geometry(p)
    print('diagnostic figures written',p)


if __name__=='__main__':main()

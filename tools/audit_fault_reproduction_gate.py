#!/usr/bin/env python3
"""Audit actual fault timing/direction, not merely similar simulated motion."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def event(t, v):
    ids = np.flatnonzero(abs(v) > .2)
    if not len(ids): return None
    i = int(ids[0])
    return dict(time_s=float(t[i]), direction=int(np.sign(v[i])), speed_rad_s=float(v[i]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnosis', type=Path, required=True)
    args = parser.parse_args(); results = []; evidence = {}
    model_names = ('timed_friction_model', 'timed_asymmetric_friction_model', 'bristle_friction_model',
        'forward_bristle_fit', 'forward_bristle_fault_window', 'forward_elastic_fault_window',
        'adaptive_forward_bristle_post_stop', 'adaptive_forward_elastic_post_stop',
        'hybrid_stiction_post_stop', 'drive_constrained_elastic_post_stop')
    for name in model_names:
        folder = args.diagnosis / name
        report = json.loads((folder / 'review.json').read_text())
        arrays = dict(np.load(folder / 'rollout_arrays.npz'))
        cases = []
        for index, case in enumerate(report['cases']):
            t = arrays[f'case{index}_t']; q = arrays[f'case{index}_original_q3']; v = arrays[f'case{index}_original_v3']
            pq, pv = arrays[f'case{index}_predicted_q3'], arrays[f'case{index}_predicted_v3']
            actual, predicted = event(t, v), event(t, pv)
            matched = bool(actual and predicted and actual['direction'] == predicted['direction']
                           and abs(actual['time_s'] - predicted['time_s']) <= .1)
            moving = (abs(v) > .015) | (abs(pv) > .015)
            q95 = float(np.percentile(abs(np.degrees(pq - q)), 95))
            vrms = float(np.sqrt(np.mean((pv[moving] - v[moving]) ** 2)))
            peak_error = abs(float(max(abs(pv))) / float(max(abs(v))) - 1.)
            accepted = q95 <= .75 and vrms <= .03 and abs(peak_error) <= .2 and matched
            cases.append(dict(capture=case['capture'], held_out=case['held_out'],
                actual_first_speed_event=actual, predicted_first_speed_event=predicted,
                position_error_deg_p95=q95, moving_velocity_rms_rad_s=vrms,
                fault_direction_and_time_matched=matched, accurate_reproduction_passed=accepted))
        results.append(dict(model=name, cases=cases, accepted_cases=sum(c['accurate_reproduction_passed'] for c in cases),
                            total_cases=len(cases), all_accepted=all(c['accurate_reproduction_passed'] for c in cases),
                            assessment_scope='Trajectory/event reproduction only; numerical and causal qualification are separate.'))
        evidence[str(folder / 'review.json')] = hashlib.sha256((folder / 'review.json').read_bytes()).hexdigest()
        evidence[str(folder / 'rollout_arrays.npz')] = hashlib.sha256((folder / 'rollout_arrays.npz').read_bytes()).hexdigest()
    for name in ('breakaway_causal_evidence.json', 'adaptive_solver_qualification_precision_1e10/review.json',
                 'post_stop_frozen_validation/review.json', 'gripper_material_inventory.json',
                 'angle_dependent_force_screen.json', 'bristle_rate_force_screen.json',
                 'recorded_driver_health.json'):
        path = args.diagnosis / name
        if path.exists():
            evidence[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(hardware_commands_issued=False, observations_modified=False,
        fault_speed_threshold_rad_s=.2, direction_must_match=True, first_fault_time_tolerance_s=.1,
        models=results, accurate_existing_fault_reproduction_complete=any(r['all_accepted'] for r in results),
        cause_identified=False, repair_validated=False, hardware_trial_allowed=False,
        required_next_stages=['Qualified physical plant driven by actual SDK history on every validation capture.',
            'Independent closed-loop controller replay using the model own feedback.',
            'Mechanism ablation and targeted repair reproduce/remove the actual failure without compromising normal tracking or hold/resume.',
            'Only after these pass may a separately authorized physical validation be prepared.'],
        limitations=['Failed fits reject these fitted parameter sets; they do not prove an entire model family impossible.',
            'Validation captures were not used for parameter fitting; model-development reuse is not statistically fresh validation.',
            'Analytic numerical tests validate arithmetic, not the physical cause.',
            'URDF assembly mass/material and hidden friction/drive states remain incompletely qualified.'],
        evidence_sha256=evidence, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.diagnosis / 'fault_reproduction_gate.json').write_text(json.dumps(report, indent=2) + '\n')
    # Scientific comparison artifact. Original observations are scatter points;
    # the model trace is independently evolved, never a rewritten observation.
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/rebotarm-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selected_folder = args.diagnosis / 'hybrid_stiction_post_stop'
    data = dict(np.load(selected_folder / 'rollout_arrays.npz'))
    selected_report = json.loads((selected_folder / 'review.json').read_text())
    i = 3; t = data[f'case{i}_t']
    stop = selected_report['cases'][i]['actual_first_speed_event']['time_s']
    keep = (t >= stop - 2.) & (t <= stop + .5)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, constrained_layout=True)
    axes[0].scatter(t[keep], np.degrees(data[f'case{i}_original_q3'][keep]), s=10, label='Original native observations')
    axes[0].plot(t[keep], np.degrees(data[f'case{i}_predicted_q3'][keep]), color='tab:orange', label='Own-state static/kinetic hypothesis')
    axes[0].set_ylabel('J3 position (deg)')
    axes[1].scatter(t[keep], data[f'case{i}_original_v3'][keep], s=10, label='Original native observations')
    axes[1].plot(t[keep], data[f'case{i}_predicted_v3'][keep], color='tab:orange', label='Own-state model prediction')
    axes[1].axhline(-.2, color='tab:red', linestyle='--', label='Native speed guard')
    axes[1].set_ylabel('J3 velocity (rad/s)'); axes[1].set_xlabel('Time since native capture start (s)')
    for axis in axes:
        axis.axvline(stop, color='tab:red', alpha=.4); axis.grid(alpha=.25); axis.legend(fontsize=8)
    fig.suptitle('Dense capture: fitted static/kinetic model still fails the actual fault gate')
    fig.savefig(args.diagnosis / 'fault_reproduction_comparison.png', dpi=150); plt.close(fig)
    print(json.dumps(dict(models=[dict(model=r['model'], accepted_cases=r['accepted_cases'], total_cases=r['total_cases']) for r in results],
                         cause_identified=False, repair_validated=False, hardware_trial_allowed=False), indent=2))


if __name__ == '__main__':
    main()

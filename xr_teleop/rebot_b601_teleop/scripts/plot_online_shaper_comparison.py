#!/usr/bin/env python3
"""Plot already-computed offline results without loading any robot interfaces."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', type=Path, required=True)
    args = ap.parse_args()
    root = args.results
    main_report = json.loads((root/'comparison.json').read_text())
    reports = [main_report] + [json.loads((root/n/'comparison.json').read_text())
                               for n in ('held_out_ep0003', 'held_out_ep0001')]
    candidate = 'sync_time_adaptive'
    names, colors = ['baseline', candidate], ['tab:blue', 'tab:orange']
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for i, name in enumerate(names):
        s = main_report['synthetic'][name]
        axes[0, 0].bar(i, s['ramp_lag_s']['0.1']*1000, color=colors[i])
        axes[0, 1].bar(i, max(s['fixed_target_with_0p001rad_noise_output_std_deg']), color=colors[i])
    for ax in axes[0]:
        ax.set_xticks([0, 1], ['Current shaper', 'Adaptive synchronized'])
    axes[0, 0].set_title('Synthetic 0.1 rad/s ramp')
    axes[0, 0].set_ylabel('Equivalent steady position lag (ms)')
    axes[0, 1].set_title('Synthetic stationary noisy target')
    axes[0, 1].set_ylabel('Largest reference position std (deg)')
    x = np.arange(3)
    labels = ['Nov07 ep0', 'Nov06 ep3', 'Nov06 ep1']
    for i, name in enumerate(names):
        values = [r['recorded']['recorded_ik'][name]['reference_position_error_mm_p50_p95_max'][1]
                  for r in reports]
        axes[1, 0].bar(x+(i-.5)*.35, values, .35, color=colors[i], label=name)
        values = [r['recorded']['recorded_ik'][candidate]['paired_direction_windows'][
            'baseline' if name == 'baseline' else 'candidate'] for r in reports]
        axes[1, 1].bar(x+(i-.5)*.35, values, .35, color=colors[i], label=name)
    for ax in axes[1]:
        ax.set_xticks(x, labels)
    axes[1, 0].set_ylabel('TCP reference vs goal error P95 (mm)')
    axes[1, 0].set_title('Recorded goals; physical feedback held fixed')
    common = [r['recorded']['recorded_ik'][candidate]['paired_direction_windows']['common'] for r in reports]
    axes[1, 1].set_title(f'Opposite reference windows; common sets {common}')
    axes[1, 1].set_ylabel('Overlapping 0.24s windows (not independent events)')
    axes[1, 1].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Offline reference-generation candidate; unchanged v/a/j limits')
    fig.text(.5, .012, 'Not physical-motion validation. Noise and static-support handoff limits remain unresolved.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .035, 1, .96])
    fig.savefig(root/'comparison.png', dpi=160)


if __name__ == '__main__':
    main()

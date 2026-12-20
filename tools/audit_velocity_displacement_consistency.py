#!/usr/bin/env python3
"""Offline displacement checks at original, separately timed register replies.

No robot imports or operations. Register values are never interpolated. A
declared zero-order hold of native velocity is integrated only as a diagnostic
feature. Host-time shifts and velocity gain/bias are fitted on legs1-4 only.
They are not firmware identification or corrections to saved/control states.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

VELOCITY_CODE = 20 / 4095


def held_integral(t, v, points):
    t, v, points = map(lambda a: np.asarray(a, dtype=float), (t, v, points))
    if t.ndim != 1 or len(t) < 2 or v.shape != t.shape or np.any(np.diff(t) <= 0):
        raise ValueError('Strictly advancing original native epochs required')
    if not all(np.all(np.isfinite(x)) for x in (t, v, points)):
        raise ValueError('Finite original observations required')
    if np.any(points < t[0]) or np.any(points > t[-1]):
        raise ValueError('Cannot extrapolate outside native observations')
    cumulative = np.r_[0., np.cumsum(v[:-1] * np.diff(t))]
    index = np.minimum(np.searchsorted(t, points, side='right') - 1, len(t) - 1)
    return cumulative[index] + v[index] * (points - t[index])


def interval_speed_lower_bound(displacement, first_start, second_end,
                               per_read_position_error=0., extra_time_error=0.):
    """Conditional bound; each true epoch may differ by extra_time_error.

    Error budgets are supplied assumptions, NOT calibrated sensor accuracy or
    proven physical sample timestamps. No between-sample motion shape assumed.
    """
    duration = second_end - first_start + 2 * extra_time_error
    if duration <= 0 or per_read_position_error < 0 or extra_time_error < 0:
        raise ValueError('Positive time interval and nonnegative budgets required')
    return max(0., abs(displacement) - 2 * per_read_position_error) / duration


def fit_gain_and_host_shift(t, v, begin, end, displacement, training, moving):
    """Choose timing/gain only from declared training rows; freeze for test."""
    duration = end - begin
    training = np.asarray(training, bool); moving = np.asarray(moving, bool)
    selected_rows = training & moving
    if np.sum(selected_rows) < 5 or np.sum(~training & moving) < 5:
        raise ValueError('Training and held-out moving intervals required')
    candidates = []
    for shift in np.linspace(-.02, .02, 81):
        integral = held_integral(t, v, end + shift) - held_integral(t, v, begin + shift)
        design = np.c_[integral, duration]
        fit = lsq_linear(design[selected_rows], displacement[selected_rows],
                         bounds=([.5, 0.], [1.5, VELOCITY_CODE]), tol=1e-13)
        error = displacement - design @ fit.x
        loss = float(np.mean(error[selected_rows] ** 2))
        candidates.append((loss, float(shift), fit.x.copy(), error))
    loss, shift, coefficients, error = min(candidates, key=lambda row: row[0])
    baseline_integral = held_integral(t, v, end) - held_integral(t, v, begin)
    baseline_error = displacement - baseline_integral - .5 * VELOCITY_CODE * duration

    def metrics(residual, mask):
        signal_rms = float(np.sqrt(np.mean(displacement[mask] ** 2)))
        rms = float(np.sqrt(np.mean(residual[mask] ** 2)))
        return dict(intervals=int(sum(mask)), displacement_residual_rms_deg=float(np.degrees(rms)),
                    residual_rms_over_displacement_rms=rms / signal_rms,
                    displacement_residual_abs_p95_deg=float(np.degrees(np.percentile(abs(residual[mask]), 95))))

    return dict(selected_host_shift_s=shift, selected_velocity_gain=float(coefficients[0]),
                selected_velocity_bin_bias_rad_s=float(coefficients[1]),
                first_four_training=metrics(error, training & moving),
                last_four_held_out=metrics(error, ~training & moving),
                baseline_gain_one_zero_host_shift_training=metrics(baseline_error, training & moving),
                baseline_gain_one_zero_host_shift_held_out=metrics(baseline_error, ~training & moving),
                training_selected_parameters_only=True, physical_velocity_calibration_established=False)


def read(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if any(None in row or None in row.values() for row in rows):
        raise ValueError('Complete original CSV required: ' + str(path))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args(); folder = args.capture.resolve()
    if args.output.exists():
        raise ValueError('Use a new review output directory')
    native = [r for r in read(folder / 'native_observations.csv') if r['phase'] == 'sampling']
    controls = [r for r in read(folder / 'raw.csv') if r['phase'] == 'sampling']
    registers = [r for r in read(folder / 'output_positions.csv') if r['phase'] == 'sampling' and not r['error']]
    ns = np.array([int(r['feedback_decoded_time_lower_ns3']) for r in native], np.int64)
    origin = int(ns[0]); t = (ns - origin) * 1e-9
    q = np.array([float(r['feedback_raw_position3']) for r in native])
    v = np.array([float(r['feedback_raw_velocity3']) for r in native])
    split_ns = next(int(r['feedback_decoded_time_lower_ns3']) for r in controls if r['leg'] == '4')
    split = (split_ns - origin) * 1e-9
    if np.any(np.diff(t) <= 0):
        raise ValueError('Original native decoder epochs must advance')
    channels = {}; fits = []; intervals = []
    for rid in (80, 81):
        rows = [r for r in registers if int(r['rid']) == rid]
        start = (np.array([int(r['host_start_ns']) for r in rows], np.int64) - origin) * 1e-9
        end = (np.array([int(r['host_end_ns']) for r in rows], np.int64) - origin) * 1e-9
        middle = (start + end) / 2
        value = np.array([float(r['value']) for r in rows])
        if np.any(end < start) or np.any(np.diff(start) <= 0):
            raise ValueError('Ordered original request intervals required')
        channels[rid] = dict(rows=rows, start=start, end=end, t=middle, q=value)
        for stride in (1, 2, 4):
            # Nonoverlapping same-channel original endpoints; no synthesized q.
            begin_index = np.arange(0, len(rows) - stride, stride)
            end_index = begin_index + stride
            a, b = middle[begin_index], middle[end_index]
            valid = (a >= .021) & (b <= t[-1] - .021) & ~((a < split) & (b >= split))
            valid &= (b - a < .06 * stride)
            begin_index, end_index = begin_index[valid], end_index[valid]
            a, b = middle[begin_index], middle[end_index]
            delta = value[end_index] - value[begin_index]
            # Activity is selected from native velocity, independently of the
            # register noise being assessed. Absolute-integral threshold fixed.
            activity = held_integral(t, abs(v), b) - held_integral(t, abs(v), a)
            moving = activity > .0015
            fit = fit_gain_and_host_shift(t, v, a, b, delta, b < split, moving)
            fits.append(dict(rid=rid, same_channel_stride=stride, approximate_width_s=.04 * stride,
                             original_endpoint_query_ids=[[int(rows[i]['query_id']), int(rows[j]['query_id'])]
                                                          for i, j in zip(begin_index, end_index)], **fit))
    severe_groups = []
    for i in np.flatnonzero(abs(v) > .2):
        if not severe_groups or t[i] - t[severe_groups[-1][-1]] > .15:
            severe_groups.append([])
        severe_groups[-1].append(int(i))
    events = []
    for group in severe_groups:
        peak = max(group, key=lambda i: abs(v[i])); at = float(t[peak])
        leg = int(max((r for r in controls if int(r['feedback_decoded_time_lower_ns3']) <= ns[peak]),
                      key=lambda r: int(r['feedback_decoded_time_lower_ns3']))['leg'])
        nominal = .02 if leg < 4 else .04
        event = dict(native_peak_s=at, native_peak_velocity_rad_s=float(v[peak]),
                     reference_leg=leg + 1, nominal_target_speed_rad_s=nominal, channels=[])
        for rid, data in channels.items():
            rt = data['t']; delta = np.diff(data['q']); duration = np.diff(rt)
            candidates = np.flatnonzero((rt[:-1] >= at - .3) & (rt[1:] <= at + .3))
            j = max(candidates, key=lambda k: abs(delta[k] / duration[k]))
            sensitivity = []
            for error_deg in (0., .01, .025, .05):
                for extra in (0., .005, .01, .02):
                    lower = interval_speed_lower_bound(delta[j], data['start'][j], data['end'][j + 1],
                                                        np.radians(error_deg), extra)
                    sensitivity.append(dict(assumed_position_error_each_read_deg=error_deg,
                                            assumed_extra_acquisition_time_error_each_read_s=extra,
                                            conditional_peak_speed_lower_bound_rad_s=float(lower),
                                            lower_bound_over_target=float(lower / nominal)))
            evidence = dict(rid=rid, original_query_ids=[int(data['rows'][k]['query_id']) for k in (j, j + 1)],
                            original_begin_request_s=[float(data['start'][j]), float(data['end'][j])],
                            original_end_request_s=[float(data['start'][j + 1]), float(data['end'][j + 1])],
                            midpoint_span_s=float(duration[j]), original_displacement_deg=float(np.degrees(delta[j])),
                            midpoint_interval_average_velocity_rad_s=float(delta[j] / duration[j]),
                            time_and_position_error_sensitivity=sensitivity)
            event['channels'].append(evidence)
        events.append(event)
    inputs = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
              for name in ('native_observations.csv', 'raw.csv', 'output_positions.csv')}
    report = dict(schema='original_register_velocity_displacement_consistency_v1', capture=str(folder),
                  hardware_commands_issued=False, original_states_modified=False, states_interpolated=False,
                  native_velocity_integration_rule='Zero-order hold on original decoder epochs; diagnostic feature only.',
                  training_split_decoder_epoch_ns=int(split_ns), severe_events=events,
                  velocity_gain_and_host_shift_screens=fits, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  input_sha256=inputs, physical_velocity_estimator_identified=False, cause_identified=False,
                  accurate_fault_reproduction_complete=False, repair_validated=False,
                  limitations=['Host request intervals do not certify motor physical acquisition timestamps; sensitivity budgets are assumptions.',
                               'Position resolution and user-selected error budgets are not independently calibrated accuracy.',
                               'An interval average establishes neither an exact instantaneous peak nor a unique cause.',
                               'Native-velocity integration includes sampling/hold error and unknown drive filtering.',
                               'A fitted scale/timing term can absorb sensor calibration, transmission motion and timing effects.',
                               'These are observation diagnostics, not independent plant rollouts or a validated controller repair.'])
    args.output.mkdir(parents=True)
    (args.output / 'review.json').write_text(json.dumps(report, indent=2) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(events), figsize=(15, 7), layout='constrained')
    for column, event in enumerate(events):
        at = event['native_peak_s']; mask = (t >= at - .35) & (t <= at + .35)
        zero = q[np.flatnonzero(mask)[0]]
        axes[0, column].plot(t[mask] - at, np.degrees(q[mask] - zero), '.-', label='Native motor q', lw=.7, ms=3)
        axes[1, column].plot(t[mask] - at, v[mask], '.-', label='Native velocity', lw=.7, ms=3)
        for rid, data in channels.items():
            mask_r = (data['t'] >= at - .35) & (data['t'] <= at + .35)
            name = 'p_m' if rid == 80 else 'xout'; colour = 'tab:orange' if rid == 80 else 'tab:green'
            axes[0, column].errorbar(data['t'][mask_r] - at, np.degrees(data['q'][mask_r] - zero),
                                   xerr=(data['end'][mask_r] - data['start'][mask_r]) / 2,
                                   fmt='o', ms=3, color=colour, label=name + ' original replies')
            ii = np.flatnonzero(mask_r[:-1] & mask_r[1:])
            velocity = np.diff(data['q']) / np.diff(data['t'])
            axes[1, column].hlines(velocity[ii], data['t'][ii] - at, data['t'][ii + 1] - at,
                                   color=colour, label=name + ' interval average')
        for ax in axes[:, column]:
            ax.axvline(0, color='red', alpha=.3); ax.grid(alpha=.2)
        axes[0, column].set_title('Leg%d: peak at %.3fs' % (event['reference_leg'], at))
        axes[1, column].axhline(event['nominal_target_speed_rad_s'], color='black', linestyle=':', alpha=.5)
        axes[1, column].axhline(-event['nominal_target_speed_rad_s'], color='black', linestyle=':', alpha=.5)
        axes[1, column].set_xlabel('Time from native peak (s)')
    axes[0, 0].set_ylabel('Original angle minus common local origin (deg)')
    axes[1, 0].set_ylabel('Velocity / interval average (rad/s)')
    axes[0, 0].legend(fontsize=8); axes[1, 0].legend(fontsize=8)
    fig.suptitle('Separate original position replies confirm fast motion; exact instantaneous peaks remain unresolved')
    fig.savefig(args.output / 'original_intervals.png', dpi=150); plt.close(fig)
    print(json.dumps(dict(severe_events=[{k: v for k, v in e.items() if k != 'channels'} for e in events],
                          fits=[{k: v for k, v in f.items() if k != 'original_endpoint_query_ids'} for f in fits]), indent=2))


if __name__ == '__main__':
    main()

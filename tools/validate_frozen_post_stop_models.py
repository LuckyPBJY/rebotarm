#!/usr/bin/env python3
"""Evaluate frozen model parameters on the previously unused stop response.

No refitting and no measurement resets. All extra observations and MIT calls
come from the original capture; missing states are never manufactured.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fit_timed_friction_model import load
from fit_bristle_friction_model import solver
from forward_fit_bristle_model import trajectory, first_speed_event
from audit_native_actuator_response import wire_value


def encode_parameters(values):
    values = np.array(values)
    result = np.r_[np.log(values[0]), values[1], np.log(values[2:6]), values[6:8]]
    return np.r_[result, values[8], np.log(values[9:11])] if len(values) == 11 else result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--captures', type=Path, nargs='+', required=True)
    ap.add_argument('--model-reviews', type=Path, nargs='+', required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    captures = [load(path, post_stop_s=2.) for path in args.captures]
    results, frozen = [], {}
    for path in args.model_reviews:
        source = json.loads(path.read_text()); parameters = encode_parameters(source['parameters'])
        elastic = bool(source.get('elastic_mode', False))
        lib, cpp_sha = solver(args.output / 'solver', elastic=elastic)
        cases = []
        for index, capture in enumerate(captures):
            states = trajectory(lib, capture, parameters, include_load=elastic)
            pq = wire_value(states[0], -12.5, 12.5, 16); pv = wire_value(states[1], -10., 10., 12)
            q, v, t = capture['q'][:, 2], capture['v'][:, 2], capture['t']
            stop = capture['original_first_stop_s']; after = t >= stop
            moving = (abs(v) > .015) | (abs(pv) > .015)
            stop_index = int(np.searchsorted(t, stop)); actual_event = first_speed_event(t, v); model_event = first_speed_event(t, pv)
            def metrics(mask):
                return dict(rows=int(sum(mask)), position_error_deg_p95=float(np.percentile(abs(np.degrees(pq[mask] - q[mask])), 95)),
                    moving_velocity_rms_rad_s=float(np.sqrt(np.mean((pv[mask & moving] - v[mask & moving]) ** 2)))
                        if np.any(mask & moving) else 0.)
            fine_q, fine_v = trajectory(lib, capture, parameters, step=.00025)
            fine_q, fine_v = wire_value(fine_q, -12.5, 12.5, 16), wire_value(fine_v, -10., 10., 12)
            case = dict(capture=capture['folder'], first_recorded_stop_s=stop,
                original_post_stop_J3_displacement_deg=float(np.degrees(q[-1] - q[stop_index])),
                original_post_stop_peak_speed_rad_s=float(max(abs(v[after]))),
                model_post_stop_displacement_deg=float(np.degrees(pq[-1] - pq[stop_index])),
                model_post_stop_peak_speed_rad_s=float(max(abs(pv[after]))),
                before_stop=metrics(~after), after_stop=metrics(after),
                actual_first_speed_event=actual_event, model_first_speed_event=model_event,
                step_refinement_max_position_difference_deg=float(max(abs(np.degrees(fine_q - pq)))),
                step_refinement_max_velocity_difference_rad_s=float(max(abs(fine_v - pv))),
                original_extended_prefix_sha256=capture['source_sha256'])
            cases.append(case); print(json.dumps(case), flush=True)
            frozen.update({f'model{len(results)}_case{index}_' + key: value for key, value in dict(
                t=t, original_q3=q, original_v3=v, predicted_q3=pq, predicted_v3=pv).items()})
        results.append(dict(model_review=str(path.resolve()), model_review_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            parameters_refitted=False, elastic=elastic, solver_source_sha256=cpp_sha, cases=cases))
    report = dict(hardware_commands_issued=False, measured_states_modified=False, parameters_refitted=False,
        recorded_post_stop_s=2., model_resets_during_rollout=False, models=results,
        cause_identified=False, repair_validated=False, hardware_trial_allowed=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limitations=['Original stop commands are replayed as recorded; closed-loop trigger self-consistency remains a separate requirement.',
            'Unobserved elastic load motion is not independently measured.',
            'No reported lack of contact is a hardware contact measurement.',
            'A failed frozen fit is not proof that an entire physical model family is impossible.'])
    (args.output / 'review.json').write_text(json.dumps(report, indent=2) + '\n')
    np.savez_compressed(args.output / 'extended_arrays.npz', **frozen)


if __name__ == '__main__':
    main()

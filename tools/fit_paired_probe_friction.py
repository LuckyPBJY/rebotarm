#!/usr/bin/env python3
"""Train a conditional J3 load/friction relation on captures 1/2 only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory',type=Path,required=True)
    args=ap.parse_args();directory=args.directory
    source=directory/'paired_load_audit.json'
    audit=json.loads(source.read_text())
    training=[pair for case in audit['results'][:2] for pair in case['pair_details']]
    x=np.array([pair['nominal_load_magnitude_nm'] for pair in training])
    y=np.array([pair['odd_residual_nm'] for pair in training])
    fit=least_squares(lambda p:p[0]+p[1]*x-y,[.1,.2],
        bounds=([0.,0.],[3.,1.]),loss='soft_l1',f_scale=.15)
    constant=float(least_squares(lambda p:p[0]-y,[1.8],bounds=([0.],[5.]),loss='soft_l1',f_scale=.15).x[0])
    results=[]
    for index,case in enumerate(audit['results']):
        pairs=case['pair_details'];load=np.array([pair['nominal_load_magnitude_nm'] for pair in pairs])
        friction=np.array([pair['odd_residual_nm'] for pair in pairs]);prediction=fit.x[0]+fit.x[1]*load
        if not len(load):raise ValueError('A capture has no matched pairs')
        results.append(dict(capture=case['capture'],partition='training' if index<2 else 'held_out',
            n=len(pairs),load_median=float(np.median(load)),friction_median=float(np.median(friction)),
            constant_error_p50_p95=np.percentile(abs(constant-friction),[50,95]).tolist(),
            load_model_error_p50_p95=np.percentile(abs(prediction-friction),[50,95]).tolist(),
            prediction_median=float(np.median(prediction))))
    output=dict(train_captures=['capture1','capture2'],held_out_captures=['capture3','capture4'],
        captures_1_and_2_include_all_available_legs=True,
        model='nonnegative_intercept_plus_nonnegative_coefficient_abs_nominal_J3_gravity',
        intercept_nm=float(fit.x[0]),load_coefficient=float(fit.x[1]),constant_baseline_nm=constant,
        training_load_range_nm=[float(min(x)),float(max(x))],
        training_design_condition_number=float(np.linalg.cond(np.c_[np.ones(len(x)),x])),
        results=results,physical_parameters_changed=False,hardware_validated=False,
        limitations=['Conditional even/odd decomposition assumes roughly symmetric friction.',
            'Matched pairs and nearby trajectory samples are correlated; n is not an independent sample count.',
            'An intercept at the nonnegative bound does not establish zero friction at zero gravity torque.',
            'Predictions outside the measured load/posture region are not physically qualified.',
            'Lower force-fit error alone does not validate a complete trajectory or control policy.'],
        source_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),source)})
    (directory/'paired_load_friction_fit.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(dict(intercept_nm=output['intercept_nm'],load_coefficient=output['load_coefficient'],results=results)))


if __name__=='__main__':main()

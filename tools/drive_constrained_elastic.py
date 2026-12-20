"""Offline two-mass hypothesis constrained by an actual drive readback.

The existing adaptive solver is unchanged. The link inertia and reflected
rotor inertia add; the optimizer cannot independently choose motor fraction.
Drive-identified inertia is a disclosed estimate, not calibrated ground truth.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from adaptive_friction_integration import adaptive_trajectory
from fit_bristle_friction_model import decode


PARAMETER_ORDER = ['link_inertia_scale', 'load_and_torque_bias_nm', 'kinetic_nm',
    'static_excess_nm', 'velocity_width_rad_s', 'bristle_stiffness_nm_rad',
    'viscous_nm_s_rad', 'host_alignment_offset_s', 'transmission_stiffness_nm_rad',
    'transmission_damping_nm_s_rad']


class DriveConstrainedElasticPlant:
    def __init__(self, lib, query_path):
        self.lib = lib; self.query_path = Path(query_path)
        query = json.loads(self.query_path.read_text())
        if not query['readonly_parameter_query_complete'] or query['error']:
            raise ValueError('Complete actual driver readback required')
        rows = [row for row in query['values'] if row['joint'] == 3]
        if any(row['error'] for row in rows):
            raise ValueError('Invalid driver parameter response')
        values = {row['name']: row['value'] for row in rows}
        self.rotor_inertia = float(values['Inertia'])
        self.gear_ratio = float(values['Gr'])
        if not np.isfinite([self.rotor_inertia, self.gear_ratio]).all() or min(self.rotor_inertia, self.gear_ratio) <= 0:
            raise ValueError('Finite positive identified rotor inertia and gear ratio required')
        self.reflected_inertia = self.rotor_inertia * self.gear_ratio ** 2

    def moments(self, capture, parameters):
        if len(parameters) != 10:
            raise ValueError('Ten constrained model parameters required')
        link = float(capture['mass'][0, 2, 2] * np.exp(parameters[0]))
        return dict(link_inertia_kg_m2=link, reflected_rotor_inertia_kg_m2=self.reflected_inertia,
            total_inertia_kg_m2=link + self.reflected_inertia,
            motor_fraction=self.reflected_inertia / (link + self.reflected_inertia))

    def solver_parameters(self, capture, parameters):
        moments = self.moments(capture, parameters)
        return np.r_[np.log(moments['total_inertia_kg_m2'] / capture['mass'][0, 2, 2]),
            parameters[1:8], moments['motor_fraction'], parameters[8:10]]

    def drive_constrained_trajectory(self, capture, parameters, *, include_load=False, rtol=1e-10):
        return adaptive_trajectory(self.lib, capture, self.solver_parameters(capture, parameters),
            include_load=include_load, rtol=rtol)

    def decoded(self, parameters):
        return [*decode(parameters[:7]).tolist(), float(parameters[7]),
            float(np.exp(parameters[8])), float(np.exp(parameters[9]))]

    def describe(self):
        return dict(model_kind='drive_readback_constrained_two_mass_hypothesis',
            query_path=str(self.query_path.resolve()),
            query_sha256=hashlib.sha256(self.query_path.read_bytes()).hexdigest(),
            wrapper_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            identified_rotor_inertia_kg_m2=self.rotor_inertia, gear_ratio=self.gear_ratio,
            assumed_reflected_rotor_inertia_kg_m2=self.reflected_inertia,
            motor_fraction_free_parameter=False, link_plus_rotor_inertia=True,
            physical_rotor_inertia_independently_measured=False,
            observed_variable='Original native CAN motor-coordinate position/velocity',
            output_shaft_position_observed_during_fault=False,
            absolute_encoder_zero_difference_calibrated=False,
            driver_parameters_written=False, URDF_modified=False)

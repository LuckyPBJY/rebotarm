"""Schema2.8: paired observations and pre-shaper actions, with binary gripper."""
import numpy as np
from .binary_gripper import closed_from_travel


STATE_FIELDS = {
    'obs/joints/qpos': (7, np.float32),
    'obs/joints/qvel': (7, np.float32),
    'obs/joints/qtau': (7, np.float32),
    'obs/eef': (8, np.float32),
    'action/joints/qpos': (7, np.float32),
    'action/eef': (8, np.float32),
}


def state_values(sample):
    from . import config
    def vector(group, name, size):
        values = np.asarray(sample[group].get(name, np.full(size, np.nan)), dtype=float).ravel()
        if len(values) < size:
            raise ValueError(f'{group}/{name} has fewer than{size} values')
        return values[:size]

    def gripper(group):
        record = sample[group]
        if 'gripper_binary' in record:
            command = float(np.asarray(record['gripper_binary']).ravel()[0])
            if command not in (0., 1.):
                raise ValueError('Recorded gripper command must be binary')
            return [int(command)]
        if 'gripper' in record:
            travel = np.asarray(record['gripper']).ravel()[0]
        else:
            values = np.asarray(record.get('qpos', [])).ravel()
            if len(values) < 7:
                raise ValueError(f'Missing {group} gripper state; refusing to invent a binary value')
            travel = values[6]
        return [closed_from_travel(travel, config.GRIPPER_TRAVEL_M)]

    observed_gripper = gripper('obs')
    requested_gripper = gripper('action')
    return {
        'obs/joints/qpos': np.r_[vector('obs', 'qpos', 6), observed_gripper],
        'obs/joints/qvel': np.r_[vector('obs', 'qvel', 6), 0.],
        'obs/joints/qtau': np.r_[vector('obs', 'qtau', 6), 0.],
        'obs/eef': np.r_[vector('obs', 'ee_pos', 3), vector('obs', 'ee_quat', 4), observed_gripper],
        'action/joints/qpos': np.r_[vector('action', 'qpos', 6), requested_gripper],
        'action/eef': np.r_[vector('action', 'ee_pos', 3), vector('action', 'ee_quat', 4), requested_gripper],
    }

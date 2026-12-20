"""One-off data trial: validate existing MIT mode/TMAX, never write registers.

The original interface still preloads the current measured position and uses
the original enable/hold/release path. This adapter does not construct a bus.
"""
import math


class NoRegisterWriteMotor:
    def __init__(self, motor):
        self._motor = motor

    def __getattr__(self, name):
        if (name.startswith(('write_', 'set_', 'robstride_write_', 'robstride_set_'))
                or name == 'store_parameters'):
            raise RuntimeError('Parameter writes forbidden in data trial: ' + name)
        return getattr(self._motor, name)

    def ensure_mode(self, mode, timeout_ms=1000):
        if int(mode) != 1:
            raise RuntimeError('Data trial requires the existing MIT mode')
        if self._motor.get_register_u32(10, timeout_ms) != 1:
            raise RuntimeError('Existing motor CTRL_MODE is not MIT; no change made')


class ParameterPreservingDevice:
    def __init__(self, device):
        object.__setattr__(self, '_device', device)
        mappings = [device._arm._motor_map]
        mappings.extend(group._mm for group in device._arm._groups.values())
        wrappers = {}
        seen = set()
        for mapping in mappings:
            if id(mapping) in seen:
                continue
            seen.add(id(mapping))
            for name, motor in list(mapping.items()):
                wrapped = wrappers.setdefault(id(motor), NoRegisterWriteMotor(motor))
                mapping[name] = wrapped

    def __getattr__(self, name):
        return getattr(self._device, name)

    def __setattr__(self, name, value):
        setattr(self._device, name, value)

    def set_gripper_tmax(self, value):
        if self._arm.gripper.num_joints <= 0:
            raise RuntimeError('Expected original gripper motor is missing')
        name = self._arm.gripper._jn[0]
        actual = float(self._arm.gripper._mm[name].get_register_f32(23, 500))
        if not math.isfinite(actual) or abs(actual - float(value)) >= .05:
            raise RuntimeError(f'Existing gripper TMAX {actual} differs from {value}; no write made')
        return True

    def verify_existing_parameters(self):
        from . import config as C
        if self.control_mode != 'mit':
            raise RuntimeError('Data trial only supports existing MIT mode')
        # Verify every participating motor before the first preload/enable.
        for group in self._arm._groups.values():
            for name in group._jn:
                group._mm[name].ensure_mode(1, 500)
        self.set_gripper_tmax(C.GRIPPER_TMAX)

    def enable(self, *args, **kwargs):
        from .interface.rebot_b601_dm_interface import RebotB601DMInterface
        self.verify_existing_parameters()
        # Use the original preload/enable sequence with the read-only TMAX
        # verifier above and motor mode verifiers installed in the maps.
        return RebotB601DMInterface.enable(self, *args, **kwargs)

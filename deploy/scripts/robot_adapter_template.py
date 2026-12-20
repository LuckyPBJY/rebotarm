"""The robot-side AI must implement these SDK bindings; this file never drives hardware."""

from dataclasses import dataclass
import numpy as np


@dataclass
class StampedObservation:
    controller_step: int
    # Raw 7-value recording representation, NOT normalized and NOT end-effector pose.
    qpos: np.ndarray
    base_rgb: np.ndarray
    wrist_rgb: np.ndarray

    def policy_payload(self):
        state = np.asarray(self.qpos, dtype=np.float32)
        assert state.shape == (7,) and np.isfinite(state).all()
        for image in (self.base_rgb, self.wrist_rgb):
            assert image.dtype == np.uint8 and image.ndim == 3 and image.shape[-1] == 3
        return {
            "obs/joints/qpos": state,
            "obs/images/base_camera": self.base_rgb,
            "obs/images/wrist_camera": self.wrist_rgb,
            "prompt": "pick fruits and put them in the basket",
        }


class RobotSDKAdapter:
    def read_observation(self, controller_step: int) -> StampedObservation:
        """Map SDK joint order/units/gripper coding and RGB cameras to the recording contract."""
        raise NotImplementedError(
            "Requires the actual robot model, SDK and recording joint mapping"
        )

    def apply_joint_target(self, command: np.ndarray):
        """command[:6]: absolute joint targets in recording units; command[6]: gripper representation.

        Implement SDK unit conversion, true hardware joint limits and gripper0/1 semantics here.
        The caller consumes one command at each 30-Hz policy tick.
        """
        raise NotImplementedError(
            "Never send model commands before SDK joint/gripper mapping is implemented"
        )

    def stop(self):
        """Implement a real low-level stop/hold; the RTC queue does not provide one."""
        raise NotImplementedError("Requires the robot SDK stop/hold implementation")

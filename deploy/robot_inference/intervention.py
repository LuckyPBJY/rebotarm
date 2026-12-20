"""Thread-safe source arbitration. Motion is applied only by the motor owner."""
from dataclasses import dataclass
import threading
import numpy as np


@dataclass(frozen=True)
class HumanInput:
    epoch: int
    stamp_ns: int
    active: bool
    joints: np.ndarray
    gripper: int
    goal: np.ndarray


class Intervention:
    def __init__(self):
        self.lock = threading.RLock()
        self.mode = 'inactive'
        self.epoch = 0
        self.model_generation = -1
        self.human = None
        self.button_down = False
        self.last_xr_ns = 0
        self.had_intervention = False

    def start(self):
        with self.lock:
            self.epoch += 1; self.mode = 'model'; self.human = None
            self.had_intervention = False

    def stop(self):
        with self.lock:
            self.epoch += 1; self.mode = 'inactive'; self.human = None

    def button(self, pressed):
        with self.lock:
            edge = bool(pressed) and not self.button_down
            self.button_down = bool(pressed)
            return edge

    def toggle(self):
        with self.lock:
            if self.mode not in ('model', 'human', 'resuming'): return None
            self.epoch += 1; self.human = None; self.had_intervention = True
            self.mode = 'resuming' if self.mode == 'human' else 'human'
            return self.mode, self.epoch

    def publish(self, sample):
        joints = np.asarray(sample.joints, float).copy()
        goal = np.asarray(sample.goal, float).copy()
        if joints.shape != (6,) or goal.shape != (7,) or not np.isfinite(np.r_[joints, goal]).all():
            raise ValueError('Invalid completed human action')
        if sample.gripper not in (0, 1): raise ValueError('Binary gripper required')
        joints.setflags(write=False); goal.setflags(write=False)
        owned = HumanInput(sample.epoch, sample.stamp_ns, bool(sample.active), joints, int(sample.gripper), goal)
        with self.lock:
            if self.mode != 'human' or sample.epoch != self.epoch: return False
            self.human = owned
            return True

    def snapshot(self):
        with self.lock:
            return self.mode, self.epoch, self.human

    def accept_model(self, generation):
        with self.lock:
            if self.mode == 'resuming' and generation == self.model_generation:
                self.mode = 'model'
                return True
            return self.mode == 'model'

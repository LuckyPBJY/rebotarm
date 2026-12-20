"""Ordinary asynchronous chunk replanning, without RTC conditioning or prefixes."""
import copy
from dataclasses import dataclass
import threading

import numpy as np
from openpi_client.rtc import AsyncRTCClient


@dataclass(frozen=True)
class ChunkRequest:
    generation: int
    start: int


class OrdinaryActionQueue:
    def __init__(self, horizon=50, action_dim=7):
        self.horizon, self.action_dim = horizon, action_dim
        self._lock = threading.RLock()
        self.reset()

    def reset(self):
        with self._lock:
            self._step = 0
            self._generation = getattr(self, '_generation', 0)+1
            self._actions = np.empty((0, self.action_dim), np.float32)

    def _validate(self, actions):
        actions = np.asarray(actions, np.float32)
        if actions.shape != (self.horizon, self.action_dim) or not np.isfinite(actions).all():
            raise ValueError('Policy returned a nonfinite or incorrectly shaped action chunk')
        return actions.copy()

    def bootstrap(self, actions):
        with self._lock:
            if self._step or len(self._actions):
                raise RuntimeError('Bootstrap requires an empty reset queue')
            self._actions = self._validate(actions)

    @property
    def step(self):
        with self._lock:
            return self._step

    @property
    def remaining(self):
        with self._lock:
            return len(self._actions)

    def pop(self):
        with self._lock:
            if not len(self._actions):
                raise RuntimeError('Ordinary action queue underrun; caller must hold')
            action = self._actions[0].copy()
            self._actions = self._actions[1:]
            self._step += 1
            return action

    def request(self, observation_step):
        with self._lock:
            if observation_step != self._step:
                raise ValueError('Observation was not acquired in the current controller step')
            return ChunkRequest(self._generation, self._step)

    def merge(self, request, actions):
        actions = self._validate(actions)
        with self._lock:
            elapsed = self._step-request.start
            if request.generation != self._generation or not 0 <= elapsed < self.horizon:
                return False
            # Predictions are indexed from the observation step. Discard only
            # rows whose policy steps have already elapsed; never replay row0.
            # No interpolation and no frozen prefix are used in ordinary mode.
            self._actions = actions[elapsed:].copy()
            self._generation += 1
            return True


class AsyncOrdinaryClient(AsyncRTCClient):
    """Reuse one-worker transport ownership; override all prefix request logic."""
    def request(self, observation, observation_step, delay=None):
        if self._pending is not None:
            raise RuntimeError('Poll the outstanding request before submitting another')
        if 'rtc' in observation:
            raise ValueError('Ordinary inference must not send RTC conditioning')
        token = self.queue.request(observation_step)
        self._pending = (token, self._executor.submit(self.policy.infer, copy.deepcopy(observation)))

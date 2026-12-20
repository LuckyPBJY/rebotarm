"""Timestamped RTC queue and asynchronous transport, independent of robot SDKs.

All indices are absolute controller steps. Observations must be stamped in this
same clock by the caller. A late response never overwrites executed actions.
"""

from concurrent.futures import ThreadPoolExecutor
import dataclasses
import threading

import numpy as np


@dataclasses.dataclass(frozen=True)
class Request:
    generation: int
    start: int
    delay: int
    prefix: np.ndarray


class ActionQueue:
    def __init__(self, horizon, action_dim, max_delay):
        if not 0 < max_delay < horizon or action_dim <= 0:
            raise ValueError("Require 0 < max_delay < horizon and action_dim > 0")
        self.horizon, self.action_dim, self.max_delay = horizon, action_dim, max_delay
        self._lock = threading.RLock()
        self.reset()

    def reset(self):
        with self._lock:
            self._step = 0
            self._generation = getattr(self, "_generation", 0) + 1
            self._actions = np.empty((0, self.action_dim), dtype=np.float32)

    def _validate(self, actions):
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (self.horizon, self.action_dim) or not np.isfinite(actions).all():
            raise ValueError("Policy returned a nonfinite or incorrectly shaped action chunk")
        return actions.copy()

    def bootstrap(self, actions):
        with self._lock:
            if self._step or len(self._actions):
                raise RuntimeError("Bootstrap is only valid after reset")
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
                raise RuntimeError("RTC action queue underrun; caller must stop playback")
            action = self._actions[0].copy()
            self._actions = self._actions[1:]
            self._step += 1
            return action

    def request(self, observation_step, delay):
        with self._lock:
            if type(delay) is not int or not 0 < delay <= self.max_delay:
                raise ValueError("delay must be an integer in [1, max_delay]")
            if observation_step != self._step:
                raise ValueError("Observation is stale; acquire one at the current controller step")
            if len(self._actions) < delay:
                raise RuntimeError("Insufficient committed actions to cover inference delay")
            return Request(self._generation, self._step, delay, self._actions[:delay].copy())

    def merge(self, request, actions):
        actions = self._validate(actions)
        with self._lock:
            elapsed = self._step - request.start
            if request.generation != self._generation or not 0 <= elapsed <= request.delay:
                return False
            # A response after the frozen prefix deadline cannot be safely spliced.
            if len(self._actions) < request.delay - elapsed:
                return False
            if not np.array_equal(actions[: request.delay], request.prefix):
                raise ValueError("Policy changed the committed prefix")
            # Keep all commands through start+delay, replace only its future.
            self._actions = np.concatenate(
                (
                    self._actions[: request.delay - elapsed],
                    actions[request.delay :],
                )
            )
            self._generation += 1
            return True


class AsyncRTCClient:
    """One outstanding request; the control thread calls pop independently.

    policy may be a WebsocketClientPolicy or an in-process policy. bootstrap is
    synchronous and must run before starting the controller. request is async;
    poll propagates transport errors and returns False for stale/late responses.
    """

    def __init__(self, policy, queue):
        self.policy, self.queue = policy, queue
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rtc")
        self._pending = None

    def bootstrap(self, observation):
        self.queue.bootstrap(self.policy.infer(observation)["actions"])

    def request(self, observation, observation_step, delay):
        if self._pending is not None:
            raise RuntimeError("Poll the outstanding RTC request before submitting another")
        token = self.queue.request(observation_step, delay)
        import copy

        payload = copy.deepcopy(observation)
        payload["rtc"] = {"prefix": token.prefix, "delay": token.delay}
        self._pending = (token, self._executor.submit(self.policy.infer, payload))

    def poll(self):
        if self._pending is None or not self._pending[1].done():
            return None
        token, future = self._pending
        self._pending = None
        return self.queue.merge(token, future.result()["actions"])

    def wait(self, timeout):
        """Bounded wait for callers outside the real-time controller thread."""
        if self._pending is None:
            return None
        self._pending[1].result(timeout=timeout)
        return self.poll()

    def close(self):
        self._executor.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

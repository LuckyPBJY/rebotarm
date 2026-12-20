"""Inference RTC sends both its immutable prefix and soft-guidance continuation."""
import copy
from dataclasses import dataclass
import numpy as np
from openpi_client.rtc import ActionQueue, AsyncRTCClient, Request


@dataclass(frozen=True)
class GuidedRequest(Request):
    previous_actions: np.ndarray


class GuidedActionQueue(ActionQueue):
    def request(self, observation_step, delay):
        with self._lock:
            request = super().request(observation_step, delay)
            return GuidedRequest(request.generation, request.start, request.delay,
                                 request.prefix, self._actions.copy())


class AsyncGuidedClient(AsyncRTCClient):
    def request(self, observation, observation_step, delay):
        if self._pending is not None:
            raise RuntimeError('Poll the outstanding request first')
        token = self.queue.request(observation_step, delay)
        payload = copy.deepcopy(observation)
        payload['rtc'] = dict(delay=token.delay, prefix=token.prefix,
                              previous_actions=token.previous_actions)
        self._pending = (token, self._executor.submit(self.policy.infer, payload))

"""Bounded websocket transport compatible with the original OpenPI wire format."""

import threading
import socket

from openpi_client import base_policy, msgpack_numpy
import websockets.sync.client


class TimedPolicyClient(base_policy.BasePolicy):
    def __init__(self, host="127.0.0.1", port=8000, timeout=2.0):
        self.timeout = timeout
        self._lock = threading.Lock()
        self._packer = msgpack_numpy.Packer()
        self._ws = websockets.sync.client.connect(
            f"ws://{host}:{port}",
            compression=None,
            max_size=None,
            open_timeout=10,
            close_timeout=2,
            proxy=None,
        )
        self.metadata = msgpack_numpy.unpackb(self._ws.recv(timeout=10))

    def infer(self, observation):
        with self._lock:
            try:
                self._ws.send(self._packer.pack(observation))
                reply = self._ws.recv(timeout=self.timeout)
            except Exception:
                self._ws.close()
                raise
            if isinstance(reply, str):
                raise RuntimeError(f"Inference server returned an error: {reply}")
            return msgpack_numpy.unpackb(reply)

    def reset(self):
        pass

    def close(self):
        self._ws.close()

    def abort(self):
        """Interrupt pending I/O before joining an asynchronous controller worker."""
        try:
            self._ws.socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._ws.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

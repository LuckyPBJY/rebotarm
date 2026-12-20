"""Read joint demonstrations directly from per-episode HDF5 files."""

import bisect
from collections import OrderedDict
import io
import operator
import pathlib

import h5py
import numpy as np
from PIL import Image

STATE = "obs/joints/qpos"
ACTION = "action/joints/qpos"
CAMERAS = ("obs/images/base_camera", "obs/images/wrist_camera")


class Hdf5JointDataset:
    def __init__(self, directory, horizon):
        self.paths = sorted(pathlib.Path(directory).glob("ep_*.h5"))
        if not self.paths:
            raise FileNotFoundError(f"No episode HDF5 files in {directory}")
        self.horizon = horizon
        self.states = []
        self.actions = []
        for path in self.paths:
            with h5py.File(path, "r") as episode:
                state = episode[STATE][:]
                action = episode[ACTION][:]
                if state.ndim != 2 or state.shape[1] != 7 or state.shape != action.shape or not len(state):
                    raise ValueError(f"Invalid joint state/action shapes in {path}")
                if not np.isfinite(state).all() or not np.isfinite(action).all():
                    raise ValueError(f"Nonfinite joints in {path}")
                if any(episode[key].shape != (len(state),) for key in CAMERAS):
                    raise ValueError(f"Camera and joint lengths disagree in {path}")
                self.states.append(state.astype(np.float32, copy=False))
                self.actions.append(action.astype(np.float32, copy=False))
        self.ends = np.cumsum([len(state) for state in self.states]).tolist()
        self._files = OrderedDict()

    def __getstate__(self):
        # Spawned workers open their own HDF5 handles.
        return {**self.__dict__, "_files": OrderedDict()}

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        index = operator.index(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        ep = bisect.bisect_right(self.ends, index)
        frame = index - (self.ends[ep - 1] if ep else 0)
        action = self.actions[ep]
        indices = frame + np.arange(self.horizon)
        pad = indices >= len(action)
        sample = {
            STATE: self.states[ep][frame],
            ACTION: action[np.minimum(indices, len(action) - 1)],
            f"{ACTION}_is_pad": pad,
        }
        episode = self._files.pop(ep, None)
        if episode is None:
            if len(self._files) >= 16:
                self._files.popitem(last=False)[1].close()
            episode = h5py.File(self.paths[ep], "r")
        self._files[ep] = episode
        for key in CAMERAS:
            with Image.open(io.BytesIO(bytes(episode[key][frame]))) as image:
                sample[key] = np.asarray(image.convert("RGB"))
        return sample

    def joint_windows(self):
        """Yield valid action windows and anchor states in batches for normalization."""
        offsets = np.arange(self.horizon)
        for states, actions in zip(self.states, self.actions, strict=True):
            for start in range(0, len(states), 256):
                end = min(start + 256, len(states))
                indices = np.arange(start, end)[:, None] + offsets
                valid = indices < len(states)
                yield states[start:end], actions[np.minimum(indices, len(states) - 1)], valid

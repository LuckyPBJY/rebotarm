"""Robot-independent input/output contract for the JAX RTC pipeline."""

import dataclasses
import json
import pathlib

import numpy as np

from openpi.models import model


@dataclasses.dataclass(frozen=True)
class RobotSpec:
    name: str
    state_dim: int
    action_dim: int
    control_hz: float
    # Model camera slot -> literal observation/dataset key (one to three views).
    cameras: dict[str, str]
    # One entry per action: state index to subtract, or None for absolute/velocity.
    delta_state_indices: tuple[int | None, ...]
    state_key: str = "observation.state"
    action_key: str = "action"
    default_prompt: str | None = None

    def __post_init__(self):
        if not self.name or not 0 < self.state_dim <= 32 or not 0 < self.action_dim <= 32:
            raise ValueError("name and state/action dimensions in [1,32] are required")
        if not np.isfinite(self.control_hz) or self.control_hz <= 0:
            raise ValueError("control_hz must be finite and positive")
        if not self.cameras or not set(self.cameras).issubset(model.IMAGE_KEYS):
            raise ValueError(f"cameras must map one to three slots from {model.IMAGE_KEYS}")
        if len(self.delta_state_indices) != self.action_dim:
            raise ValueError("delta_state_indices must have one entry per real action dimension")
        if any(i is not None and (type(i) is not int or not 0 <= i < self.state_dim) for i in self.delta_state_indices):
            raise ValueError("delta state indices must refer to actual state dimensions")
        keys = [self.state_key, self.action_key, *self.cameras.values()]
        if any(not isinstance(k, str) or not k for k in keys) or len(set(keys)) != len(keys):
            raise ValueError("state, action and camera keys must be distinct nonempty strings")

    @classmethod
    def load(cls, path):
        data = json.loads(pathlib.Path(path).read_text())
        data["delta_state_indices"] = tuple(data["delta_state_indices"])
        return cls(**data)

    def to_dict(self):
        return json.loads(json.dumps(dataclasses.asdict(self)))


def parse_image(value):
    image = np.asarray(value)
    if image.ndim != 3:
        raise ValueError("RGB images must have three dimensions")
    if image.shape[-1] != 3 and image.shape[0] == 3:
        image = np.moveaxis(image, 0, -1)
    if image.shape[-1] != 3:
        raise ValueError("RGB images must be HWC or CHW")
    if np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError("Floating-point images must be in [0,1]")
        image = np.rint(image * 255).astype(np.uint8)
    elif image.dtype != np.uint8:
        raise ValueError("Images must be uint8 or floating point in [0,1]")
    return image


@dataclasses.dataclass(frozen=True)
class RobotInputs:
    spec: RobotSpec

    def __call__(self, data):
        state = np.asarray(data[self.spec.state_key], dtype=np.float32)
        if state.shape != (self.spec.state_dim,) or not np.isfinite(state).all():
            raise ValueError("Observation state has the wrong shape or contains nonfinite values")
        images = {slot: parse_image(data[key]) for slot, key in self.spec.cameras.items()}
        reference = next(iter(images.values()))
        result = {
            "state": state,
            "image": {k: images.get(k, np.zeros_like(reference)) for k in model.IMAGE_KEYS},
            "image_mask": {k: np.asarray(k in images) for k in model.IMAGE_KEYS},
        }
        if self.spec.action_key in data:
            actions = np.asarray(data[self.spec.action_key], dtype=np.float32).copy()
            if actions.ndim != 2 or actions.shape[-1] != self.spec.action_dim or not np.isfinite(actions).all():
                raise ValueError("Actions must be finite [horizon, real_action_dim]")
            result["actions"] = actions
            pad = data.get(f"{self.spec.action_key}_is_pad")
            if pad is None:
                raise ValueError("Training samples require an episode-end action padding mask")
            pad = np.asarray(pad, dtype=bool)
            if pad.shape != actions.shape[:1] or pad[0] or np.any(pad[:-1] & ~pad[1:]):
                raise ValueError("action_is_pad must be a suffix mask with a valid first action")
            result["action_is_pad"] = pad
        prompt = data.get("prompt", self.spec.default_prompt)
        if prompt is not None:
            result["prompt"] = np.asarray(prompt)
        return result


@dataclasses.dataclass(frozen=True)
class RobotDelta:
    spec: RobotSpec
    inverse: bool = False

    def __call__(self, data):
        if "actions" in data:
            actions = np.asarray(data["actions"]).copy()
            for action_idx, state_idx in enumerate(self.spec.delta_state_indices):
                if state_idx is not None:
                    offset = data["state"][state_idx]
                    actions[..., action_idx] += offset if self.inverse else -offset
            data["actions"] = actions
        return data


@dataclasses.dataclass(frozen=True)
class RobotOutputs:
    spec: RobotSpec

    def __call__(self, data):
        return {"actions": np.asarray(data["actions"])[..., : self.spec.action_dim]}

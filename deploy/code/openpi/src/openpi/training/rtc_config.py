"""Build a robot-agnostic training config without editing the upstream registry."""

import dataclasses
import pathlib

from openpi import transforms
from openpi.models.pi0_config import Pi0Config
from openpi.policies.robot_adapter import RobotDelta
from openpi.policies.robot_adapter import RobotInputs
from openpi.policies.robot_adapter import RobotOutputs
from openpi.policies.robot_adapter import RobotSpec
from openpi.training import config
from openpi.training import weight_loaders


@dataclasses.dataclass(frozen=True)
class RobotDataConfig(config.DataConfigFactory):
    spec: RobotSpec | None = None
    hdf5_dir: str | None = None

    def create(self, assets_dirs, model_config):
        if self.spec is None:
            raise ValueError("Robot specification is required")
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            hdf5_dir=self.hdf5_dir,
            data_transforms=transforms.Group(
                inputs=(RobotInputs(self.spec), RobotDelta(self.spec)),
                outputs=(RobotDelta(self.spec, inverse=True), RobotOutputs(self.spec)),
            ),
            model_transforms=config.ModelTransformFactory(self.spec.default_prompt)(model_config),
            action_sequence_keys=(self.spec.action_key,),
            prompt_from_task=self.spec.default_prompt is None,
        )

    def rtc_contract(self):
        return self.spec.to_dict()


def build_config(
    spec,
    *,
    repo_id,
    base_params,
    max_delay=10,
    horizon=50,
    lora=False,
    exp_name="rtc",
    batch_size=8,
    steps=30000,
    workers=2,
    fsdp_devices=1,
    assets_dir="./assets",
    checkpoint_dir="./checkpoints",
    resume=False,
):
    if any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in spec.name):
        raise ValueError("Robot name must use letters, numbers, underscore or hyphen")
    model = Pi0Config(
        pi05=True,
        rtc_max_delay=max_delay,
        rtc_action_dim=spec.action_dim,
        action_horizon=horizon,
        paligemma_variant="gemma_2b_lora" if lora else "gemma_2b",
        action_expert_variant="gemma_300m_lora" if lora else "gemma_300m",
    )
    return config.TrainConfig(
        name=f"pi05_rtc_{spec.name}",
        exp_name=exp_name,
        model=model,
        data=RobotDataConfig(repo_id=repo_id, spec=spec, assets=config.AssetsConfig(asset_id=spec.name)),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(pathlib.Path(base_params).expanduser().resolve())),
        freeze_filter=model.get_freeze_filter(),
        ema_decay=None,
        wandb_enabled=False,
        assets_base_dir=assets_dir,
        checkpoint_base_dir=checkpoint_dir,
        batch_size=batch_size,
        num_train_steps=steps,
        num_workers=workers,
        fsdp_devices=fsdp_devices,
        resume=resume,
    )

"""Checkpoint contract: reject accidental vanilla/RTC or robot-spec mismatches."""

import dataclasses
import hashlib
import json
import pathlib

from openpi.shared import normalize


def contract(config):
    data = config.data.rtc_contract() if hasattr(config.data, "rtc_contract") else None
    return {"version": 1, "model": dataclasses.asdict(config.model), "robot": data}


def save(directory, config):
    if getattr(config.model, "rtc_max_delay", 0):
        directory = pathlib.Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        payload = contract(config)
        payload["norm_sha256"] = {
            str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in directory.rglob("norm_stats.json")
        }
        (directory / "rtc.json").write_text(json.dumps(payload, indent=2) + "\n")


def validate(checkpoint_dir, config):
    path = pathlib.Path(checkpoint_dir) / "assets/rtc.json"
    expected = getattr(config.model, "rtc_max_delay", 0) > 0
    if path.exists():
        payload = json.loads(path.read_text())
        hashes = payload.pop("norm_sha256", {})
        if not expected or payload != contract(config):
            raise ValueError("Checkpoint RTC/robot contract does not match the requested configuration")
        for relative, digest in hashes.items():
            stats_path = path.parent / relative
            if not stats_path.is_file() or hashlib.sha256(stats_path.read_bytes()).hexdigest() != digest:
                raise ValueError("Checkpoint normalization statistics changed after training")
    elif expected:
        raise ValueError("Checkpoint has no RTC training manifest; use base weights only for initialization")


def validate_norm_stats(checkpoint_dir, norm_stats, asset_id):
    """Reject accidental normalization overrides at resume/serving time."""
    path = pathlib.Path(checkpoint_dir) / "assets" / asset_id / "norm_stats.json"
    if norm_stats is None or not path.is_file():
        raise ValueError("RTC requires the checkpoint's normalization statistics")
    if json.loads(normalize.serialize_json(norm_stats)) != json.loads(path.read_text()):
        raise ValueError("RTC normalization statistics do not match the checkpoint")

"""Deterministic held-out action-imitation checkpoint selection. Never trains."""

import argparse
import csv
import dataclasses
import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/fruit_eval_20261112_213743"
DATA = ROOT / "session_20261112_213743"
CHECKPOINTS = ROOT / "runs/fruit_20261111/checkpoints/pi05_fruit_joints"
METRICS = (
    "joint_nmse",
    "joint_mse",
    "joint_mae",
    "first_joint_nmse",
    "gripper_mae",
    "gripper_accuracy",
    "gripper_tp",
    "gripper_positive",
    "gripper_tn",
    "gripper_negative",
    "joint0_mse",
    "joint1_mse",
    "joint2_mse",
    "joint3_mse",
    "joint4_mse",
    "joint5_mse",
)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def checkpoints(variant):
    parent = CHECKPOINTS / f"fruit_20261111_{variant}"
    return sorted(
        (p for p in parent.iterdir() if p.is_dir() and p.name.isdecimal() and (p / "_CHECKPOINT_METADATA").is_file()),
        key=lambda p: int(p.name),
    )


def noise_for(seed, episode, frame):
    return np.random.default_rng(np.random.SeedSequence([seed, int(episode), int(frame)])).standard_normal(
        (50, 32), dtype=np.float32
    )


def window_metrics(prediction, target, valid, delay, scale, offset):
    """Per observation, exclude committed prefix/padding and padded dimensions."""
    prediction = np.asarray(prediction, dtype=np.float64)[..., :7]
    target = np.asarray(target, dtype=np.float64)[..., :7]
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite model actions")
    active = np.asarray(valid, dtype=bool) & (np.arange(target.shape[1])[None, :] >= delay)
    count = active.sum(axis=1)
    if np.any(count == 0):
        raise ValueError("Every evaluated observation must have an uncommitted valid target")
    error = prediction - target
    physical_error = error * scale

    def mean(value):
        return np.where(active, value, 0).sum(axis=1) / count

    grip_pred = prediction[..., 6] * scale[6] + offset[6]
    grip_true = target[..., 6] * scale[6] + offset[6]
    positive = grip_true >= 0.5
    predicted_positive = grip_pred >= 0.5
    values = [
        mean(np.square(error[..., :6]).mean(axis=-1)),
        mean(np.square(physical_error[..., :6]).mean(axis=-1)),
        mean(np.abs(physical_error[..., :6]).mean(axis=-1)),
        np.square(error[:, delay, :6]).mean(axis=-1),
        mean(np.abs(physical_error[..., 6])),
        mean(predicted_positive == positive),
        (active & positive & predicted_positive).sum(axis=1),
        (active & positive).sum(axis=1),
        (active & ~positive & ~predicted_positive).sum(axis=1),
        (active & ~positive).sum(axis=1),
    ]
    values.extend(mean(np.square(physical_error[..., j])) for j in range(6))
    result = np.stack(values, axis=-1)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite evaluation metrics")
    return result


def prepare_cache():
    import h5py
    import train_fruit

    from openpi import transforms
    from openpi.training import checkpoints as ckpt
    from openpi.training.hdf5_joint_dataset import ACTION
    from openpi.training.hdf5_joint_dataset import STATE
    from openpi.training.hdf5_joint_dataset import Hdf5JointDataset

    cache_dir = OUT / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfg = train_fruit.training_config("baseline", 8, 0)
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    norm_path = checkpoints("baseline")[-1] / "assets/fruit_joints/norm_stats.json"
    digest = hashlib.sha256(norm_path.read_bytes()).hexdigest()
    for variant in ("baseline", "rtc"):
        for p in checkpoints(variant):
            if hashlib.sha256((p / "assets/fruit_joints/norm_stats.json").read_bytes()).hexdigest() != digest:
                raise ValueError(f"Normalization mismatch: {p}")
    stats = ckpt.load_norm_stats(norm_path.parent.parent, "fruit_joints")
    transform = transforms.compose(
        [
            *dc.data_transforms.inputs,
            transforms.Normalize(stats, use_quantiles=dc.use_quantile_norm),
            *dc.model_transforms.inputs,
        ]
    )
    inverse = transforms.Unnormalize({"actions": stats["actions"]}, use_quantiles=dc.use_quantile_norm)
    ds = Hdf5JointDataset(DATA, 50)
    paths = []
    start = 0
    for ep, end in enumerate(ds.ends):
        destination = cache_dir / f"episode_{ep:03d}.npz"
        frames = np.rint(np.linspace(0, end - start - 11, 64)).astype(int)
        samples = []
        for frame in frames:
            raw = ds[start + int(frame)]
            physical = raw[ACTION].copy()
            sample = transform(raw)
            recovered = inverse({"actions": sample["actions"].copy()})["actions"][:, :7]
            recovered[:, :6] += raw[STATE][None, :6]
            np.testing.assert_allclose(recovered, physical, rtol=1e-5, atol=2e-6)
            samples.append(sample)
        values = {"frames": frames, "episode": np.asarray(ep)}
        for k in ("state", "actions", "action_is_pad", "tokenized_prompt", "tokenized_prompt_mask"):
            values[k] = np.stack([s[k] for s in samples])
        for camera in samples[0]["image"]:
            values[f"image__{camera}"] = np.stack([s["image"][camera] for s in samples])
            values[f"mask__{camera}"] = np.stack([s["image_mask"][camera] for s in samples])
        np.savez(destination, **values)
        with h5py.File(ds.paths[ep], "r") as f:
            ns = f["t_mono_ns"][:].astype(np.int64)
            dt = np.diff(ns).reshape(-1) / 1e9
        paths.append(
            {
                "episode": ep,
                "source": str(ds.paths[ep]),
                "source_bytes": ds.paths[ep].stat().st_size,
                "source_mtime_ns": ds.paths[ep].stat().st_mtime_ns,
                "frames": frames.tolist(),
                "cache": str(destination),
                "cache_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                "median_frame_interval_s": float(np.median(dt)),
            }
        )
        print(json.dumps({"cache_episode": ep, "total": len(ds.paths)}, sort_keys=True), flush=True)
        start = end
    action_stats = stats["actions"]
    if dc.use_quantile_norm:
        scale = (np.asarray(action_stats.q99) - np.asarray(action_stats.q01) + 1e-6) / 2
        offset = np.asarray(action_stats.q01) + scale
    else:
        scale = np.asarray(action_stats.std) + 1e-6
        offset = np.asarray(action_stats.mean)
    atomic_json(
        cache_dir / "sample_manifest.json",
        {
            "data": str(DATA),
            "state_key": STATE,
            "action_key": ACTION,
            "prompt": train_fruit.SPEC.default_prompt,
            "horizon": 50,
            "cache_samples_per_episode": 64,
            "normalization_sha256": digest,
            "physical_scale": scale.tolist(),
            "physical_offset": offset.tolist(),
            "use_quantile_norm": dc.use_quantile_norm,
            "sample_rule": "64 evenly spaced anchors, last anchor n-11; all delays retain a valid suffix",
            "episodes": paths,
        },
    )


class EvaluationModel:
    def __init__(self, cfg):
        import flax.nnx as nnx
        import jax
        import jax.numpy as jnp

        self.cfg = cfg
        self.graph, self.state = nnx.split(nnx.eval_shape(cfg.model.create, jax.random.key(0)))
        graph = self.graph
        is_rtc = cfg.model.rtc_max_delay > 0

        @jax.jit
        def predict(state, obs, noise, prefix, delay):
            model = nnx.merge(graph, state)
            kwargs = {"num_steps": 10, "noise": noise}
            if is_rtc:
                kwargs.update(action_prefix=prefix, prefix_length=delay)
            return model.sample_actions(jax.random.key(0), obs, **kwargs)

        self.predict = predict
        self.dtype = jnp.bfloat16

    def load(self, checkpoint, norm_digest):
        import jax

        from openpi.models import model as model_lib
        from openpi.training import rtc_metadata

        rtc_metadata.validate(checkpoint, self.cfg)
        p = checkpoint / "assets/fruit_joints/norm_stats.json"
        if hashlib.sha256(p.read_bytes()).hexdigest() != norm_digest:
            raise ValueError("Evaluation cache normalization differs from checkpoint")
        params = model_lib.restore_params(checkpoint / "params", dtype=self.dtype)
        # Explicit runtime state: the compiled graph is reused, never frozen at the first checkpoint.
        self.state.replace_by_pure_dict(params)
        leaves = jax.tree.leaves(self.state)
        if any(not hasattr(x, "shape") for x in leaves):
            raise ValueError("Invalid checkpoint state")
        del params
        gc.collect()


def cache_samples(samples_per_episode):
    manifest = json.loads((OUT / "cache/sample_manifest.json").read_text())
    chosen = np.rint(np.linspace(0, 63, samples_per_episode)).astype(int)
    if len(np.unique(chosen)) != samples_per_episode:
        raise ValueError("Sampling cache indices must be unique")
    values = []
    for ep in manifest["episodes"]:
        source = Path(ep["source"])
        if source.stat().st_size != ep["source_bytes"] or source.stat().st_mtime_ns != ep["source_mtime_ns"]:
            raise ValueError(f"Validation source changed after audit: {source}")
        with np.load(ep["cache"]) as data:
            # Read each episode array once. Retaining a view from data[k][i]
            # inside the anchor loop would reload and retain the entire array
            # for every anchor (tens of GB for dense evaluation).
            arrays = {k: np.asarray(data[k]) for k in data.files}
            for i in chosen:
                sample = {k: np.asarray(arrays[k][i]) for k in arrays if k not in ("frames", "episode")}
                sample.update(episode=ep["episode"], frame=int(arrays["frames"][i]))
                values.append(sample)
    return manifest, values


def batch_observation(samples):
    from openpi.models.model import Observation

    flat = {k: np.stack([s[k] for s in samples]) for k in samples[0] if k not in ("episode", "frame")}
    data = {k: flat[k] for k in ("state", "tokenized_prompt", "tokenized_prompt_mask", "action_is_pad")}
    data["image"] = {k.removeprefix("image__"): v for k, v in flat.items() if k.startswith("image__")}
    data["image_mask"] = {k.removeprefix("mask__"): v for k, v in flat.items() if k.startswith("mask__")}
    return Observation.from_dict(data), flat["actions"], ~flat["action_is_pad"]


def evaluate(model, samples, manifest, delays, seeds, batch_size, *, pilot=False):
    import jax
    import jax.numpy as jnp

    episode_count = len(manifest["episodes"])
    sums = np.zeros((len(seeds), len(delays), episode_count, len(METRICS)))
    counts = np.zeros((len(seeds), len(delays), episode_count), dtype=int)
    scale = np.asarray(manifest["physical_scale"])
    offset = np.asarray(manifest["physical_offset"])
    first_prediction = None
    inference_seconds = 0.0
    steady_inference_seconds = 0.0
    inference_calls = 0
    reference_check_seconds = 0.0
    for si, seed in enumerate(seeds):
        for begin in range(0, len(samples), batch_size):
            group = samples[begin : begin + batch_size]
            actual = len(group)
            group = group + [group[-1]] * (batch_size - actual)
            obs, target, valid = batch_observation(group)
            noise = np.stack([noise_for(seed, s["episode"], s["frame"]) for s in group])
            obs = jax.device_put(obs)
            noise = jax.device_put(noise)
            for di, delay in enumerate(delays):
                # Only committed actions may enter inference; future demonstration targets remain hidden.
                prefix = np.where(np.arange(50)[None, :, None] < delay, target, 0)
                prediction_start = time.monotonic()
                prediction = np.asarray(model.predict(model.state, obs, noise, jnp.asarray(prefix), jnp.asarray(delay)))
                prediction_seconds = time.monotonic() - prediction_start
                inference_seconds += prediction_seconds
                if inference_calls:
                    steady_inference_seconds += prediction_seconds
                inference_calls += 1
                if delay:
                    # JAX uses float32 inputs when x64 is disabled. Compare the
                    # committed prefix in that same dtype, retaining exact equality.
                    np.testing.assert_allclose(
                        prediction[:, :delay], prefix[:, :delay].astype(prediction.dtype), rtol=0, atol=0
                    )
                if first_prediction is None:
                    first_prediction = prediction.copy()
                    if pilot:
                        reference_start = time.monotonic()
                        import flax.nnx as nnx

                        from openpi.shared.nnx_utils import module_jit

                        fixed_model = nnx.merge(model.graph, model.state)
                        kwargs = {"noise": noise, "num_steps": 10}
                        if model.cfg.model.rtc_max_delay:
                            kwargs.update(action_prefix=jnp.asarray(prefix), prefix_length=jnp.asarray(delay))
                        reference = np.asarray(module_jit(fixed_model.sample_actions)(jax.random.key(0), obs, **kwargs))
                        np.testing.assert_allclose(prediction, reference, rtol=1e-4, atol=1e-4)
                        reference_check_seconds += time.monotonic() - reference_start
                metrics = window_metrics(prediction[:actual], target[:actual], valid[:actual], delay, scale, offset)
                for row, s in zip(metrics, group[:actual], strict=True):
                    sums[si, di, s["episode"]] += row
                    counts[si, di, s["episode"]] += 1
    if np.any(counts == 0):
        raise ValueError("Missing episode evaluation")
    # Counts for gripper recalls must remain sums, all other metrics are means of observation-level means.
    episode_values = sums / counts[..., None]
    for k in (6, 7, 8, 9):
        episode_values[..., k] = sums[..., k]
    by_delay = {}
    for di, delay in enumerate(delays):
        avg = episode_values[:, di].mean(axis=(0, 1))
        result = {key: float(v) for key, v in zip(METRICS, avg, strict=True)}
        result["joint_rmse"] = float(np.sqrt(result["joint_mse"]))
        recalls = []
        for numerator, denominator in ((6, 7), (8, 9)):
            den = episode_values[:, di, :, denominator].sum()
            recalls.append(float(episode_values[:, di, :, numerator].sum() / den) if den else None)
        result["gripper_positive_recall"], result["gripper_negative_recall"] = recalls
        result["gripper_balanced_accuracy"] = float(np.mean([r for r in recalls if r is not None]))
        by_delay[str(delay)] = result
    primary = float(episode_values[..., 0].mean())
    return (
        {
            "primary_joint_nmse": primary,
            "d0_joint_nmse": by_delay["0"]["joint_nmse"],
            "by_delay": by_delay,
            "samples": len(samples),
            "seeds": seeds,
            "delays": delays,
            "timing": {
                "inference_seconds": inference_seconds,
                "inference_calls": inference_calls,
                "steady_inference_seconds": steady_inference_seconds,
                "steady_inference_calls": max(0, inference_calls - 1),
                "reference_check_seconds": reference_check_seconds,
            },
        },
        episode_values,
        first_prediction,
    )


def run(args):
    import jax
    import train_fruit

    if jax.default_backend() != "gpu" or jax.device_count() != 1:
        raise RuntimeError(f"Expected one GPU for evaluation: {jax.devices()}")
    variant = args.variant
    cfg = train_fruit.training_config(variant, args.batch_size, 0)
    manifest, samples = cache_samples(8 if args.stage in ("screen", "pilot") else 64)
    delays = [0] if variant == "baseline" else [0, 3, 6, 10]
    seeds = [42] if args.stage in ("screen", "pilot") else [42, 43, 44]
    candidates = checkpoints(variant)
    if args.steps:
        requested = {int(x) for x in args.steps.split(",")}
        candidates = [p for p in candidates if int(p.name) in requested]
        if {int(p.name) for p in candidates} != requested:
            raise ValueError("Requested checkpoint missing or incomplete")
    elif args.stage == "dense":
        records = [json.loads(p.read_text()) for p in (OUT / variant / "screen").glob("*.json")]
        expected = {int(p.name) for p in candidates}
        if {r["step"] for r in records} != expected:
            raise ValueError("Screening must cover all complete checkpoints before dense selection")
        selected = {r["step"] for r in sorted(records, key=lambda r: r["primary_joint_nmse"])[:5]}
        candidates = [p for p in candidates if int(p.name) in selected]
    if args.stage == "pilot":
        candidates = [candidates[0], candidates[-1]]
        samples = [next(s for s in samples if s["episode"] == ep) for ep in range(len(manifest["episodes"]))]
    destination = OUT / variant / args.stage
    destination.mkdir(parents=True, exist_ok=True)
    protocol = {
        "variant": variant,
        "stage": args.stage,
        "delays": delays,
        "seeds": seeds,
        "batch_size": args.batch_size,
        "samples": len(samples),
        "sample_manifest_sha256": hashlib.sha256((OUT / "cache/sample_manifest.json").read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "model_config": dataclasses.asdict(cfg.model),
    }
    protocol_digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    for existing in destination.glob("*.json"):
        if args.stage != "pilot" and json.loads(existing.read_text()).get("protocol_sha256") != protocol_digest:
            raise ValueError(f"Preserve/archive incompatible prior scores before rerun: {existing}")
    atomic_json(
        destination / "manifest.json.meta",
        {
            "variant": variant,
            "stage": args.stage,
            "checkpoints": [int(p.name) for p in candidates],
            "delays": delays,
            "seeds": seeds,
            "batch_size": args.batch_size,
            "sample_manifest_sha256": hashlib.sha256((OUT / "cache/sample_manifest.json").read_bytes()).hexdigest(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "model_config": dataclasses.asdict(cfg.model),
            "jax": jax.__version__,
            "devices": [str(d) for d in jax.devices()],
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "selection_metric": "episode mean normalized 6-joint action MSE, mean over declared delays/seeds",
            "protocol_sha256": protocol_digest,
        },
    )
    model = EvaluationModel(cfg)
    previous_prediction = None
    for p in candidates:
        path = destination / f"{p.name}.json"
        if path.exists() and args.stage != "pilot":
            record = json.loads(path.read_text())
            if (
                record.get("stage") != args.stage
                or record.get("samples") != len(samples)
                or record.get("seeds") != seeds
                or record.get("protocol_sha256") != protocol_digest
                or not path.with_suffix(".npz").exists()
            ):
                raise ValueError("Existing score contract mismatch")
            print(json.dumps({"skip_complete": str(path)}), flush=True)
            continue
        start = time.monotonic()
        model.load(p, manifest["normalization_sha256"])
        load_seconds = time.monotonic() - start
        scores, episode_values, first_prediction = evaluate(
            model, samples, manifest, delays, seeds, args.batch_size, pilot=args.stage == "pilot"
        )
        if (
            args.stage == "pilot"
            and previous_prediction is not None
            and np.allclose(previous_prediction, first_prediction, rtol=0, atol=1e-6)
        ):
            raise AssertionError("Changing checkpoint state did not change inference")
        previous_prediction = first_prediction
        scores.update(
            variant=variant,
            stage=args.stage,
            step=int(p.name),
            checkpoint=str(p),
            elapsed_seconds=time.monotonic() - start,
            load_seconds=load_seconds,
            checked_at=datetime.datetime.now().astimezone().isoformat(),
            protocol_sha256=protocol_digest,
        )
        np.savez(destination / f"{p.name}.npz", episode_values=episode_values, metrics=np.asarray(METRICS))
        atomic_json(path, scores)
        print(json.dumps(scores, sort_keys=True), flush=True)
    rows = sorted(
        (json.loads(p.read_text()) for p in destination.glob("*.json")), key=lambda r: r["primary_joint_nmse"]
    )
    with (destination / "ranking.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=(
                "variant",
                "stage",
                "step",
                "primary_joint_nmse",
                "d0_joint_nmse",
                "samples",
                "elapsed_seconds",
            ),
        )
        writer.writeheader()
        writer.writerows({k: row[k] for k in writer.fieldnames} for row in rows)


def summarize():
    """Select by dense mean, retaining episode uncertainty and exact scope."""
    manifest = json.loads((OUT / "cache/sample_manifest.json").read_text())
    episode_count = len(manifest["episodes"])
    bootstrap = np.random.default_rng(20261112).integers(0, episode_count, (10000, episode_count))
    selection = {
        "validation_data": str(DATA),
        "episodes": episode_count,
        "claim_type": "computed",
        "scope": "All complete checkpoints screened; top five per variant densely reevaluated",
        "metric": "episode-macro normalized six-joint MSE; baseline d0; RTC mean(d0,d3,d6,d10)",
        "limitations": [
            "Selection validation data, not an untouched final test set",
            "Offline imitation does not measure closed-loop task success",
            "RTC committed prefixes come from demonstrations; deployment prefix errors are not simulated",
            "No statistical significance claim after checkpoint search",
        ],
        "variants": {},
    }
    lines = [
        "# Held-out checkpoint selection",
        "",
        f"Validation: `{DATA.name}` ({episode_count} episodes).",
        "",
        "All reported results are offline imitation measurements, not robot success rates.",
        "",
    ]
    for variant in ("baseline", "rtc"):
        root = OUT / variant
        screen = [json.loads(p.read_text()) for p in (root / "screen").glob("*.json")]
        complete = {int(p.name) for p in checkpoints(variant)}
        if {r["step"] for r in screen} != complete:
            raise ValueError(f"Incomplete screening for {variant}")
        screen.sort(key=lambda r: r["primary_joint_nmse"])
        expected = {r["step"] for r in screen[:5]}
        dense = [json.loads(p.read_text()) for p in (root / "dense").glob("*.json")]
        if {r["step"] for r in dense} != expected:
            raise ValueError(f"Dense results do not match top five screening candidates: {variant}")
        dense.sort(key=lambda r: r["primary_joint_nmse"])
        episode_scores = {}
        for row in dense:
            if row["samples"] != episode_count * 64 or row["seeds"] != [42, 43, 44]:
                raise ValueError("Dense evaluation contract mismatch")
            with np.load(root / "dense" / f"{row['step']}.npz") as arr:
                values = arr["episode_values"]
                if values.shape[:3] != (3, len(row["delays"]), episode_count):
                    raise ValueError("Per-episode metric shape mismatch")
                per_episode = values[..., 0].mean(axis=(0, 1))
                np.testing.assert_allclose(per_episode.mean(), row["primary_joint_nmse"], rtol=1e-12)
                episode_scores[row["step"]] = per_episode
                means = per_episode[bootstrap].mean(axis=1)
                row["episode_bootstrap_ci95"] = np.quantile(means, [0.025, 0.975]).tolist()
        best, runner = dense[:2]
        difference = episode_scores[runner["step"]] - episode_scores[best["step"]]
        diff_ci = np.quantile(difference[bootstrap].mean(axis=1), [0.025, 0.975]).tolist()
        result = {
            "best_step": best["step"],
            "checkpoint": best["checkpoint"],
            "primary_joint_nmse": best["primary_joint_nmse"],
            "episode_bootstrap_ci95": best["episode_bootstrap_ci95"],
            "runner_up_step": runner["step"],
            "runner_minus_best_ci95": diff_ci,
            "near_tie": diff_ci[0] <= 0,
            "screened_checkpoints": len(screen),
            "dense_candidates": dense,
            "by_delay": best["by_delay"],
        }
        selection["variants"][variant] = result
        lines += [
            f"## {variant}",
            "",
            f"Best observed dense score: step **{best['step']}**.",
            f"Checkpoint: `{best['checkpoint']}`.",
            f"Screened {len(screen)} checkpoints; reevaluated five with 64 anchors/episode and three seeds.",
            "",
            "| Step | Primary normalized joint MSE | d0 normalized joint MSE |",
            "|---:|---:|---:|",
        ]
        lines += [f"| {r['step']} | {r['primary_joint_nmse']:.8g} | {r['d0_joint_nmse']:.8g} |" for r in dense]
        lines += [
            "",
            f"Episode bootstrap 95% CI: {best['episode_bootstrap_ci95']}.",
            f"Runner-up minus best paired CI: {diff_ci}; near tie: {result['near_tie']}.",
            "",
        ]
    lines += [
        "## Interpretation",
        "",
        "The two variants use different primary selection criteria. Compare their d0 scores only under the common d0 condition.",
        "Inspect separate gripper errors/recalls before robot deployment; the selection metric ranks six-joint prediction accuracy.",
        "Demonstration prefixes make RTC scores conditional imitation measurements. Validate shortlisted models on the robot before declaring a deployment winner.",
    ]
    atomic_json(OUT / "selection.json", selection)
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                v: {k: r[k] for k in ("best_step", "primary_joint_nmse", "near_tie")}
                for v, r in selection["variants"].items()
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "summarize"))
    parser.add_argument("--variant", choices=("baseline", "rtc"), default="baseline")
    parser.add_argument("--stage", choices=("pilot", "screen", "dense"), default="pilot")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_cache()
    elif args.command == "summarize":
        summarize()
    else:
        run(args)


if __name__ == "__main__":
    main()

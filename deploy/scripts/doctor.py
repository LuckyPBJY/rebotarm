import argparse
import copy
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile


def flatten(data):
    import numpy as np

    out = {k: np.asarray(v) for k, v in data.items() if not isinstance(v, dict)}
    for key in ("image", "image_mask"):
        out.update({f"{key}__{k}": np.asarray(v) for k, v in data[key].items()})
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Portable environment, transform and optional CUDA checks"
    )
    parser.add_argument(
        "--cpu", action="store_true", help="No GPU or model-weight allocation"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.cpu:
        os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    import openpi
    import openpi_client
    from openpi import transforms
    from runtime_policy import ROOT, load_contract, make_transforms, sample_observation

    assert platform.machine() == "x86_64"
    assert Path(sys.prefix).resolve() == (ROOT / "runtime/venv").resolve()
    assert torch.version.cuda is None, (
        "This JAX deployment intentionally uses CPU PyTorch"
    )
    _, _, spec, model, _, stats = load_contract("rtc")
    load_contract("baseline")
    inputs, outputs = make_transforms(spec, model, stats)
    actual = flatten(transforms.compose(inputs)(copy.deepcopy(sample_observation())))
    with np.load(ROOT / "assets/reference_preprocessed.npz") as reference:
        assert set(actual) == set(reference.files)
        for key in actual:
            if key.startswith("image__"):
                np.testing.assert_allclose(actual[key], reference[key], rtol=0, atol=1)
            else:
                np.testing.assert_array_equal(actual[key], reference[key])
    with np.load(ROOT / "assets/reference_postprocessed.npz") as reference:
        result = transforms.compose(outputs)(
            {
                "state": reference["state"].copy(),
                "actions": reference["normalized_actions"].copy(),
            }
        )
        np.testing.assert_allclose(
            result["actions"], reference["physical_actions"], rtol=1e-7, atol=1e-7
        )
    nvcc = ROOT / "runtime/venv/lib/python3.11/site-packages/nvidia/cuda_nvcc/bin/ptxas"
    with tempfile.TemporaryDirectory(prefix="fruit_sm120_") as d:
        source = Path(d) / "test.ptx"
        source.write_text(
            ".version 8.7\n.target sm_120\n.address_size 64\n.visible .entry test() { ret; }\n"
        )
        subprocess.run(
            [str(nvcc), "-arch=sm_120", str(source), "-o", str(Path(d) / "test.cubin")],
            check=True,
            capture_output=True,
        )
    report = {
        "python": sys.version,
        "prefix": sys.prefix,
        "machine": platform.machine(),
        "libc": platform.libc_ver(),
        "openpi_path": openpi.__file__,
        "client_path": openpi_client.__file__,
        "versions": {
            n: metadata.version(n)
            for n in [
                "jax",
                "jaxlib",
                "jax-cuda12-plugin",
                "flax",
                "orbax-checkpoint",
                "torch",
                "torchvision",
                "nvidia-cuda-runtime-cu12",
                "nvidia-cudnn-cu12",
            ]
        },
        "torch_cuda": torch.version.cuda,
        "torch_cpu_is_intentional": True,
        "input_transform_matches_training_reference": True,
        "absolute_joint_output_transform_matches_reference": True,
        "sm120_ptx_assembly": "passed",
        "mode": "cpu" if args.cpu else "gpu",
        "target_hardware": "RTX5080",
        "target_hardware_tested": False,
    }
    if not args.cpu:
        assert jax.default_backend() == "gpu" and jax.device_count() == 1
        device = jax.devices()[0]
        array = jnp.ones((256, 256), dtype=jnp.bfloat16)
        out = jax.jit(lambda x: x @ x)(array).block_until_ready()
        np.testing.assert_allclose(np.asarray(out, dtype=np.float32), 256)
        nv = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,compute_cap",
                "--format=csv,noheader",
            ],
            text=True,
        )
        report.update(
            device=str(device),
            device_kind=device.device_kind,
            nvidia_smi=nv.strip(),
            device_memory=device.memory_stats(),
            cuda_bfloat16_jit="passed",
            target_hardware_tested="5080" in device.device_kind,
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

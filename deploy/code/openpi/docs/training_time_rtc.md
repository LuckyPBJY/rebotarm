# π0.5 Training-time RTC

This branch adds JAX training-time action-prefix conditioning and a robot-independent
inference/client interface. It reuses the existing Python environment and local
`pi05_base` weights. No OpenArm configuration, robot SDK, or training dataset is selected.

The method follows [Training-Time Action Conditioning](https://arxiv.org/abs/2512.05964).
The [official Kinetix code](https://github.com/Physical-Intelligence/real-time-chunking-kinetix)
and [LeRobot implementation](https://github.com/huggingface/lerobot/blob/main/docs/source/rtc.mdx)
are algorithm references. This implementation is written against official OpenPI
`215abfb`; it does not reproduce either project's full training recipe or results.

## Configuration and data contract

Copy `examples/rtc/robot.example.json` to a new robot configuration. Its dimensions,
camera keys, control frequency and prompt are **illustrative**. They are not a
configuration for the user's future robot. Change these when the robot is known:

- `state_dim`, `action_dim`: real dimensions, each at most 32.
- `cameras`: map up to three model slots to literal keys in the observation/dataset.
  Missing views are zero-filled and masked. Images are RGB uint8 HWC or float
  [0,1] CHW/HWC.
- `delta_state_indices`: one entry per action dimension. An integer selects the
  state dimension to subtract from every action in the chunk; `null` leaves that
  dimension absolute (or in its original velocity representation). State and
  action dimensions can differ. This is not a difference between adjacent actions.
- `control_hz`: controller action playback rate, not camera frame rate.
- `default_prompt`: use a fixed instruction, or `null` to use LeRobot task prompts.

The current dataset adapter targets the **existing environment's LeRobot v2 API**.
Use an existing local repo id under `HF_LEROBOT_HOME` with state, action, cameras,
tasks and episode metadata. The loader queries an action horizon at the dataset's
FPS and expects `<action_key>_is_pad` from LeRobot. The controller frequency must
match the dataset sampling frequency; resample data first if necessary. Each
sample's first action must be valid and padding must be a suffix. The data adapter
can be extended when the user's dataset format is supplied.

Use a training-only dataset view for stats and training. These commands do not
create an independent train/validation split. Real held-out evaluation is a later
data-dependent step.

## Commands

Run from `~/zhaohao/pro/rebot/openpi`. The wrapper sets the new source paths while
using `../openarm/openpi/.venv`; do not install into or change that shared environment.

```bash
# Configuration check: no dataset or weights are loaded.
../run_openpi.sh scripts/rtc.py check --robot examples/rtc/robot.example.json

# Once the actual robot spec and existing local training data are supplied:
../run_openpi.sh scripts/rtc.py stats --robot /path/to/robot.json \
  --repo-id local/my_training_data

# Short run first. Keep the same horizon/max-delay/LoRA settings for serving.
../run_openpi.sh scripts/rtc.py train --robot /path/to/robot.json \
  --repo-id local/my_training_data --exp-name smoke --steps 20 \
  --batch-size 2 --max-delay 10 --horizon 50 --lora

# Formal training: choose batch size/FSDP devices for the available GPUs.
../run_openpi.sh scripts/rtc.py train --robot /path/to/robot.json \
  --repo-id local/my_training_data --exp-name run1 --steps 30000 \
  --batch-size 8 --max-delay 10 --horizon 50 --lora

# Resume the same configuration with the same command plus --resume.
# Local RTC checkpoint is required for serving; base weights are initialization only.
../run_openpi.sh scripts/rtc.py serve --robot /path/to/robot.json \
  --checkpoint checkpoints/pi05_rtc_ROBOT/run1/STEP \
  --max-delay 10 --horizon 50 --lora --port 8000

# CPU synthetic tests, independent of real data/checkpoints.
bash scripts/test_rtc.sh
```

`--base-params` defaults to the cached local `pi05_base/params`. Full fine-tuning is
the default; `--lora` uses upstream OpenPI's VLM and action-expert LoRA variants and
freeze filter. Keep that flag for stats/train/serve when applicable. EMA and W&B
are disabled by this entry point. This implementation has no PyTorch RTC path;
the model loader rejects RTC configurations with PyTorch checkpoints.

## Training objective

`rtc_max_delay=M` means **inclusive** support `d=0..M`, sampled independently and
uniformly per example. The delay is capped at `valid_length-1` near episode ends,
so there is always a supervised target. `M` must be smaller than the horizon.
OpenPI uses `t=1` for noise and `t=0` for clean actions:

1. The first `d` ground-truth actions are clean and have token time zero.
2. Postfix actions use the original Beta-distributed OpenPI timestep/noise path.
3. Loss excludes committed prefix, episode-end padding and padded action dimensions.
4. The global mean is mean squared flow error per valid real action element. This
   differs in scale from implementations that sum over action dimensions.

Adaptive RMSNorm accepts either a per-sample or per-action condition without
adding parameters. Base checkpoint parameter names and shapes are retained.
`rtc_max_delay=0` keeps the original scalar-time loss path. RTC evaluation still
uses RTC conditioning when `train=False`; that flag controls image augmentation.

Every RTC checkpoint writes `assets/rtc.json`, recording the model and robot
contract and normalization file hashes. Serving rejects absent or mismatching
contracts, including attempts to load RTC weights under a vanilla configuration.

## Inference protocol and action coordinates

Plain `policy.infer(observation)` generates an initial chunk. A subsequent request
adds an `rtc` key; other observation keys follow the robot JSON:

```python
request = {
    **observation,
    "rtc": {
        "delay": d,
        "prefix": committed_commands,  # [d, real_action_dim], finite float32
    },
}
reply = policy.infer(request)
actions = reply["actions"]  # [horizon, real_action_dim]
```

`prefix` uses the same physical command representation as policy output: absolute
targets for delta-configured dimensions; original values for other dimensions.
It is **not** an old chunk's normalized/delta tensor. The server subtracts the
**new** observation state according to the robot mapping, uses training quantile
normalization and pads to model width. At every denoising step it freezes that
prefix with token time zero. After output transforms it restores committed
physical commands exactly. The complete chunk includes the already committed
prefix; a client must not replay it from its beginning.

## Asynchronous client and deadlines

`openpi_client.rtc.ActionQueue` and `AsyncRTCClient` are independent of hardware.
Use an in-process policy or OpenPI's websocket client as the transport:

```python
from openpi_client.rtc import ActionQueue, AsyncRTCClient

queue = ActionQueue(horizon=50, action_dim=REAL_ACTION_DIM, max_delay=10)
with AsyncRTCClient(policy, queue) as rtc:
    rtc.bootstrap(initial_observation)  # synchronous, before starting playback
    # The robot integration supplies timestamped observations and the control loop:
    # rtc.request(observation, observation_step=queue.step, delay=10)
    # action = queue.pop()            # one call per controller step
    # accepted = rtc.poll()           # None pending, True merged, False late/stale
```

The hardware adapter must acquire observations and stamp them in the same absolute
controller-step clock as the queue. If the step has advanced before submission,
`request` rejects the stale observation. Only one request may be outstanding.
Choose the request threshold so at least `delay` old actions remain. Choose delay
from measured end-to-end latency and controller frequency, including communication
and preprocessing, and train with sufficient support. A prefix length of 10 at
20 Hz covers 0.5 s. These example values are not tuned to the future robot.

Playback continues while inference runs. An early result preserves all committed
commands through `request.start + delay`; a result arriving after that deadline
is discarded, rather than splicing predictions that did not condition on executed
actions. Duplicate or pre-reset results are discarded. `pop` raises on underrun;
the hardware integration must stop playback and reinitialize rather than silently
replay stale commands. Transport exceptions propagate. The queue does not provide
a low-level robot stop controller. The upstream websocket transport's connection
and blocking-read behavior should be configured in the actual robot integration.

## Validation limits

The tests use synthetic inputs and a reduced vision encoder/vocabulary/Gemma to
exercise actual JAX loss, gradients, optimizer update, attention, adaptive RMSNorm,
JIT sampling, Orbax saving/restoration and policy prefix transforms. They also
check queue alignment, deadlines, duplicates and asynchronous execution.

Passing these checks does not establish full-size GPU memory/throughput, data
quality, real-robot task success or motion smoothness. Those require the actual
robot configuration, data, GPU smoke run and held-out/robot evaluation.

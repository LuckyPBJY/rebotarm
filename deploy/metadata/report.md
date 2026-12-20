# Held-out checkpoint selection

Validation: `session_20261112_213743` (19 episodes).

All reported results are offline imitation measurements, not robot success rates.

## baseline

Best observed dense score: step **130000**.
Checkpoint: `/data/user/hzhao688/zhaohao/pro/rebot/runs/fruit_20261111/checkpoints/pi05_fruit_joints/fruit_20261111_baseline/130000`.
Screened 122 checkpoints; reevaluated five with 64 anchors/episode and three seeds.

| Step | Primary normalized joint MSE | d0 normalized joint MSE |
|---:|---:|---:|
| 130000 | 0.041576546 | 0.041576546 |
| 32500 | 0.04172695 | 0.04172695 |
| 25000 | 0.041893672 | 0.041893672 |
| 12500 | 0.044228152 | 0.044228152 |
| 15000 | 0.045125909 | 0.045125909 |

Episode bootstrap 95% CI: [0.03603400470748076, 0.04730285517313426].
Runner-up minus best paired CI: [-0.0003520257236629942, 0.0006475184558559036]; near tie: True.

## rtc

Best observed dense score: step **15000**.
Checkpoint: `/data/user/hzhao688/zhaohao/pro/rebot/runs/fruit_20261111/checkpoints/pi05_fruit_joints/fruit_20261111_rtc/15000`.
Screened 121 checkpoints; reevaluated five with 64 anchors/episode and three seeds.

| Step | Primary normalized joint MSE | d0 normalized joint MSE |
|---:|---:|---:|
| 15000 | 0.032767672 | 0.046368023 |
| 25000 | 0.034214096 | 0.044004417 |
| 32500 | 0.034482571 | 0.043252336 |
| 10000 | 0.035234802 | 0.052036997 |
| 77500 | 0.035301118 | 0.042557353 |

Episode bootstrap 95% CI: [0.028635040265858867, 0.037260894981115004].
Runner-up minus best paired CI: [0.00012618169858093431, 0.0028138087324073896]; near tie: False.

## Interpretation

The two variants use different primary selection criteria. Compare their d0 scores only under the common d0 condition.
Inspect separate gripper errors/recalls before robot deployment; the selection metric ranks six-joint prediction accuracy.
Demonstration prefixes make RTC scores conditional imitation measurements. Validate shortlisted models on the robot before declaring a deployment winner.

## Common d0 condition and supplementary metrics

Joint MAE uses the original joint units. Gripper accuracy is the binary action metric.

| Variant | Selected step | d0 joint NMSE | d0 joint MAE | d0 gripper accuracy | d0 gripper balanced accuracy |
|---|---:|---:|---:|---:|---:|
| baseline | 130000 | 0.041576546 | 0.049662811 | 96.435% | 96.482% |
| rtc | 15000 | 0.046368023 | 0.054227738 | 95.973% | 95.910% |

RTC selection uses the mean across delays 0/3/6/10; baseline selection uses delay 0. The common-d0 table supplies the shared comparison condition. RTC prefixes are demonstration commands. Episode bootstrap intervals describe validation variability after candidate selection.

## Selected checkpoint aliases

- baseline: `/data/user/hzhao688/zhaohao/pro/rebot/runs/fruit_eval_20261112_213743/best_baseline`
- rtc: `/data/user/hzhao688/zhaohao/pro/rebot/runs/fruit_eval_20261112_213743/best_rtc`

Aliases point to existing checkpoints and do not copy or download model weights.

## Execution and provenance

Main Slurm jobs 828704 and 828705 both completed with exit code 0:0. The login allocation shells subsequently reported a trailing launcher-read error because the launcher had been edited while queued. All GPU stages and scores had already completed. The post-run fix exits within each parsed case branch and skips already completed jobs; five isolated orchestration checks passed. See `launcher_fix_manifest.json`. The executed launcher is preserved in `source/run_eval_fruit.sh`, with its fixed version in `source/run_eval_fruit.post_run_fixed.sh`. Evaluation/model source and data were unchanged during scoring.

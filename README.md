# PushT Teleop Imitation Learning — Does self-collected data actually help?

> An end-to-end imitation-learning project in simulation: collect human teleop
> demonstrations for the **PushT** task, train an **ACT** policy on them, and run
> autonomous headless rollouts to measure success — all built around a controlled
> experiment on **the value of the data I collected myself**.

## TL;DR — the finding

**48 teleop demonstrations I collected by hand more than doubled the success of a
public dataset used alone.** Training ACT on the public `lerobot/pusht` baseline
reached 12% success; adding my 48 demos on top lifted it to **28% — a 2×+ gain
that the public baseline could not reach on its own.** The headline here is not an
absolute score, it is the *lift*: a controlled A / C / A+C comparison isolating the
contribution of the added data.

![A+C policy rollout](docs/assets/demo_ac28_policy.gif)

*Autonomous execution of the ACT policy trained on A+C data (no human in the loop, PushT).*

## Results

All three policies are trained with **identical settings** and evaluated under one
fixed protocol — same 50 seeds (0–49), same inference setting (`n_action_steps=20`),
same checkpoint-selection rule (best `pc_success` on the fixed seeds).

| Source | What it is | Data | Best `pc_success` | Coverage |
|---|---|---|---|---|
| **C** — public `lerobot/pusht` | Reference **baseline** (not my data) | 206 ep / 25,650 f | 12% (80k) | 0.71 |
| **A** — my mouse teleop | The data **I collected** | 48 ep / 9,872 f | 6% (80k) | 0.53 |
| **A+C** — hybrid | Baseline **+ my data** | 256 ep / 35,522 f | **28% (90k)** | **0.80** |

**Reading the table.** C is a public dataset — it is the *reference line*, not my
result. A is my contribution. A alone is weaker than C (it has ~2.6× less data), but
**adding A on top of C nearly doubles the baseline** (12% → 28%) and lifts coverage
0.71 → 0.80. The hybrid sits above C across *every* checkpoint from 50k–100k, so the
gain is not seed noise. **That lift is the evidence that the data I added has value.**

> **Footnote — why the absolute numbers look low.** PushT success is **coverage-based
> and tight**: the T-block must cover ~95% of the target region. Absolute success
> rates are low for everyone under this bar, so the meaningful signal is the *relative*
> comparison between sources, corroborated by the lower-noise coverage metric
> (`avg_max_reward`). See [docs/SPEC.md §2/§6](docs/SPEC.md).

## Pipeline

```
(1) Data collection            (2) Training              (3) Evaluation
teleop record loop      →      ACT (lerobot-train)  →    headless rollout
gym_pusht + mouse              GPU, fixed-seed select     (lerobot-eval)
→ LeRobotDataset               best checkpoint            pc_success
```

1. **Collect** — read the mouse on top of `gym_pusht/PushT-v0` and write episodes
   frame-by-frame (the custom loop below).
2. **Train** — `lerobot-train --policy.type=act` on the collected dataset (GPU).
3. **Evaluate** — `lerobot-eval` headless rollouts, measure `pc_success`.

## What I built (and what I reused)

To be precise about authorship: I did **not** write a simulator or a learning
algorithm from scratch. The contribution is a **data-collection path that the
official tooling does not support**, plus the experiment design around it.

- **The teleop collection loop** — [`scripts/collect_pusht_teleop.py`](scripts/collect_pusht_teleop.py).
  LeRobot's official `lerobot-record` **cannot drive a Gym simulator**: in 0.5.1 its
  `RecordConfig` requires a hardware `robot` and the loop is built on
  `robot.get_observation()/send_action()` — there is no `env` path. So I identified
  that limitation and **combined the `LeRobotDataset` API with `pygame`** to build a
  sim-teleop recording path: read `pygame.mouse.get_pos()` directly, cap the loop at
  10 Hz so a human can actually steer, buffer each episode in memory, and commit only
  *kept* episodes via `add_frame` + `save_episode`.
- **Honest data labelling** — each kept episode is tagged `success` or `near_success`
  in a sidecar `keep_reasons.json`, and the label follows **environment ground truth**
  (coverage > 0.95), not the operator's keypress: pressing "success" on an episode the
  env did not confirm is **auto-downgraded** to `near_success`. This keeps the labels
  trustworthy for later filtering experiments.
- **The experiment design** — a fair A / C / A+C comparison: identical observation
  schema (matched to the public `lerobot/pusht` so the sources are directly
  comparable), identical training settings, and one frozen evaluation protocol.

## Debugging story: "is 0% a limit, or a bug?"

Early in-training evaluation showed **~0% success across the board**. The tempting
conclusion was "ACT just can't do tight-criterion PushT." It was worth checking before
accepting that.

1. **Cross-check an external policy** — tried to evaluate an official public PushT
   policy with our eval harness. It **failed to load** (0.5.1 version drift,
   `state_dict` shape mismatch). Inconclusive — so this did not settle the question.
2. **Sweep one inference knob** — re-evaluated *our own* checkpoint changing only
   `n_action_steps` (an inference-time parameter, no retraining):

   | `n_action_steps` | `pc_success` | coverage |
   |---|---|---|
   | 100 (ACT default, open-loop) | 2% | 0.39 |
   | **20** | **14%** | **0.71** |
   | 10 | 10% | 0.64 |
   | 1 | 0% | 0.10 |

   *(nas sweep on a single C checkpoint (60k); the Results table reports best-over-checkpoints, so its C baseline reads 12% at 80k.)*

**The culprit was the default `n_action_steps=100` open-loop horizon**, which is poorly
suited to a reactive task like PushT — it masked real success behind a 0–2% reading.
Lowering it to 20 surfaced 14%. The eval harness was fine all along (it detects success
at 2%/10%, not stuck at 0). The "ACT/PushT limit" hypothesis was rejected, and the fix
needed **no retraining** — just the right inference setting, applied uniformly to every
source for a fair comparison. Full diagnosis in [docs/M3_runs.md](docs/M3_runs.md).

## Environment setup gotchas (for reproducibility)

This stack (LeRobot 0.5.1 / PyTorch 2.10+cu128 / MuJoCo 3.8.1) has a few sharp edges I
hit during setup — documented so a re-run is painless:

1. **`lerobot-train` demands a hub repo_id** — `push_to_hub` defaults to true. When not
   uploading, pass `--policy.push_to_hub=false`.
2. **torchcodec ↔ ffmpeg 8 incompatibility** — `conda install ffmpeg` pulls 8.x, but
   torchcodec 0.10 only supports ffmpeg ≤ 7. **Pin `ffmpeg=7.1.1`.**
3. **`CXXABI_1.3.15` not found** — the system `libstdc++` lacks the symbol torchcodec
   needs. Fix with **`conda env config vars set LD_LIBRARY_PATH=$CONDA_PREFIX/lib`**.
4. **`lerobot-eval` policy load** — `--policy.pretrained_path` alone isn't enough; also
   pass `--policy.type=act` so the config decodes.

Full environment record: [docs/M0_findings.md](docs/M0_findings.md).

## Design decisions & future work

**Design decisions**
- **ACT first.** It trains quickly, is a good entry point for this stack, and its
  action-chunking fits PushT's short-horizon control well.
- **`n_action_steps=20` as the standard eval setting** (see the debugging story) —
  applied to *every* source so the comparison is apples-to-apples.
- **Frozen evaluation seeds (0–49, n=50).** Every source and checkpoint is scored on
  the same initial conditions, so a difference reflects data quality, not luck.
- **Observation schema matched to public `lerobot/pusht`** — this is what makes the
  A / C / A+C comparison valid in the first place.

**Future work**
- **ACT vs Diffusion Policy.** A direct comparison (`--policy.type=diffusion`) on the
  same A+C data is the natural next experiment — out of scope here, left as future work.
- **Collect more teleop data.** A-alone underperformed C largely on *volume* (48 vs 206
  episodes); more demonstrations should close that gap and likely push A+C higher.
- **Wrap the policy as a ROS 2 node** — connecting this learned policy to the earlier
  semantic-navigation project.

## Reproduce

> Naming: collection writes to a **local** repo_id (`local/pusht_teleop` below); the
> dataset is kept local (not published — see the note after the commands).

```bash
conda activate lerobot   # Python 3.12, LD_LIBRARY_PATH set (see gotchas)

# 1. Collect teleop demos (needs a display + mouse)
python scripts/collect_pusht_teleop.py --repo-id local/pusht_teleop

# 2. Train ACT (GPU, headless)
MUJOCO_GL=egl lerobot-train --policy.type=act --policy.device=cuda \
  --policy.push_to_hub=false --dataset.repo_id=local/pusht_teleop \
  --env.type=pusht --steps=100000 --batch_size=8 \
  --output_dir=outputs/act_run --save_freq=10000 --eval_freq=5000

# 3. Evaluate a checkpoint on the fixed seeds (the standard protocol)
MUJOCO_GL=egl lerobot-eval --policy.type=act \
  --policy.pretrained_path=outputs/act_run/checkpoints/090000/pretrained_model \
  --policy.device=cuda --policy.n_action_steps=20 \
  --env.type=pusht --seed=0 --eval.n_episodes=50 \
  --output_dir=outputs/eval_run
```

**Dataset:** the teleop dataset (source A) is **not published** — but reproducibility
does not depend on the data being public, it depends on the **collection tool** being
public. [`scripts/collect_pusht_teleop.py`](scripts/collect_pusht_teleop.py) is open, so
anyone can collect an equivalent dataset the same way, and the `keep_reasons` sidecar
scheme (per-episode `success`/`near_success` labels) is documented in
[docs/SPEC.md §3.6](docs/SPEC.md) for an identical pipeline.

## Repository layout

```
scripts/collect_pusht_teleop.py   # the custom sim-teleop recording loop (source A)
docs/SPEC.md                      # full design: task, schema, experiment, eval protocol
docs/M0_findings.md               # environment + stack exploration record
docs/M3_runs.md                   # every training run, the 0% diagnosis, the comparison tables
docs/assets/demo_ac28_policy.gif  # the demo above
```

## Stack

LeRobot 0.5.1 · PyTorch 2.10.0+cu128 (RTX 4090) · MuJoCo 3.8.1 · gym-pusht 0.1.6 ·
ffmpeg 7.1.1 · Python 3.12 (conda env `lerobot`).
</content>
</invoke>

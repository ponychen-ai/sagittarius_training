---
name: run-isaaclab
description: Run, play, train, smoke-test or screenshot the IsaacLab locomotion tasks in this checkout (Sagittarius centaur / Sagittarius-Lower, AnymalD and Go1 NP3O/ALARM). Use to roll out a checkpoint headless, check a reward/env-cfg change in the running sim, take screenshots of the robot, or do a short training run.
---

# run-isaaclab

IsaacLab 2.x (pip-installed Isaac Sim 5.1 in the `env_isaaclab` conda env) with the
user's custom NP3O/ALARM locomotion tasks, registered in
`source/isaaclab_tasks/.../locomotion/velocity/config/{anymal_d,go1}/__init__.py`.
The agent path is **`driver.py`**: a headless rollout that builds a task, runs a
checkpoint (or zero/random actions), saves PNG screenshots and prints one
`DRIVER_SUMMARY {json}` line. All paths are relative to the IsaacLab root
(`/home/wen/Downloads/fang/IsaacLab`).

## Prerequisites (already on this machine)

- NVIDIA GPU (RTX 3080 Ti, driver 580) and conda env `env_isaaclab` (py3.11, torch 2.7,
  isaacsim 5.1.0, `rsl-rl-lib` installed editable from `rsl_rl_parkour/`).
- `_isaac_sim` symlink does **not** exist and is not needed: `isaaclab.sh` uses `$CONDA_PREFIX/bin/python`.

Every shell (non-interactive shells need the `source` line):

```bash
cd /home/wen/Downloads/fang/IsaacLab
source ~/miniconda3/etc/profile.d/conda.sh && conda activate env_isaaclab
```

## Run (agent path): driver.py

Roll out the latest checkpoint of an experiment (about 20 s wall time, roughly 8 s of which is Kit startup):

```bash
PYTHONUNBUFFERED=1 ./isaaclab.sh -p .claude/skills/run-isaaclab/driver.py \
  --task Isaac-Velocity-Rough-Sagittarius-sym-NP3O-Play-v0 \
  --experiment sagittarius_sym_np3o --cmd 0.8 0 0 --steps 200 --shots 4 --headless \
  > /tmp/drv.log 2>&1; grep -E '^\[driver\]|DRIVER_SUMMARY|Traceback' /tmp/drv.log
```

Env-cfg smoke test with no checkpoint (robot just collapses under zero actions):

```bash
PYTHONUNBUFFERED=1 ./isaaclab.sh -p .claude/skills/run-isaaclab/driver.py \
  --task Isaac-Velocity-Rough-Sagittarius-Lower-NP3O-Play-v0 --policy zero \
  --steps 60 --shots 3 --out logs/driver/lower_zero --headless > /tmp/drv.log 2>&1
```

Flags: `--policy ckpt|zero|random`, `--experiment <logs/rsl_rl/ folder>` or
`--checkpoint <path/model_N.pt>`, `--mode student|teacher` (which NP3O encoder feeds the
actor), `--num_envs` (default 4), `--steps` (50 Hz), `--cmd VX VY WZ` (fixed command),
`--shots N` (evenly spaced, 0 = no camera/faster), `--camera follow|side|default`, `--seed` (default 42; same seed = identical summary), `--out DIR`.

Output:
- Screenshots: `logs/driver/<task>_<timestamp>/step_NNNNN.png` (1280x720). **Open them and look.**
- `DRIVER_SUMMARY`: `falls` (non-timeout terminations), `mean_vx/vy` vs `cmd`,
  `mean_step_reward`, and `rewards` = per-term weighted contribution per step (terms sum to
  `mean_step_reward`). Use it to check that a reward change does what you meant.
- Plain-rsl_rl agents (no `encoder_bundle`) fall back to `runner.get_inference_policy`; untested here.

Experiments with checkpoints (`ls logs/rsl_rl/`): `sagittarius_sym_np3o`, `sagittarius_lower_sym_np3o`,
`sagittarius_lower_np3o(_new)`, `sagittarius_np3o`, `anymal_d_alarm_np3o`, ...

## Train

Verified smoke run (2 iterations, 19 s); the user's real runs use `--num_envs 4096 --max_iterations 10000`:

```bash
PYTHONUNBUFFERED=1 ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Velocity-Rough-Sagittarius-sym-NP3O-v0 --agent rsl_rl_np3o_cfg_entry_point \
  --experiment_name _smoke_train --num_envs 64 --max_iterations 2 --headless --seed 1 > /tmp/train.log 2>&1
grep -E 'Learning iteration|Mean reward' /tmp/train.log
rm -rf logs/rsl_rl/_smoke_train   # don't leave smoke runs among the real experiments
```

## The user's own play script (play_alarm.py)

`scripts/reinforcement_learning/rsl_rl/play_alarm.py` is the user's viewer: gait stats every 2 s,
`--push`, `--side`, `--video`. Headless video (verified):

```bash
PYTHONUNBUFFERED=1 ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play_alarm.py \
  --task Isaac-Velocity-Rough-Sagittarius-sym-NP3O-Play-v0 --experiment sagittarius_sym_np3o \
  --num_envs 4 --cmd 0.8 0 0 --video --video_length 120 --headless > /tmp/play.log 2>&1
ffmpeg -loglevel error -y -sseof -1 -i logs/rsl_rl/sagittarius_sym_np3o/<run>/videos/play/rl-video-step-0.mp4 -frames:v 1 /tmp/frame.png
```

It writes `videos/play/` **inside the checkpoint run directory**. Delete it after an agent run, or use driver.py instead.
Human path: the same command without `--video --headless` opens a Kit window on `DISPLAY=:1` and loops forever. Close it with Ctrl-C. Not run headless by this skill.

## Test

```bash
PYTHONUNBUFFERED=1 ./isaaclab.sh -p -m pytest -q source/isaaclab/test/utils/test_configclass.py   # 37 passed, ~10 s
```

## Gotchas

- **Always set `PYTHONUNBUFFERED=1` when redirecting output.** Kit hard-exits on `app.close()`, so
  block-buffered stdout is lost. Without it, play_alarm's `[play] t=...` gait stats never reach the log
  even though the run exited 0.
- **The first rendered frames are pure black.** The RGB annotator is created lazily on the first
  `env.render()` and needs many frames. `sim.render()` warm-up does *not* help. driver.py calls
  `env.render()` 30x before the rollout. If you write your own capture, do the same.
- **A wrong checkpoint loads silently.** A `sagittarius_sym_np3o` (full centaur) checkpoint loads
  into the `...Sagittarius-Lower-...` task with no shape error and runs. Always pass `--experiment`
  that matches the task. play_alarm.py defaults to `--experiment sagittarius_np3o` whatever the `--task` is.
- **Agent-cfg `experiment_name` doesn't match the log folders.** The cfg says `sagittarius_np3o_sym`; the
  folder is `sagittarius_sym_np3o`, because training was launched with `--experiment_name`. Don't rely on the default.
- **`--camera side` on rough terrain usually shows terrain blocks, not the robot.** The low side
  eye ends up inside stairs/pits. Use the default `follow` camera on rough tasks.
- The ground looks black in follow shots on rough terrain. That's the terrain shading, not a render failure: check that the robot and the arrows (green = command, blue = actual) are visible.
- Isaac envs are unseeded by default (`Seed not set` warning): the same play command gave `falls` 0, then 1.
  driver.py seeds 42, so compare summaries at the same `--seed`.
- Lower-body USD logs many `Unresolved reference prim path ... Low_camera_optical_Link/visuals`
  warnings. They're harmless.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Log ends at `[play] 訓練結束時 beta = ...`, no stats, exit 0 | Add `PYTHONUNBUFFERED=1` |
| Screenshot PNG all black | Renderer not warmed up. Use driver.py (warms up 30 renders) |
| `FileNotFoundError: no logs/rsl_rl/<x>/<run>/model_*.pt` | Wrong/missing `--experiment`. `ls logs/rsl_rl/` |

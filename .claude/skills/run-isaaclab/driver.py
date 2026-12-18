"""Headless rollout driver for this IsaacLab checkout (agent tooling).

Builds a registered task, drives it with a trained policy (NP3O/ALARM encoder
policy or a plain rsl_rl policy) or with zero / random actions, saves PNG
screenshots from the viewer camera, and prints one machine-readable line:

    DRIVER_SUMMARY {"task": ..., "falls": ..., "mean_vx": ..., "rewards": {...}, ...}

Run from the IsaacLab root (paths are relative to it):

    PYTHONUNBUFFERED=1 ./isaaclab.sh -p .claude/skills/run-isaaclab/driver.py \
        --task Isaac-Velocity-Rough-Sagittarius-sym-NP3O-Play-v0 \
        --experiment sagittarius_sym_np3o --cmd 0.8 0 0 --steps 200 --shots 4 --headless
"""
import argparse
import glob
import json
import os
import re
import time

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser(description="Headless rollout + screenshots for IsaacLab tasks.")
p.add_argument("--task", required=True, help="gym id, e.g. Isaac-Velocity-Rough-Sagittarius-sym-NP3O-Play-v0")
p.add_argument("--agent", default="rsl_rl_np3o_cfg_entry_point", help="agent cfg entry point key")
p.add_argument("--policy", choices=["ckpt", "zero", "random"], default="ckpt",
               help="ckpt = load a model_*.pt; zero/random = no checkpoint needed (env-cfg smoke test)")
p.add_argument("--experiment", default=None, help="folder under logs/rsl_rl/ (latest run, highest model_N.pt)")
p.add_argument("--checkpoint", default=None, help="explicit model_*.pt path (overrides --experiment)")
p.add_argument("--mode", choices=["student", "teacher"], default="student", help="NP3O encoder to use")
p.add_argument("--num_envs", type=int, default=4)
p.add_argument("--steps", type=int, default=200, help="env steps (50 Hz for the locomotion tasks)")
p.add_argument("--cmd", type=float, nargs=3, default=None, metavar=("VX", "VY", "WZ"))
p.add_argument("--shots", type=int, default=4, help="screenshots evenly spaced over the run; 0 = none")
p.add_argument("--camera", choices=["follow", "side", "default"], default="follow")
p.add_argument("--seed", type=int, default=42, help="env seed (unseeded runs differ run to run)")
p.add_argument("--out", default=None, help="screenshot dir (default logs/driver/<task>_<time>/)")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
if args.shots > 0:
    args.enable_cameras = True

app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402


def latest_ckpt(experiment: str) -> str:
    runs = sorted(d for d in glob.glob(os.path.join("logs", "rsl_rl", experiment, "*")) if os.path.isdir(d))
    runs = [r for r in runs if glob.glob(os.path.join(r, "model_*.pt"))]
    if not runs:
        raise FileNotFoundError(f"no logs/rsl_rl/{experiment}/<run>/model_*.pt")
    models = glob.glob(os.path.join(runs[-1], "model_*.pt"))
    return max(models, key=lambda m: int(re.findall(r"model_(\d+)\.pt", m)[0]))


def main():
    env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    agent_cfg = load_cfg_from_registry(args.task, args.agent)
    try:
        import importlib.metadata as md

        from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, md.version("rsl-rl-lib"))
    except ImportError:
        pass
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.sim.device = args.device
    agent_cfg.device = args.device

    if args.cmd is not None and hasattr(env_cfg.commands, "base_velocity"):
        c = env_cfg.commands.base_velocity
        c.heading_command = False
        c.rel_standing_envs = 0.0
        c.resampling_time_range = (1.0e6, 1.0e6)
        c.ranges.lin_vel_x = (args.cmd[0],) * 2
        c.ranges.lin_vel_y = (args.cmd[1],) * 2
        c.ranges.ang_vel_z = (args.cmd[2],) * 2
    if args.camera != "default":
        env_cfg.viewer.origin_type = "asset_root"
        env_cfg.viewer.asset_name = "robot"
        env_cfg.viewer.env_index = 0
        env_cfg.viewer.eye = (0.3, 2.2, 0.35) if args.camera == "side" else (2.5, 2.5, 1.5)
        env_cfg.viewer.lookat = (0.3, 0.0, 0.25) if args.camera == "side" else (0.0, 0.0, 0.3)

    env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array" if args.shots > 0 else None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    device = env.unwrapped.device
    base = env.unwrapped

    # ---- policy ----
    ckpt = None
    if args.policy == "ckpt":
        from rsl_rl.runners import OnPolicyRunner
        ckpt = args.checkpoint or latest_ckpt(args.experiment or agent_cfg.experiment_name)
        ckpt = os.path.abspath(ckpt)
        print(f"[driver] checkpoint: {ckpt}", flush=True)
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(ckpt)
        alg = runner.alg
        bundle = getattr(alg, "encoder_bundle", None)
        if bundle is not None:  # NP3O / ALARM: actor input = policy obs + explicit + implicit latents
            alg.eval_mode()
            actor = alg.get_policy()
            bundle.eval()

            def act(obs, dones):
                if args.mode == "student":
                    bundle.student.reset(dones)
                    e, i = bundle.student(obs["history"])
                else:
                    priv = obs["privileged"]
                    i = bundle.teacher(priv)
                    e = torch.cat([priv[:, 0:3], priv[:, -1:]], dim=-1)
                o = obs.clone()
                o["policy"] = torch.cat([obs["policy"], e, i], dim=-1)
                return actor(o)
        else:
            inf = runner.get_inference_policy(device=device)

            def act(obs, dones):
                return inf(obs)
    elif args.policy == "zero":
        def act(obs, dones):
            return torch.zeros(env.num_envs, env.num_actions, device=device)
    else:
        def act(obs, dones):
            return 2 * torch.rand(env.num_envs, env.num_actions, device=device) - 1

    out = args.out or os.path.join("logs", "driver", f"{args.task}_{time.strftime('%Y%m%d-%H%M%S')}")
    if args.shots > 0:
        os.makedirs(out, exist_ok=True)
    shot_at = set(np.linspace(1, args.steps, args.shots, dtype=int).tolist()) if args.shots > 0 else set()
    if args.shots > 0:  # RTX returns black frames until it has rendered a few dozen times (no physics step here)
        for _ in range(30):
            base.render()  # first call creates the RGB annotator; it needs several frames

    rm = base.reward_manager
    rew_sum = torch.zeros(len(rm.active_terms), device=device)
    obs = env.get_observations().to(device)
    dones = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
    falls, vx, vy, ret, shots = 0, 0.0, 0.0, 0.0, []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        if not app.is_running():
            break
        with torch.inference_mode():
            actions = act(obs, dones)
            obs, rew, dones, extras = env.step(actions)
            obs, dones = obs.to(device), dones.to(device).bool()
        timeouts = extras.get("time_outs", torch.zeros_like(dones)).to(device).bool()
        falls += int((dones & ~timeouts).sum())
        ret += float(rew.mean())
        rew_sum += rm._step_reward.mean(0) * base.step_dt  # per-step weighted contribution
        v = base.scene["robot"].data.root_lin_vel_b[:, :2].mean(0)
        vx, vy = vx + float(v[0]), vy + float(v[1])
        if step % 100 == 0:
            print(f"[driver] step {step}/{args.steps}  vx={vx / step:+.2f}  falls={falls}", flush=True)
        if step in shot_at:
            frame = base.render()
            if frame is not None:
                path = os.path.join(out, f"step_{step:05d}.png")
                Image.fromarray(np.asarray(frame)[..., :3]).save(path)
                shots.append(path)
    n = max(step, 1)
    summary = {
        "task": args.task, "policy": args.policy, "checkpoint": ckpt, "mode": args.mode,
        "num_envs": env.num_envs, "steps": n, "sim_seconds": round(n * base.step_dt, 2),
        "wall_seconds": round(time.time() - t0, 1), "falls": falls,
        "cmd": args.cmd, "mean_vx": round(vx / n, 3), "mean_vy": round(vy / n, 3),
        "mean_step_reward": round(ret / n, 4),
        "rewards": {k: round(float(r) / n, 5) for k, r in zip(rm.active_terms, rew_sum)},
        "screenshots": shots,
    }
    print("DRIVER_SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()

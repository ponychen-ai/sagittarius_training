import argparse, glob, os, re
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Rough-Sagittarius-NP3O-Play-v0")
parser.add_argument("--agent", type=str, default="rsl_rl_np3o_cfg_entry_point")
parser.add_argument("--experiment", type=str, default="sagittarius_np3o")
parser.add_argument("--run", type=str, required=True)
parser.add_argument("--start", type=int, default=0)
parser.add_argument("--every", type=int, default=500)
parser.add_argument("--seconds", type=float, default=20.0)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--cmd", type=float, nargs=3, default=[0.5, 0.0, 0.0])
parser.add_argument("--stochastic", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner

def it_of(p):
    return int(re.findall(r"model_(\d+)\.pt", p)[0])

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
    env_cfg.sim.device = args.device
    agent_cfg.device = args.device
    env_cfg.seed = 42
    vx, vy, wz = args.cmd
    c = env_cfg.commands.base_velocity
    c.heading_command = False
    c.rel_standing_envs = 0.0
    c.resampling_time_range = (1.0e6, 1.0e6)
    c.ranges.lin_vel_x = (vx, vx); c.ranges.lin_vel_y = (vy, vy); c.ranges.ang_vel_z = (wz, wz)

    run_dir = os.path.join("logs", "rsl_rl", args.experiment, args.run)
    allp = glob.glob(os.path.join(run_dir, "model_*.pt"))
    ckpts = sorted({(it_of(p), p) for p in allp
                    if it_of(p) >= args.start and (it_of(p) - args.start) % args.every == 0}
                   | {max(((it_of(p), p) for p in allp))})
    print(f"RESULT 要測 {len(ckpts)} 個模型: {[it for it, _ in ckpts]}")

    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    device = agent_cfg.device
    n_steps = int(args.seconds / env.unwrapped.step_dt)
    robot = env.unwrapped.scene["robot"]
    sensor = env.unwrapped.scene["contact_forces"]
    fid, _ = sensor.find_bodies("F[LR]_foot_Link")

    print("RESULT   iter | 平均vx | 摔倒 | 每隻每分鐘摔倒 | 前腳著地% | beta")
    for it, path in ckpts:
        runner.load(path)
        alg = runner.alg
        alg.eval_mode()
        actor = alg.get_policy()
        bundle = alg.encoder_bundle
        bundle.eval()
        bundle.student._hidden = None
        with torch.inference_mode():
            obs, _ = env.reset()
        obs = obs.to(device)
        dones = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
        falls, vsum, fc = 0, 0.0, 0.0
        for _ in range(n_steps):
            with torch.inference_mode():
                bundle.student.reset(dones)
                e, i = bundle.student(obs["history"])
                a_obs = obs.clone()
                a_obs["policy"] = torch.cat([obs["policy"], e, i], dim=-1)
                actions = actor(a_obs, stochastic_output=args.stochastic)
                obs, _, dones, extras = env.step(actions)
                obs = obs.to(device); dones = dones.to(device).bool()
            to = extras.get("time_outs", torch.zeros_like(dones)).to(device).bool()
            falls += int((dones & ~to).sum())
            vsum += float(robot.data.root_lin_vel_b[:, 0].mean())
            fc += float((sensor.data.net_forces_w[:, fid].norm(dim=-1) > 5.0).float().mean())
        per_min = falls / args.num_envs / (args.seconds / 60.0)
        print(f"RESULT {it:6d} | {vsum / n_steps:+.2f}  | {falls:4d} | {per_min:13.2f}  | {fc / n_steps * 100:8.0f}  | {alg.beta:.2f}")
    env.close()

if __name__ == "__main__":
    main()
    app.close()

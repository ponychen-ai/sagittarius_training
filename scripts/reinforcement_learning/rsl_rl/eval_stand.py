"""站好測試（TRAINING_SPEC.md 8-1 第 8 點）：確定性動作、平地、零命令、沒有雜訊與推力。

用法（repo 根目錄）：
  python scripts/reinforcement_learning/rsl_rl/eval_stand.py --headless --mass 8 --ckpt <model_a.pt> <model_b.pt>

流程：站 2 秒 → 記起點 → 量 15 秒。G2 一開始就有負載；G3 在第 4 秒放上去。機身用名目質量（不隨機化）。
輸出：每組 × 負載種類的 15 秒水平位移、最後 3 秒的平均 pitch / roll、跌倒或負載掉出的比例。
"""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", nargs="+", required=True)
parser.add_argument("--task", default="Isaac-Velocity-Rough-Sagittarius-LOAD-S1-v0")
parser.add_argument("--mass", type=float, default=8.0, help="負載質量 (kg)")
parser.add_argument("--num_envs", type=int, default=700)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

from importlib import metadata

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
from rsl_rl.runners import OnPolicyRunner

SETTLE, MEASURE, TAIL = 2.0, 15.0, 3.0


def make_env_cfg():
    """把訓練環境改成乾淨的站立測試。"""
    cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
    cfg.seed = 1
    cfg.episode_length_s = 60.0
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    for name in list(vars(cfg.curriculum)):
        setattr(cfg.curriculum, name, None)
    for name in ("policy", "height", "privileged"):
        getattr(cfg.observations, name).enable_corruption = False
    for name in ("base_external_force_torque", "push_robot", "add_base_mass", "base_com"):
        setattr(cfg.events, name, None)
    cfg.events.reset_base.params["velocity_range"] = {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
    cfg.commands.base_velocity.standing_prob_per_group = (1.0, 1.0, 1.0)
    load = cfg.commands.load
    load.mass_base = load.mass_max = args.mass
    load.mass_fraction = (1.0, 1.0)
    load.appear_time_range = (4.0, 4.0)
    load.group_ratios = (1.0, 3.0, 3.0)
    return cfg


def tilt_deg(robot):
    """由重力方向算 pitch（正 = 低頭）、roll（度）。"""
    g = robot.data.projected_gravity_b
    return torch.rad2deg(torch.stack([torch.atan2(g[:, 0], -g[:, 2]), torch.atan2(-g[:, 1], -g[:, 2])], -1))


def evaluate(env, actor, path):
    """跑一次站立測試並印出每組結果。"""
    uw = env.unwrapped
    robot, term = uw.scene["robot"], uw.command_manager.get_term("load")
    obs, _ = env.reset()
    actor.reset()
    dt = uw.step_dt
    failed = torch.zeros(uw.num_envs, dtype=torch.bool, device=uw.device)
    n0, n1, tail = round(SETTLE / dt), round((SETTLE + MEASURE) / dt), round(TAIL / dt)
    tilt = torch.zeros(uw.num_envs, 2, device=uw.device)
    for i in range(n1):
        if i == n0:
            start = robot.data.root_pos_w[:, :2].clone()
        with torch.no_grad():
            obs, _, dones, _ = env.step(actor(obs))  # 預設就是確定性輸出（平均值）
            actor.reset(dones)
        failed |= dones.bool()
        if i >= n1 - tail:
            tilt += tilt_deg(robot) / tail
    drift = (robot.data.root_pos_w[:, :2] - start).norm(dim=-1) * 100
    print(f"\nSTAND {path}  負載 {args.mass} kg", flush=True)
    for g, gname in enumerate(("G1 空籃", "G2 一開始", "G3 途中放")):
        for k, kname in enumerate(("固定箱", "滑動箱", "圓筒")):
            sel = (term.group == g) & ((term.load_type == k) if g else True)
            if g == 0 and k > 0:
                continue
            ok = sel & ~failed
            label = gname + ("" if g == 0 else " " + kname)
            line = f"STAND {label:14s} n={int(sel.sum()):3d} 失敗={failed[sel].float().mean() * 100:5.1f}%"
            if ok.any():
                d, t = drift[ok], tilt[ok]
                line += (
                    f" 位移 中位={d.median():5.1f} p95={d.quantile(0.95):5.1f} cm"
                    f" pitch={t[:, 0].mean():+5.2f}° roll={t[:, 1].mean():+5.2f}°"
                )
            print(line, flush=True)


env = gym.make(args.task, cfg=make_env_cfg())
agent_cfg = handle_deprecated_rsl_rl_cfg(
    load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point"), metadata.version("rsl-rl-lib")
)
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
for ckpt in args.ckpt:
    runner.load(ckpt)
    evaluate(env, runner.get_inference_policy("cuda:0"), ckpt)
os._exit(0)  # app.close() 有時會卡住不結束，一直占著顯示卡

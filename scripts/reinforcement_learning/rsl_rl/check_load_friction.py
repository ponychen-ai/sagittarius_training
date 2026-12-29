"""負載摩擦檢查（斜面實驗）：機身固定在空中、往前傾不同角度，看籃子裡的箱子會不會滑，反推實際的摩擦係數。

用法（repo 根目錄）：python scripts/reinforcement_learning/rsl_rl/check_load_friction.py --headless
箱子從籃子中間放下，0.5 秒後開始量。會滑 → 用加速度反推 μ = tanθ − a / (g cosθ)；不滑 → 只知道 μ > tanθ。
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Velocity-Rough-Sagittarius-LOAD-S1r83-v0")
parser.add_argument("--true_mu", action="store_true", help="修正後：籃子 μ = 0、負載設成 2μ（引擎取平均 → 剛好 μ）")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import math
import os

import gymnasium as gym
import torch

import isaaclab.terrains as terrain_gen
import isaaclab_tasks  # noqa: F401
from isaaclab.utils.math import quat_from_euler_xyz
from isaaclab_tasks.utils import parse_env_cfg

MU, DEG = (0.05, 0.2, 0.5, 1.0), (1, 2, 4, 6, 9, 14, 20, 25, 28, 31, 35, 40, 47)
COND = [(m, d) for m in MU for d in DEG]
cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=len(COND))
px = cfg.sim.physx
px.gpu_max_rigid_contact_count, px.gpu_max_rigid_patch_count = 2**19, 2**16
px.gpu_found_lost_pairs_capacity, px.gpu_found_lost_aggregate_pairs_capacity = 2**18, 2**19
px.gpu_total_aggregate_pairs_capacity = 2**18
gen = cfg.scene.terrain.terrain_generator
gen.sub_terrains, gen.num_rows, gen.num_cols, gen.curriculum = {"flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)}, 3, 3, False
cfg.scene.terrain.max_init_terrain_level = None
cfg.scene.robot.spawn.articulation_props.fix_root_link = True
for group in (cfg.curriculum, cfg.terminations):
    for name in list(vars(group)):
        setattr(group, name, None)
for name in ("base_external_force_torque", "push_robot"):
    setattr(cfg.events, name, None)
if args.true_mu:
    cfg.events.basket_material.params.update(static_friction_range=(0.0, 0.0), dynamic_friction_range=(0.0, 0.0))
c = cfg.commands.load
c.group_ratios, c.type_probs, c.pos_fraction, c.drop_height = (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), 0.0, 0.001
env = gym.make(args.task, cfg=cfg).unwrapped
load, robot = env.command_manager.get_term("load"), env.scene["robot"]
cond = torch.tensor(COND, device=env.device)
ids = torch.arange(env.num_envs, device=env.device)


def set_friction(i, _):
    mats = load.box.root_physx_view.get_material_properties()
    mats[i.cpu(), :, 0] = mats[i.cpu(), :, 1] = cond[i, 0].cpu()[:, None] * (2.0 if args.true_mu else load.cfg.friction_scale)
    load.box.root_physx_view.set_material_properties(mats, i.cpu())


load._set_friction = set_friction
env.reset()
z = torch.zeros(env.num_envs, device=env.device)
pose = robot.data.root_state_w[:, :7].clone()
pose[:, 2] = env.scene.env_origins[:, 2] + 1.5
pose[:, 3:] = quat_from_euler_xyz(z, torch.deg2rad(cond[:, 1]), z)  # 前傾 → 箱子往前滑
robot.write_root_pose_to_sim(pose)
robot.write_root_velocity_to_sim(torch.zeros(env.num_envs, 6, device=env.device))
env.sim.forward()
env.scene.update(0.0)
load._spawn_load(ids)
X, V = [], []
for _ in range(60):
    env.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device))
    _, v, _, p = load.load_state_b()
    X.append(p[:, 0].clone())
    V.append(v[:, 0].clone())
X, V = torch.stack(X), torch.stack(V)
print("FRICTION 實際傾角", torch.rad2deg(torch.asin(robot.data.projected_gravity_b[:len(DEG), 0])).round(decimals=1).tolist(), flush=True)
for k, m in enumerate(MU):
    out = []
    for j, d in enumerate(DEG):
        e = k * len(DEG) + j
        free = (X[:, e] - X[0, e] < 0.06) & (torch.arange(len(X), device=X.device) > 2)  # 還沒撞到前護欄
        n = int(free.sum())
        th = math.radians(d)
        a = float((V[2 + n, e] - V[3, e]) / ((n - 1) * env.step_dt)) if n > 2 else float("nan")
        slid = float(X[-1, e] - X[0, e]) * 100
        out.append(f"{d}°:{slid:.1f}cm" + (f"(μ≈{math.tan(th) - a / (9.81 * math.cos(th)):.2f})" if slid > 3 else ""))
    print(f"FRICTION 設定 μ={m}：" + " ".join(out), flush=True)
os._exit(0)

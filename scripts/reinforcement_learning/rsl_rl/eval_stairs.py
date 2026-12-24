"""上樓梯測試（確定性動作、無雜訊、無推力、空籃子）。

用法（repo 根目錄）：
  python scripts/reinforcement_learning/rsl_rl/eval_stairs.py --headless --ckpt <model.pt>

地形：訓練用的 pyramid_stairs_inv（從中間平台往外上樓，共 7 階、階深 30 cm），階高預設 20 cm。
每個「速度 × 方向」是一個條件，所有條件同時跑（各 --num_envs 個環境），各記一個成功率，再按助跑距離分成短 / 中 / 長：
  - 方向 = 命令和身體正前方的夾角（0 = 正面、正值 = 往左）。身體反向轉同樣角度，所以一律朝 +x 正對台階上樓。
  - 助跑 = 起點到第一階的距離，每個條件的環境平均分布在 0.6–2.0 m（第一階在平台中心前方 1.2 m）。
成功 = 爬升 >= 6 階；20 秒內沒到 = 卡住。
--dump：另存高度點、觀測與動作（stairs_check.npz），給 MuJoCo 端比對。
"""
import argparse
import math
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--task", default="Isaac-Velocity-Rough-Sagittarius-LOAD-S1-v0")
parser.add_argument("--speeds", type=float, nargs="+", default=[0.5, 1.0])
parser.add_argument("--angles", type=float, nargs="+", default=[0, 30, -30, 90, -90], help="命令方向（度），正 = 往左")
parser.add_argument("--runup", type=float, nargs=2, default=[0.6, 2.0], help="助跑距離範圍（m）")
parser.add_argument("--step_height", type=float, default=0.20)
parser.add_argument("--num_envs", type=int, default=32, help="每個條件的環境數")
parser.add_argument("--seconds", type=float, default=20.0)
parser.add_argument("--dump", action="store_true", help="另存 stairs_check.npz")
parser.add_argument("--out", default=".")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
CONDS = [(s, a) for s in args.speeds for a in args.angles]  # 所有條件同時跑

from importlib import metadata

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
from rsl_rl.runners import OnPolicyRunner


def make_env_cfg():
    cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs * len(CONDS))
    cfg.seed = 1
    cfg.episode_length_s = 1000.0
    # 和別的訓練共用顯示卡：把 PhysX 緩衝縮小（幾百個環境用不到訓練的大小）
    px = cfg.sim.physx
    px.gpu_max_rigid_contact_count = 2**20
    px.gpu_max_rigid_patch_count = 2**17
    px.gpu_found_lost_pairs_capacity = 2**19
    px.gpu_found_lost_aggregate_pairs_capacity = 2**20
    px.gpu_total_aggregate_pairs_capacity = 2**19
    # 地形：只有上樓梯、固定階高
    gen = cfg.scene.terrain.terrain_generator
    lo, hi = gen.sub_terrains["pyramid_stairs_inv"].step_height_range
    diff = (args.step_height - lo) / (hi - lo)
    gen.sub_terrains = {"pyramid_stairs_inv": gen.sub_terrains["pyramid_stairs_inv"]}
    gen.sub_terrains["pyramid_stairs_inv"].proportion = 1.0
    gen.num_rows, gen.num_cols, gen.curriculum = 4, 4, False
    gen.difficulty_range = (diff, diff)
    cfg.scene.terrain.max_init_terrain_level = None
    for name in list(vars(cfg.curriculum)):
        setattr(cfg.curriculum, name, None)
    for name in ("policy", "height", "privileged"):
        getattr(cfg.observations, name).enable_corruption = False
    for name in ("base_external_force_torque", "push_robot", "add_base_mass", "base_com"):
        setattr(cfg.events, name, None)
    cfg.events.physics_material.params.update(
        static_friction_range=(1.0, 1.0), dynamic_friction_range=(1.0, 1.0), restitution_range=(0.0, 0.0))
    cfg.events.reset_robot_joints.params["position_range"] = (-0.05, 0.05)
    cfg.events.reset_base.params["velocity_range"] = {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
    cfg.events.reset_base.params["pose_range"] = {k: (0.0, 0.0) for k in ("x", "y", "yaw")}
    c = cfg.commands.base_velocity
    c.standing_prob_per_group = (0.0, 0.0, 0.0)
    c.forward_only_prob = 0.0
    c.resampling_time_range = (1e6, 1e6)
    c.rel_heading_envs, c.heading_command, c.debug_vis = 1.0, True, False
    c.ranges.lin_vel_y, c.ranges.heading = (0.0, 0.0), (0.0, 0.0)
    cfg.commands.load.group_ratios = (1.0, 0.0, 0.0)  # 全部空籃子
    return cfg


FIRST_STEP_X = 1.2  # 平台會依階數縮成 2.4 m，第一階在中心前方 1.2 m


def evaluate(env, actor, rec):
    """所有「速度 × 方向」一起跑，印每個條件的成功率。rec 有給時，記錄每個條件第 0 個環境的觀測與動作。"""
    uw = env.unwrapped
    robot, org, n, k = uw.scene["robot"], uw.scene.env_origins, uw.num_envs, args.num_envs
    speed, ang = torch.tensor(CONDS, device=uw.device, dtype=torch.float).repeat_interleave(k, dim=0).T
    ang = torch.deg2rad(ang)
    env.reset()
    # 起點：助跑距離平均分布，身體轉 -ang
    runup = torch.linspace(*args.runup, k, device=uw.device).repeat(len(CONDS))
    pose = robot.data.root_state_w[:, :7].clone()
    pose[:, 0], pose[:, 1] = org[:, 0] + FIRST_STEP_X - runup, org[:, 1]
    pose[:, 3:] = 0.0
    pose[:, 3], pose[:, 6] = torch.cos(ang / 2), -torch.sin(ang / 2)
    robot.write_root_pose_to_sim(pose)
    # 命令（整場不重抽；轉向由 heading 控制，維持起始朝向）
    cmd = uw.command_manager.get_term("base_velocity")
    cmd.vel_command_b[:, 0], cmd.vel_command_b[:, 1] = speed * torch.cos(ang), speed * torch.sin(ang)
    cmd.heading_target[:] = -ang
    uw.sim.forward()
    uw.scene.update(0.0)
    uw.command_manager.compute(0.0)
    uw.scene["height_scanner"].update(0.02, force_recompute=True)
    obs = env.get_observations()
    actor.reset()

    up = torch.zeros(n, dtype=torch.bool, device=uw.device)
    fell = torch.zeros_like(up)
    xend, roll_sum, roll_n = (torch.zeros(n, device=uw.device) for _ in range(3))
    for i in range(round(args.seconds / uw.step_dt)):
        with torch.no_grad():
            act = actor(obs)
            if rec is not None and i < 500:
                for key, x in (("policy", obs["policy"]), ("height", obs["height"]), ("action", act)):
                    rec[key].append(x[::k].cpu().numpy())
            obs, _, dones, _ = env.step(act)
            actor.reset(dones)
        live = ~(up | fell)
        fell |= live & dones.bool()
        live &= ~dones.bool()
        p = robot.data.root_pos_w - org
        xend = torch.where(live, p[:, 0], xend)
        up |= live & (p[:, 2] - 0.5 >= 6 * args.step_height)
        flat = live & (p[:, 0] < FIRST_STEP_X - 0.6) & (i * uw.step_dt >= 0.5)  # 還完全在平地上
        g = robot.data.projected_gravity_b
        roll_sum += torch.rad2deg(torch.atan2(-g[:, 1], -g[:, 2])) * flat
        roll_n += flat
        if (up | fell).all():
            break
    for c, (v, a) in enumerate(CONDS):
        e = slice(c * k, (c + 1) * k)
        u, x = up[e], xend[e]
        bins = " ".join(f"{int(b.sum())}/{len(b)}" for b in torch.chunk(u, 3))
        stop = f"{x[~u].median():.2f} m" if (~u).any() else "-"
        print(f"STAIRS {v:.1f} m/s 方向 {a:+4.0f}°：成功 {int(u.sum())}/{k}（助跑短/中/長 {bins}）"
              f" 跌倒 {int(fell[e].sum())} 卡住 {int((~(up | fell))[e].sum())}"
              f" | 沒成功的停在 x = {stop}（第一階 {FIRST_STEP_X} m）"
              f" | 平地 roll {(roll_sum[e].sum() / roll_n[e].sum().clamp(min=1)):+.2f}°", flush=True)


def scan_check(env):
    """同姿勢高度點：機身離第一階 dist 公尺（第一階在 1.2 m）、高 z、朝向 yaw，另加一點傾斜。"""
    uw = env.unwrapped
    robot, org, sc = uw.scene["robot"], uw.scene.env_origins, uw.scene["height_scanner"]
    from isaaclab.utils.math import quat_from_euler_xyz
    out = {}
    env.reset()
    for k, (dist, z, yaw, pitch) in enumerate([(0.33, 0.5, 0.0, 0.0), (0.33, 0.5, 0.5, 0.0), (0.43, 0.5, 1.5708, 0.0), (0.03, 0.55, 0.0, -0.2)]):
        pose = torch.zeros(uw.num_envs, 7, device=uw.device)
        pose[:, :3] = org + torch.tensor([1.2 - dist, 0.0, z], device=uw.device)
        a = torch.full((uw.num_envs,), 1.0, device=uw.device)
        pose[:, 3:] = quat_from_euler_xyz(a * 0, a * pitch, a * yaw)
        robot.write_root_pose_to_sim(pose)
        uw.sim.forward()
        uw.scene.update(0.0)
        sc.update(0.02, force_recompute=True)
        obs = uw.observation_manager.compute_group("height")
        out[f"scan{k}"] = obs[0].cpu().numpy()
        out[f"pose{k}"] = np.array([dist, z, yaw, pitch])
        out[f"base_z{k}"] = float(sc.data.pos_w[0, 2] - org[0, 2])
        out[f"terrain{k}"] = (sc.data.ray_hits_w[0, :, 2] - org[0, 2]).cpu().numpy()
    return out


env = gym.make(args.task, cfg=make_env_cfg())
agent_cfg = handle_deprecated_rsl_rl_cfg(
    load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point"), metadata.version("rsl-rl-lib"))
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
runner.load(args.ckpt)
actor = runner.get_inference_policy("cuda:0")
rec = dict(policy=[], height=[], action=[]) if args.dump else None
evaluate(env, actor, rec)
if args.dump:
    # 每個條件的紀錄形狀：[時間, 條件, 維度]，條件順序見 conds
    data = {key: np.array(x) for key, x in rec.items()}
    data.update(scan_check(env), conds=np.array(CONDS))
    r = env.unwrapped.scene["robot"]
    data.update(joint_names=np.array(r.joint_names), stiffness=r.data.joint_stiffness[0].cpu().numpy(),
                damping=r.data.joint_damping[0].cpu().numpy(), limits=r.data.joint_pos_limits[0].cpu().numpy(),
                mass=float(r.data.default_mass[0].sum()))
    os.makedirs(args.out, exist_ok=True)
    np.savez(os.path.join(args.out, "stairs_check.npz"), **data)
    print("STAIRS saved", flush=True)
os._exit(0)

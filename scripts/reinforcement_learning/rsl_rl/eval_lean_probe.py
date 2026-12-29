"""診斷 B2 後仰：平地，給策略看的重力方向加偏差（讓它更仰 / 更前傾），看每一項得分和機身加速度的組成。只評估、不訓練。
用法：eval_lean_probe.py --headless --out x.npz --ckpts 名稱=model.pt ...   條件 = 速度 × 負載 × 觀測 pitch 偏差（度）"""
import argparse, os
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser()
parser.add_argument("--ckpts", nargs="+", required=True)
parser.add_argument("--task", default="Isaac-Velocity-Rough-Sagittarius-LOAD-B2-v0")
parser.add_argument("--speeds", type=float, nargs="+", default=[0.0, 0.5, 1.0])
parser.add_argument("--bias", type=float, nargs="+", default=[-4.0, -2.0, 0.0, 2.0, 4.0])
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--seconds", type=float, default=13.0)
parser.add_argument("--start", type=float, default=3.0, help="第幾秒開始算")
parser.add_argument("--where", choices=["flat", "train"], default="flat", help="train = 訓練用的地形，等級隨機")
parser.add_argument("--comp", type=float, default=0.0385, help="偏差會改變走路速度：每 1 度補多少 m/s，讓實際速度一樣（0 = 不補）")
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.terrain, args.true_mu = args.where, False
app = AppLauncher(args).app

from importlib import metadata

import gymnasium as gym
import numpy as np
import torch

import isaaclab.terrains as terrain_gen
import isaaclab_tasks  # noqa: F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.manager_based.locomotion.velocity.config.anymal_d import sagittarius_load_mdp as lmdp
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
from rsl_rl.runners import OnPolicyRunner

STEP_H, FIRST_STEP_X = 0.20, 1.2
# (種類, kg, 負載和籃子的摩擦)；0 kg = 空籃子
LOADS = [(lmdp.T_FIXED, 0, 1.0), (lmdp.T_FIXED, 8, 1.0), (lmdp.T_SLIDE, 8, 0.05), (lmdp.T_ROLL, 8, 0.2)]
CONDS = [(v, *ld, b) for v in args.speeds for ld in LOADS for b in args.bias]


def make_env_cfg():
    cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs * len(CONDS))
    cfg.seed = 1
    cfg.episode_length_s = 1000.0
    px = cfg.sim.physx
    px.gpu_max_rigid_contact_count, px.gpu_max_rigid_patch_count = 2**21, 2**18
    px.gpu_found_lost_pairs_capacity, px.gpu_found_lost_aggregate_pairs_capacity = 2**20, 2**21
    px.gpu_total_aggregate_pairs_capacity = 2**20
    gen = cfg.scene.terrain.terrain_generator
    if args.terrain == "train":
        pass
    elif args.terrain == "flat":
        gen.sub_terrains = {"flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)}
    else:
        name = "pyramid_stairs_inv" if args.terrain == "up" else "pyramid_stairs"
        sub = gen.sub_terrains[name]
        lo, hi = sub.step_height_range
        sub.proportion = 1.0
        gen.sub_terrains = {name: sub}
        gen.difficulty_range = ((STEP_H - lo) / (hi - lo),) * 2
    gen.num_rows, gen.num_cols, gen.curriculum = (10, 20, True) if args.terrain == "train" else (6, 6, False)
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
    c.standing_prob_per_group, c.forward_only_prob = (0.0, 0.0, 0.0), 0.0
    c.resampling_time_range = (1e6, 1e6)
    c.rel_heading_envs, c.heading_command, c.debug_vis = 1.0, True, False
    c.ranges.lin_vel_y, c.ranges.heading = (0.0, 0.0), (0.0, 0.0)
    if args.true_mu:
        cfg.events.basket_material.params.update(static_friction_range=(0.0, 0.0), dynamic_friction_range=(0.0, 0.0))
    ld = cfg.commands.load
    ld.mass_base, ld.mass_per_level, ld.mass_max, ld.mass_fraction = 0.0, 1.0, 10.0, (1.0, 1.0)  # 等級 = 公斤
    return cfg


def fix_loads(load, cond):
    """每個環境的負載種類、重量、摩擦固定成條件表上的值（原本是隨機抽）。"""
    ltype, kg, mu = cond[:, 1].long(), cond[:, 2], cond[:, 3]
    load.group[:], load.level[:] = (kg > 0).long(), kg.long()
    spawn = load._spawn_load

    def spawn_fixed(ids):
        load.load_type[ids] = ltype[ids]
        spawn(ids)

    def set_friction(ids, _):
        load.load_mu[ids] = mu[ids]
        for obj in (load.box, load.cyl):
            mats, i = obj.root_physx_view.get_material_properties(), ids.cpu()
            mats[i, :, 0] = mats[i, :, 1] = mu[ids].cpu()[:, None] * (2.0 if args.true_mu else load.cfg.friction_scale)
            mats[i, :, 2] = 0.0
            obj.root_physx_view.set_material_properties(mats, i)

    load._spawn_load, load._set_friction = spawn_fixed, set_friction


env = gym.make(args.task, cfg=make_env_cfg())
agent_cfg = handle_deprecated_rsl_rl_cfg(
    load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point"), metadata.version("rsl-rl-lib"))
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
uw = env.unwrapped
robot, org, dev = uw.scene["robot"], uw.scene.env_origins, uw.device
# 交錯分配：地形是照環境編號分段給的，條件若也分段，每個條件就只會落在一種地形
cid = torch.arange(uw.num_envs, device=dev) % len(CONDS)
cond = torch.tensor(CONDS, device=dev, dtype=torch.float)[cid]
load, vel = uw.command_manager.get_term("load"), uw.command_manager.get_term("base_velocity")
fix_loads(load, cond)
bias = torch.deg2rad(cond[:, 4])
N0 = round(args.start / uw.step_dt)
seen_dv = torch.where(cond[:, 0] > 0, -args.comp * cond[:, 4], 0.0)
save = dict(cid=cid.cpu().numpy(), tname=np.array(load.terrain_names), tid=load.env_terrain.cpu().numpy(), level=uw.scene.terrain.terrain_levels.cpu().numpy(), conds=np.array(CONDS), n=args.num_envs, terms=np.array(uw.reward_manager.active_terms))
for item in args.ckpts:
    name, path = item.split("=", 1)
    runner.load(path)
    actor = runner.get_inference_policy("cuda:0")
    torch.manual_seed(1)
    env.reset()
    vel.vel_command_b[:, 0], vel.vel_command_b[:, 1], vel.heading_target[:] = cond[:, 0], 0.0, 0.0
    uw.command_manager.compute(0.0)
    obs = env.get_observations()
    actor.reset()
    live = torch.ones(uw.num_envs, dtype=torch.bool, device=dev)
    acc, cnt, p0 = {}, torch.zeros(uw.num_envs, device=dev), None
    for i in range(round(args.seconds / uw.step_dt)):
        with torch.no_grad():
            o = obs.clone()
            g = o["policy"][:, 3:6].clone()
            o["policy"][:, 3] = g[:, 0] * bias.cos() + g[:, 2] * bias.sin()
            o["policy"][:, 6] += seen_dv
            o["policy"][:, 5] = g[:, 2] * bias.cos() - g[:, 0] * bias.sin()
            obs, _, dones, _ = env.step(actor(o))
            actor.reset(dones)
        live &= ~dones.bool()
        d = lmdp.base_pitch(uw) - lmdp.terrain_pitch(uw)  # 相對地形的後仰角
        ema = d.clone() if i == 0 else ema + (d - ema) * uw.step_dt / 1.0  # 1 秒低通
        if i < N0:
            continue
        pos = robot.data.root_pos_w - org
        if p0 is None:
            p0 = pos.clone()
        yq = lmdp.math_utils.yaw_quat(robot.data.root_quat_w)
        a = lmdp.math_utils.quat_apply_inverse(yq, robot.data.body_lin_acc_w[:, 0])  # 水平座標：前、左、上
        ab = lmdp.math_utils.quat_apply_inverse(robot.data.root_quat_w, robot.data.body_lin_acc_w[:, 0])
        _, vr, _, pk = load.load_state_b()
        th = lmdp.base_pitch(uw)
        now = dict(d=d, dabs=d.abs(), dsin2=torch.sin(d) ** 2, ema=ema, ema2=ema**2, pitch=th, pitch2=th**2, vx=robot.data.root_lin_vel_b[:, 0], axx=a[:, 0]**2, ayy=a[:, 1]**2, azz=a[:, 2]**2,
                   axz=a[:, 0] * a[:, 2], abx2=ab[:, 0]**2, aby2=ab[:, 1]**2, vrx2=vr[:, 0]**2, vry2=vr[:, 1]**2, vrz2=vr[:, 2]**2,
                   vrxz=vr[:, 0] * vr[:, 2], lx=pk[:, 0], ly=pk[:, 1], hit=load.guard_events_step.float(), h=pos[:, 2],
                   rew=uw.reward_manager._step_reward)
        w = live.float()
        cnt += w
        for q, x in now.items():
            acc[q] = acc.get(q, 0.0) + x * (w if x.dim() == 1 else w[:, None])
        acc.setdefault("disp", torch.zeros_like(pos))[live] = (pos - p0)[live]
        acc["q"] = robot.data.joint_pos.clone()
    for q, x in acc.items():
        if q not in ("disp", "q"):
            x = x / cnt.clamp(min=1).view(-1, *([1] * (x.dim() - 1)))
        save[f"{name}/{q}"] = x.cpu().numpy()
    save[f"{name}/live"] = live.cpu().numpy()
    print("LEAN", name, "跌倒", int((~live).sum()), "/", len(live), flush=True)
    np.savez_compressed(args.out, **save)
os._exit(0)

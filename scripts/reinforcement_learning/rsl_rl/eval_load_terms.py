"""開訓前的離線算分（1/2）：讓存檔在平地 / 上樓 / 下樓背著負載走，記下每步的得分和候選懲罰的原始值。算分用 score_load_terms.py。

用法（repo 根目錄；一次一種地形）：
  python scripts/reinforcement_learning/rsl_rl/eval_load_terms.py --headless --ckpt <model.pt> --terrain down --out <資料夾>

條件 = 速度 × 負載 × {走, 站}，全部同時跑，各 --num_envs 個環境；確定性動作、無雜訊、無推力。
「站」= 環境的命令不變（照樣用這個命令算分），但給策略看的命令改成 0，所以它會站著不動 → 得到「不走的話每秒幾分」。
地形：樓梯階高 20 cm、階深 30 cm（訓練用的 pyramid_stairs(_inv)）；走過 6 階就算完成。
輸出：<out>/terms_<terrain>.npz，每個陣列的形狀是 [時間, 環境(, 獎勵項)]。
"""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--terrain", choices=["flat", "up", "down"], required=True)
parser.add_argument("--task", default="Isaac-Velocity-Rough-Sagittarius-LOAD-S1r83-v0")
parser.add_argument("--speeds", type=float, nargs="+", default=[0.3, 0.5, 1.0])
parser.add_argument("--num_envs", type=int, default=24, help="每個條件的環境數")
parser.add_argument("--seconds", type=float, default=20.0)
parser.add_argument("--true_mu", action="store_true",
                    help="讓實際摩擦 = 條件表的 μ：籃子 μ = 0、負載設 2μ（引擎取兩者平均，見 check_load_friction.py）")
parser.add_argument("--out", default=".")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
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
LOADS = [(lmdp.T_FIXED, 0, 1.0), (lmdp.T_FIXED, 8, 1.0), (lmdp.T_SLIDE, 4, 0.05), (lmdp.T_SLIDE, 8, 0.05),
         (lmdp.T_SLIDE, 8, 0.2), (lmdp.T_ROLL, 8, 0.2)]
CONDS = [(v, *ld, stand) for v in args.speeds for ld in LOADS for stand in (0, 1)]


def make_env_cfg():
    cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs * len(CONDS))
    cfg.seed = 1
    cfg.episode_length_s = 1000.0
    px = cfg.sim.physx
    px.gpu_max_rigid_contact_count, px.gpu_max_rigid_patch_count = 2**21, 2**18
    px.gpu_found_lost_pairs_capacity, px.gpu_found_lost_aggregate_pairs_capacity = 2**20, 2**21
    px.gpu_total_aggregate_pairs_capacity = 2**20
    gen = cfg.scene.terrain.terrain_generator
    if args.terrain == "flat":
        gen.sub_terrains = {"flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)}
    else:
        name = "pyramid_stairs_inv" if args.terrain == "up" else "pyramid_stairs"
        sub = gen.sub_terrains[name]
        lo, hi = sub.step_height_range
        sub.proportion = 1.0
        gen.sub_terrains = {name: sub}
        gen.difficulty_range = ((STEP_H - lo) / (hi - lo),) * 2
    gen.num_rows, gen.num_cols, gen.curriculum = 6, 6, False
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
runner.load(args.ckpt)
actor = runner.get_inference_policy("cuda:0")

uw = env.unwrapped
robot, org, dev = uw.scene["robot"], uw.scene.env_origins, uw.device
cond = torch.tensor(CONDS, device=dev, dtype=torch.float).repeat_interleave(args.num_envs, dim=0)
stand = cond[:, 4] > 0
load, vel = uw.command_manager.get_term("load"), uw.command_manager.get_term("base_velocity")
fix_loads(load, cond)
torch.manual_seed(1)
env.reset()
vel.vel_command_b[:, 0], vel.vel_command_b[:, 1], vel.heading_target[:] = cond[:, 0], 0.0, 0.0
uw.command_manager.compute(0.0)
obs = env.get_observations()
actor.reset()

live, done, fell = torch.ones(uw.num_envs, dtype=torch.bool, device=dev), None, None
done, fell = torch.zeros_like(live), torch.zeros_like(live)
rec = {}
for i in range(round(args.seconds / uw.step_dt)):
    with torch.no_grad():
        o = obs.clone()
        o["policy"][stand, 6:9] = 0.0  # 觀測第 6–8 維 = 速度命令
        obs, _, dones, _ = env.step(actor(o))
        actor.reset(dones)
    fell |= live & dones.bool()
    live &= ~dones.bool()
    p = robot.data.root_pos_w - org
    now = dict(
        live=live, pos=p, rew=uw.reward_manager._step_reward, vx=robot.data.root_lin_vel_b[:, 0],
        pitch=lmdp.base_pitch(uw), slope=lmdp.terrain_pitch(uw), rel_v2=lmdp.load_rel_vel_l2(uw),
        acc2=lmdp.base_acc_xy_l2(uw), hit=load.guard_events_step, hit_w=load.guard_weighted_step,
    )
    for k, x in now.items():
        rec.setdefault(k, []).append(x.detach().cpu().numpy().copy())
    if args.terrain != "flat":
        z = (p[:, 2] - 0.5) * (1.0 if args.terrain == "up" else -1.0)
        finished = live & (z >= 6 * STEP_H - (0.0 if args.terrain == "up" else 0.1))
        done |= finished
        live &= ~finished
    if not live.any():
        break
os.makedirs(args.out, exist_ok=True)
np.savez_compressed(os.path.join(args.out, f"terms_{args.terrain}.npz"), conds=np.array(CONDS), n=args.num_envs,
                    terms=np.array(uw.reward_manager.active_terms), dt=uw.step_dt, done=done.cpu().numpy(),
                    fell=fell.cpu().numpy(), mu=load.load_mu.cpu().numpy(), mass=load.load_mass.cpu().numpy(),
                    **{k: np.array(v) for k, v in rec.items()})
print("TERMS saved", args.terrain, "走完", int(done[~stand].sum()), "/", int((~stand).sum()), "跌倒", int(fell.sum()), flush=True)
os._exit(0)

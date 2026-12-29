"""上樓梯測試（確定性動作、無雜訊、無推力、空籃子）。

用法（repo 根目錄）：
  python scripts/reinforcement_learning/rsl_rl/eval_stairs.py --headless --ckpt <model.pt>

地形：訓練用的 pyramid_stairs_inv（從中間平台往外上樓，共 7 階、階深 30 cm），階高預設 20 cm。
每個「速度 × 方向」是一個條件，所有條件同時跑（各 --num_envs 個環境），各記一個成功率，再按助跑距離分成短 / 中 / 長：
  - 方向 = 命令和身體正前方的夾角（0 = 正面、正值 = 往左）。身體反向轉同樣角度，所以一律朝 +x 正對台階上樓。
  - 助跑 = 起點到第一階的距離，每個條件的環境平均分布在 0.6–2.0 m（第一階在平台中心前方 1.2 m）。
成功 = 爬升 >= 6 階；20 秒內沒到 = 卡住。
--diag：另外印卡住時（第 10 秒以後）和爬樓梯時的每項獎勵、身體接觸、前腳關節（查「正面停住」用，見 diag_report）。
--trace：另存每一步的得分、機身 pitch、地形坡度、腳高（stairs_trace.npz），給 score_stairs.py 離線算分和畫圖。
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
parser.add_argument("--diag", action="store_true", help="另印每項獎勵、接觸、前腳關節")
parser.add_argument("--trace", action="store_true", help="另存 stairs_trace.npz")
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
from isaaclab.managers import SceneEntityCfg
from isaaclab_tasks.manager_based.locomotion.velocity.config.anymal_d import sagittarius_load_mdp as lmdp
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
    diag = Diag(uw) if args.diag else None
    trace = Trace(uw) if args.trace else None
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
        if diag:
            diag.add(i * uw.step_dt, live, p, up)
        if trace:
            trace.add(live, p, up)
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
    if diag:
        diag.report()
    if trace:
        trace.save(os.path.join(args.out, "stairs_trace.npz"))


class Diag:
    """把每一步分成三種情況累加（每個條件分開）：
    flat = 還在平地上走；climb = 已經上第一階、還在爬；stuck = 10 秒後還沒上第一階。"""

    PHASES = ("flat", "climb", "stuck")

    def __init__(self, uw):
        self.uw, self.rm, self.robot = uw, uw.reward_manager, uw.scene["robot"]
        self.sensor = uw.scene.sensors["contact_forces"]
        self.bodies = self.sensor.body_names
        self.fj = [self.robot.joint_names.index(j) for j in ("FL_HFE_joint", "FR_HFE_joint", "FL_KFE_joint", "FR_KFE_joint")]
        z = lambda k: torch.zeros(3, len(CONDS), k, device=uw.device)
        self.cnt, self.rew = z(1), z(len(self.rm.active_terms))
        self.con, self.fmax = z(len(self.bodies)), z(len(self.bodies))
        self.q, self.over, self.h = z(4), z(4), z(2)
        self.cond = torch.arange(len(CONDS), device=uw.device).repeat_interleave(args.num_envs)

    def add(self, t, live, p, up):
        front = p[:, 0] + 0.3  # 前腳大約的位置
        masks = (live & (t > 0.5) & (front < FIRST_STEP_X - 0.2) & (t < 10.0),
                 live & ~up & (p[:, 2] > 0.8),
                 live & (t >= 10.0) & (p[:, 0] < FIRST_STEP_X))
        f = self.sensor.data.net_forces_w.norm(dim=-1)
        q = self.robot.data.joint_pos[:, self.fj]
        lim = self.robot.data.soft_joint_pos_limits[:, self.fj]
        over = (lim[..., 0] - q).clamp(min=0) + (q - lim[..., 1]).clamp(min=0)
        g = self.robot.data.projected_gravity_b
        h = torch.stack([p[:, 2], torch.rad2deg(torch.atan2(g[:, 0], -g[:, 2]))], 1)
        for k, m in enumerate(masks):
            c = self.cond[m]
            self.cnt[k].index_add_(0, c, torch.ones(len(c), 1, device=c.device))
            for buf, x in ((self.rew, self.rm._step_reward), (self.con, (f > 1.0).float()), (self.q, torch.rad2deg(q)),
                           (self.over, over), (self.h, h)):
                buf[k].index_add_(0, c, x[m])
            self.fmax[k] = self.fmax[k].scatter_reduce(0, c[:, None].expand(-1, f.shape[1]), f[m], "amax")

    def report(self):
        """獎勵的單位：每秒幾分（已乘權重；追蹤線速度滿分 = 1.0 / 秒）"""
        for c, (v, a) in enumerate(CONDS):
            for k, name in enumerate(self.PHASES):
                n = self.cnt[k, c, 0].item()
                if n < 50:
                    continue
                r = (self.rew[k, c] / n).tolist()
                print(f"DIAG {v:.1f} m/s {a:+.0f}° {name}（{n * self.uw.step_dt:.0f} 秒）：總分 {sum(r):+.3f} | " +
                      " ".join(f"{t}={x:+.4f}" for t, x in zip(self.rm.active_terms, r) if abs(x) > 5e-5), flush=True)
                con, fm = (self.con[k, c] / n).tolist(), self.fmax[k, c].tolist()
                print("     接觸 " + " ".join(f"{b}={100 * x:.1f}%/{y:.0f}N" for b, x, y in zip(self.bodies, con, fm) if y > 1.0), flush=True)
                print("     前腳 FL_HFE FR_HFE FL_KFE FR_KFE 平均角度 " + " ".join(f"{x:+.0f}" for x in (self.q[k, c] / n).tolist()) +
                      " | 超出軟限位 rad " + " ".join(f"{x:.4f}" for x in (self.over[k, c] / n).tolist()) +
                      f" | 機身 z {self.h[k, c, 0] / n:.3f} pitch {self.h[k, c, 1] / n:+.1f}", flush=True)


class Trace:
    """每一步記下離線算分要用的量，形狀 [時間, 環境, …]；環境順序 = 條件 × 每個條件的環境。"""

    def __init__(self, uw):
        self.uw, self.robot, self.rm = uw, uw.scene["robot"], uw.reward_manager
        self.feet = SceneEntityCfg("robot", body_names=[f"{leg}_foot_Link" for leg in ("FL", "FR", "RL", "RR")], preserve_order=True)
        self.feet.resolve(uw.scene)
        self.rec = {}

    def add(self, live, p, up):
        d, cmd = self.robot.data, self.uw.command_manager.get_command("base_velocity")
        now = dict(
            live=live & ~up, pos=p, rew=self.rm._step_reward, cmd=cmd, vel=d.root_lin_vel_b, wz=d.root_ang_vel_b[:, 2],
            grav=d.projected_gravity_b, pitch=lmdp.base_pitch(self.uw), slope=lmdp.terrain_pitch(self.uw),
            foot_h=lmdp.feet_height(self.uw, self.feet), foot_v=d.body_lin_vel_w[:, self.feet.body_ids, :2].norm(dim=-1),
        )
        for key, x in now.items():
            self.rec.setdefault(key, []).append(x.detach().cpu().numpy().copy())

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez(path, conds=np.array(CONDS), terms=np.array(self.rm.active_terms), dt=self.uw.step_dt,
                 step_height=args.step_height, **{k: np.array(v) for k, v in self.rec.items()})
        print("TRACE saved", path, flush=True)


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

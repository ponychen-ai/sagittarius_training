"""用 teacher 走路，收「前方深度圖 + 本體感測 → 187 個高度點」的離線資料（不改 teacher）。

用法（repo 根目錄）：
  python scripts/reinforcement_learning/rsl_rl/collect_height_data.py --headless --ckpt <model.pt> --seed 11 --num_envs 1024 --out <檔案.npz>
地形 = 訓練的 6 種地形、10 個難度；負載、推力、摩擦隨機化照訓練。
每個環境固定一種走法：0、1 = 訓練的混合命令；2 = 純前進；3 = 純後退；4 = 純側移；5 = 原地轉。速度大小每 5–10 秒重抽。
--student <net.pt>：邊走邊學用。走路時 actor 吃學生（隱向量版 CNN + GRU）猜的 z_Ter；actor 本身、兩個動力學分支都不動。
  標準答案仍由存下來的正確高度通過 teacher 地形 MLP 得到，所以存檔格式不變。
--student_actor <actor.pt>：連 actor 也換成學生的（配合 --student）；動力學分支仍是 teacher 的。
--cam_noise：相機干擾。每個環境固定的安裝誤差（位置 ±1 cm、三軸角度 ±2°）、延遲 0 或 1 張影像（每個 episode 重抽）、
  台階邊緣破洞與隨機方塊破洞（值 = 0）。存下來的影像 = 學生看到的影像。
相機 = 下半身 D435i（base_link 前 0.35045 m、高 0.064766 m、下傾 45°、87°×58°、64×36、25 Hz），只看得到地形。
  （MuJoCo 量過：機器人自己擋住的格子 < 0.2%，所以這裡不算遮擋。）
存：obs (T,N,45) 有訓練雜訊、height (T,N,187) 無雜訊、depth (T/2,N,36,64) uint8（0 = 太近無效、255 = 3 m 以上）、done、kind、terrain、level
"""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--task", default="Isaac-Velocity-Rough-Sagittarius-LOAD-B2v2-v0")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--seed", type=int, default=11)
parser.add_argument("--out", required=True)
parser.add_argument("--student")
parser.add_argument("--student_actor")
parser.add_argument("--cam_noise", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import math
from importlib import metadata

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab.utils.math import quat_from_euler_xyz, quat_mul
from isaaclab.sensors import RayCasterCameraCfg, patterns
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
from rsl_rl.runners import OnPolicyRunner
from train_height_gru import Net

FAR, NEAR = 3.0, 0.3
cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
cfg.seed = args.seed
cfg.scene.terrain.max_init_terrain_level = None
for name in list(vars(cfg.curriculum)):
    setattr(cfg.curriculum, name, None)
cfg.observations.height.enable_corruption = False              # 目標要乾淨的真值
c = cfg.commands.base_velocity
c.standing_prob_per_group, c.debug_vis = (0.1, 0.1, 0.1), False
cfg.scene.front_cam = RayCasterCameraCfg(
    prim_path="{ENV_REGEX_NS}/Robot/base_link", mesh_prim_paths=["/World/ground"], update_period=0.0, max_distance=10.0,
    offset=RayCasterCameraCfg.OffsetCfg(pos=(0.35045, 0.0, 0.064766), rot=(math.cos(math.pi / 8), 0.0, math.sin(math.pi / 8), 0.0), convention="world"),
    data_types=["distance_to_image_plane"], depth_clipping_behavior="max",
    pattern_cfg=patterns.PinholeCameraPatternCfg(
        focal_length=1.0, horizontal_aperture=2 * math.tan(math.radians(87) / 2), vertical_aperture=2 * math.tan(math.radians(58) / 2),
        width=64, height=36))
env = gym.make(args.task, cfg=cfg)
uw = env.unwrapped
agent = handle_deprecated_rsl_rl_cfg(load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point"), metadata.version("rsl-rl-lib"))
env = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device="cuda:0")
runner.load(args.ckpt)
actor = runner.get_inference_policy("cuda:0")

N, T = uw.num_envs, args.steps
kind = torch.arange(N, device="cuda:0") % 6
vel = uw.command_manager.get_term("base_velocity")
resample, update = vel._resample_command, vel._update_command
goal = torch.zeros(N, 3, device="cuda:0")


def new_goal(ids):
    ids = torch.as_tensor(ids, device="cuda:0", dtype=torch.long)
    u, sgn, k = torch.rand(len(ids), device="cuda:0"), torch.randint(0, 2, (len(ids),), device="cuda:0") * 2.0 - 1, kind[ids]
    g = torch.zeros(len(ids), 3, device="cuda:0")
    g[:, 0] = torch.where(k == 2, 0.2 + 0.8 * u, torch.where(k == 3, -(0.2 + 0.4 * u), g[:, 0]))
    g[:, 1] = torch.where(k == 4, sgn * (0.2 + 0.2 * u), g[:, 1])
    g[:, 2] = torch.where(k == 5, sgn * (0.3 + 0.7 * u), g[:, 2])
    goal[ids] = g


def _resample(ids):
    resample(ids)
    new_goal(ids)


def _update():
    update()
    m = (kind >= 2) & ~vel.is_standing_env
    vel.vel_command_b[m] = goal[m]                              # 前進、後退、側移的轉向命令 = 0


vel._resample_command, vel._update_command = _resample, _update
torch.manual_seed(args.seed)
env.reset()
obs = env.get_observations()
actor.reset()
load, cam = uw.command_manager.get_term("load"), uw.scene.sensors["front_cam"]
stu, zhat = None, None
if args.student:
    p = torch.load(args.student, map_location="cuda:0")
    stu = Net(out=p["head.2.weight"].shape[0]).to("cuda:0").eval()
    stu.load_state_dict(p)
    mem = torch.zeros(1, N, stu.gru.hidden_size, device="cuda:0")
    actor.terrain_encoder.register_forward_hook(lambda m, i, o: zhat)   # 只換掉送進 actor 的 z_Ter
if args.student_actor:
    actor.mlp.load_state_dict(torch.load(args.student_actor, map_location="cuda:0"))
if args.cam_noise:
    u = lambda k, a: (torch.rand(N, k, device="cuda:0") * 2 - 1) * a
    cam._offset_pos[:] += u(3, 0.01)
    e = u(3, math.radians(2))
    cam._offset_quat[:] = quat_mul(cam._offset_quat, quat_from_euler_xyz(e[:, 0], e[:, 1], e[:, 2]))
    late, prev = torch.rand(N, device="cuda:0") < 0.5, None


def holes(q):
    """破洞（值 = 0）：深度突然改變的地方有 30% 機率破掉；另外一半的影像有一塊隨機方塊"""
    x = q.float() / 255 * FAR
    e = torch.zeros_like(x, dtype=torch.bool)
    a, b = (x[:, 1:] - x[:, :-1]).abs() > 0.1, (x[:, :, 1:] - x[:, :, :-1]).abs() > 0.1
    e[:, 1:] |= a
    e[:, :-1] |= a
    e[:, :, 1:] |= b
    e[:, :, :-1] |= b
    bad = e & (torch.rand_like(x) < 0.3)
    r = lambda lo, hi: torch.randint(lo, hi, (len(x), 1, 1), device=x.device)
    i, j = torch.arange(36, device=x.device)[None, :, None], torch.arange(64, device=x.device)[None, None]
    y0, x0 = r(0, 36), r(0, 64)
    bad |= (i >= y0) & (i < y0 + r(3, 11)) & (j >= x0) & (j < x0 + r(3, 17)) & (r(0, 2) == 0)
    return q.masked_fill(bad, 0)


O, H = np.empty((T, N, 45), np.float16), np.empty((T, N, 187), np.float16)
D, Z = np.empty(((T + 1) // 2, N, 36, 64), np.uint8), np.empty((T, N), bool)
fell, age = 0, torch.zeros(N, device="cuda:0")
with torch.inference_mode():
    for t in range(T):
        O[t], H[t] = obs["policy"].cpu().numpy(), obs["height"].cpu().numpy()
        if t % 2 == 0:
            z = cam.data.output["distance_to_image_plane"].squeeze(-1).nan_to_num(FAR, FAR, FAR)
            q = torch.where(z < NEAR, 0.0, (z.clamp(max=FAR) / FAR * 255).round()).to(torch.uint8)
            if args.cam_noise:
                q = holes(q)
                q, prev = torch.where((late & (age >= 2))[:, None, None], q if prev is None else prev, q), q
            D[t // 2] = q.cpu().numpy()
            f = stu.feat(q[None]) if stu else None
        if stu:
            y, mem = stu(f, obs["policy"].float()[None], mem)
            zhat = y[0]
        obs, _, dones, _ = env.step(actor(obs))
        actor.reset(dones)
        if stu:
            mem = mem * (dones == 0)[None, :, None]
        age = (age + 1) * (dones == 0)
        if args.cam_noise:
            late = torch.where(dones.bool(), torch.rand(N, device="cuda:0") < 0.5, late)
        Z[t] = dones.bool().cpu().numpy()                       # done[t] = 這一步之後重置，t+1 是新的 episode
        fell += int(uw.termination_manager.terminated.sum())
        if t % 200 == 0:
            print("COLLECT", t, flush=True)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
np.savez(args.out, obs=O, height=H, depth=D, done=Z, kind=kind.cpu().numpy(), terrain=load.env_terrain.cpu().numpy(),
         level=uw.scene.terrain.terrain_levels.cpu().numpy(), terrain_names=np.array(load.terrain_names))
print(f"COLLECT saved {args.out}；非時間到的終止 {fell} 次；深度平均 {D.mean() / 255 * FAR:.2f} m", flush=True)
os._exit(0)

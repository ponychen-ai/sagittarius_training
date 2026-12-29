"""固定負載對照測試：幾個存檔考同一張考卷，直接比掉出率與跌倒率。

用法（repo 根目錄）：
  python scripts/reinforcement_learning/rsl_rl/eval_load_out.py --headless --seed 1 \
      --ckpts S1=<model.pt> S2=<model.pt> --out <資料夾>

考卷：訓練用的 6 種地形、10 個難度等級平均分配；每個環境的負載重量固定（不走課程）；每個環境只算第一個 episode（20 秒）。
同一個種子下，每個存檔的地形、機身隨機化、負載種類 / 重量 / 位置、起始狀態都相同；命令每 5–10 秒重抽、會被推。
  （命令與推力每一步重設亂數，所以大致相同；有環境提早結束的那一步之後可能有小差別。）
動作是確定性的（只用平均值）、觀測不加雜訊。
每個環境一列，存成 <out>/load_out_seed<seed>.npz。
"""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpts", nargs="+", required=True, help="名字=路徑")
parser.add_argument("--task", default="Isaac-Velocity-Rough-Sagittarius-LOAD-S1-v0")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--seconds", type=float, default=20.0)
parser.add_argument("--out", default=".")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

from importlib import metadata

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
from rsl_rl.runners import OnPolicyRunner

# (分組, kg)：分組 0 = 空籃子、1 = 一開始就背、2 = 途中出現（1–12 秒）
CONDS = [(0, 0), (1, 4), (1, 8), (1, 10), (2, 8)]


def make_env_cfg():
    cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.episode_length_s = args.seconds
    cfg.scene.terrain.max_init_terrain_level = None  # 0–9 級平均抽
    for name in list(vars(cfg.curriculum)):
        setattr(cfg.curriculum, name, None)
    for name in ("policy", "height", "privileged"):
        getattr(cfg.observations, name).enable_corruption = False
    c = cfg.commands.load
    c.mass_base, c.mass_per_level, c.mass_max, c.mass_fraction = 0.0, 1.0, 10.0, (1.0, 1.0)  # 等級 = 公斤
    v = cfg.commands.base_velocity
    v.standing_prob_per_group = (v.standing_prob_per_group[1],) * 3  # 每組零命令機率相同
    v.debug_vis = False
    return cfg


def evaluate(env, actor):
    uw = env.unwrapped
    n, dev = uw.num_envs, uw.device
    load, vel = uw.command_manager.get_term("load"), uw.command_manager.get_term("base_velocity")
    cond = torch.arange(n, device=dev) % len(CONDS)
    table = torch.tensor(CONDS, device=dev)
    load.group[:], load.level[:] = table[cond, 0], table[cond, 1]
    torch.manual_seed(1000 * args.seed)
    env.reset()
    obs = env.get_observations()
    actor.reset()
    z = lambda: torch.zeros(n, device=dev)  # noqa: E731
    live, fell, out = torch.ones(n, dtype=torch.bool, device=dev), z().bool(), z().bool()
    end_t, hits, relv, load_t, dist, prog = z(), z(), z(), z(), z(), z()
    mass, ltype = load.load_mass.clone(), load.load_type.clone()
    start = uw.scene["robot"].data.root_state_w.clone()
    for i in range(round(args.seconds / uw.step_dt)):
        torch.manual_seed(1000 * args.seed + 1 + i)
        with torch.no_grad():
            obs, _, dones, _ = env.step(actor(obs))
            actor.reset(dones)
        tm = uw.termination_manager
        d, lo = dones.bool(), tm.get_term("load_out")
        out |= live & d & lo
        fell |= live & d & tm.terminated & ~lo
        end_t = torch.where(live, torch.full_like(end_t, (i + 1) * uw.step_dt), end_t)
        live &= ~d
        on = live & load.present
        mass = torch.where(on, load.load_mass, mass)
        hits += load.guard_events_step * on
        relv += load.load_state_b()[1].norm(dim=-1) * on
        load_t += on
        dist, prog = torch.where(live, vel.cmd_dist, dist), torch.where(live, vel.progress, prog)
        if not live.any():
            break
    res = dict(cond=cond, type=ltype, mass=mass, terrain=load.env_terrain, level=uw.scene.terrain.terrain_levels,
               fell=fell, out=out, end_t=end_t, hits=hits, relv=relv / load_t.clamp(min=1), load_t=load_t * uw.step_dt,
               cmd_dist=dist, progress=prog, start=start)
    return {k: x.cpu().numpy() for k, x in res.items()}


env = gym.make(args.task, cfg=make_env_cfg())
agent_cfg = handle_deprecated_rsl_rl_cfg(
    load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point"), metadata.version("rsl-rl-lib"))
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
data = {"conds": np.array(CONDS), "terrain_names": np.array(env.unwrapped.command_manager.get_term("load").terrain_names)}
for item in args.ckpts:
    name, path = item.split("=", 1)
    runner.load(path)
    r = evaluate(env, runner.get_inference_policy("cuda:0"))
    data.update({f"{name}/{k}": x for k, x in r.items()})
    for c, (g, kg) in enumerate(CONDS):
        e = r["cond"] == c
        print(f"LOADOUT {name} G{g + 1} {kg:2d} kg：掉出 {100 * r['out'][e].mean():.2f}% 跌倒 {100 * r['fell'][e].mean():.2f}%"
              f"（{e.sum()} 個環境，實際質量 {r['mass'][e].min():.1f}–{r['mass'][e].max():.1f}）", flush=True)
os.makedirs(args.out, exist_ok=True)
np.savez(os.path.join(args.out, f"load_out_seed{args.seed}.npz"), **data)
print("LOADOUT saved", flush=True)
os._exit(0)

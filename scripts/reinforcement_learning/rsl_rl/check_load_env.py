"""
check_load_env.py — 第一版背上負載環境的「上 GPU 前」檢查（不用策略，動作 = 0 → 維持預設站姿）

檢查項目（TRAINING_SPEC.md 4「先驗證」與 2「先量秒數」）：
  1. 執行中改質量有沒有生效：籃子底板受到的向下力 ≈ 負載質量 × g（不是 1 kg × g）
  2. 負載真的落在籃底：籃子座標 z ≈ 半高（箱子 0.08、圓筒 0.05），不是浮在凸包上面
  3. 分組、G3 途中出現、慣性標籤有沒有 NaN
  4. 每一步的秒數（估算 8192 環境 × 24 步 / iteration 的取樣時間）

用法（在 repo 根目錄）：
  ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/check_load_env.py --num_envs 64 --headless
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Velocity-Rough-Sagittarius-LOAD-S1-v0")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=400)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import time  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

from isaaclab_tasks.manager_based.locomotion.velocity.config.anymal_d import sagittarius_load_mdp as lmdp  # noqa: E402

env_cfg = parse_env_cfg(args.task, num_envs=args.num_envs)
env = gym.make(args.task, cfg=env_cfg).unwrapped
env.reset()
load = env.command_manager.get_term("load")
robot = env.scene["robot"]
sensor = env.scene.sensors["contact_forces"]
basket_sid = sensor.find_bodies("basket_Link")[0][0]
print("[check] 分組人數 G1/G2/G3:", [(load.group == g).sum().item() for g in range(3)])
print("[check] 負載種類 fixed/slide/roll:", [(load.load_type == t).sum().item() for t in range(3)])

actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
t0 = time.time()
z_log, f_ratio_log = [], []
for step in range(args.steps):
    env.step(actions)
    if step == 50:
        t0 = time.time()  # 前 50 步是暖身，不算時間
    if step >= 100 and step % 20 == 0:
        _, _, _, pos_k = load.load_state_b()
        sel = load.present
        if sel.any():
            # 2. 負載在籃子座標的高度
            half = torch.where(load.load_type == lmdp.T_ROLL, lmdp.CYL_RADIUS, lmdp.BOX_SIZE[2] / 2)
            z_log.append((pos_k[sel, 2] - half[sel]).cpu())
            # 1. 籃子受到的向下力（含負載重量）/（負載質量 × g）
            fz = -sensor.data.net_forces_w[:, basket_sid, 2]
            f_ratio_log.append((fz[sel] / (load.load_mass[sel] * 9.81)).cpu())
    lab = env.observation_manager.compute()["load_label"]
    assert torch.isfinite(lab).all(), "慣性標籤出現 NaN/Inf"
dt = (time.time() - t0) / max(args.steps - 50, 1)

physx_m = torch.where(
    load.load_type.cpu() == lmdp.T_ROLL,
    load.cyl.root_physx_view.get_masses().view(-1),
    load.box.root_physx_view.get_masses().view(-1),
)
print("[check] PhysX 裡的負載質量 vs 排程器（前 8 個有負載的）:")
ids = load.present.nonzero().flatten()[:8].cpu()
print("        physx   :", physx_m[ids].numpy().round(2))
print("        scheduler:", load.load_mass[ids.to(env.device)].cpu().numpy().round(2))
if z_log:
    z = torch.cat(z_log)
    print(f"[check] 負載底面離籃底（m）：中位數 {z.median():.4f}、最大 {z.max():.4f}（應該 ≈ 0；≈ 0.03 以上代表浮在凸包上）")
    r = torch.cat(f_ratio_log)
    print(f"[check] 籃子向下力 / (m·g)：中位數 {r.median():.2f}（≈ 1 代表執行中改質量有生效；≈ 1/m 代表沒生效）")
print("[check] G3 已出現比例:", load.ever_present[load.group == lmdp.G3].float().mean().item())
print(f"[check] 每步 {dt * 1000:.1f} ms（{args.num_envs} 環境）")
env.close()
app.close()

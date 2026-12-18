"""
sweep_joints.py — 每顆關節輪流：0 → 正限位 → 負限位 → 0，用來檢查轉向和限位對不對

用法：
  ./isaaclab.sh -p sweep_joints.py "Sagittarius(gripper)/usd/Sagittarius(gripper)_full.usd"
  只測某些關節（正規表示式）：
  ./isaaclab.sh -p sweep_joints.py "....full.usd" --joints "L_.*" "Waist_.*"
  其他選項：--speed 60（度/秒） --hold 0.5（到限位停幾秒） --self-collision（開自我碰撞）
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("usd", type=str)
parser.add_argument("--joints", nargs="*", default=[".*"], help="要測的關節（正規表示式），預設全部")
parser.add_argument("--speed", type=float, default=360.0, help="轉動速度（度/秒）")
parser.add_argument("--hold", type=float, default=0.5, help="到限位後停幾秒")
parser.add_argument("--lift", type=float, default=1.2, help="base 固定的高度 (m)")
parser.add_argument("--self-collision", action="store_true", help="開啟自我碰撞（預設關，避免被自己卡住）")
parser.add_argument("--loop", action="store_true", help="全部測完後從頭再來")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import math
import os
import re

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg

usd = os.path.abspath(os.path.expanduser(args.usd))
if not os.path.exists(usd):
    raise SystemExit(f"找不到檔案：{usd}")

DT = 0.005
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT))
sim.set_camera_view([1.8, 1.8, args.lift + 0.6], [0.0, 0.0, args.lift])
sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
light = sim_utils.DomeLightCfg(intensity=2000.0)
light.func("/World/light", light)

# Robotiq 被動關節：用程式模擬 mimic（目標 = 倍數 × finger_joint）
PASSIVE = r".*_(left|right)_(inner|outer)_.*"
MIMIC = {"left_inner_knuckle": 1.0, "left_inner_finger": -1.0, "right_inner_knuckle": -1.0,
         "right_inner_finger": 1.0, "right_outer_knuckle": -1.0}

robot = Articulation(ArticulationCfg(
    prim_path="/World/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=usd,
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            fix_root_link=True, enabled_self_collisions=args.self_collision),
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, args.lift)),
    actuators={
        "active": ImplicitActuatorCfg(joint_names_expr=[rf"^(?!{PASSIVE}$).*"], stiffness=5000.0, damping=100.0),
        "passive": ImplicitActuatorCfg(joint_names_expr=[PASSIVE], stiffness=100.0, damping=2.0),
    },
))
sim.reset()

names = robot.joint_names
mimic = []
for i, n in enumerate(names):
    for key, k in MIMIC.items():
        if n.endswith(f"_{key}_joint"):
            mimic.append((i, names.index(f"{n.split('_')[0]}_finger_joint"), k))
passive_ids = {i for i, _, _ in mimic}

# 要測的關節：符合 --joints、不是被動關節；依「腿 → 腰頭 → 左手 → 右手 → 其他」排順序
def order(n):
    for r, key in enumerate(["F[LR]_", "R[LR]_(HAA|HFE|KFE)", "Waist", "Head", "L_", "R_"]):
        if re.match(key, n):
            return r
    return 9
test = [i for i, n in enumerate(names) if i not in passive_ids and any(re.fullmatch(p, n) for p in args.joints)]
test.sort(key=lambda i: (order(names[i]), i))
lim = robot.data.joint_pos_limits[0]
print(f"\n[sweep] 總共 {len(test)} 顆關節：{[names[i] for i in test]}\n")

def smooth(a, b, s):                    # 0~1 之間平滑過渡（起步和停下都慢）
    s = min(max(s, 0.0), 1.0)
    return a + (b - a) * (3 * s * s - 2 * s * s * s)

def plan(i):
    """一顆關節的動作：0 → 上限 → 下限 → 0，每段的 (起點, 終點, 秒數, 是否在終點停一下)"""
    lo, hi = float(lim[i, 0]), float(lim[i, 1])
    v = math.radians(args.speed)
    return [(0.0, hi, abs(hi) / v, True), (hi, lo, abs(hi - lo) / v, True), (lo, 0.0, abs(lo) / v, False)]

while app.is_running():
    for k, i in enumerate(test):
        lo, hi = float(lim[i, 0]), float(lim[i, 1])
        print(f"[{k + 1:2d}/{len(test)}] {names[i]:28s} 0 → {math.degrees(hi):+7.1f}° → {math.degrees(lo):+7.1f}° → 0")
        for a, b, T, hold in plan(i):
            steps = max(int(T / DT), 1) + (int(args.hold / DT) if hold else 0)
            for s in range(steps):
                if not app.is_running():
                    break
                q = robot.data.default_joint_pos.clone()
                q[:, i] = smooth(a, b, s * DT / max(T, 1e-6))
                for p, ref, m in mimic:
                    q[:, p] = m * robot.data.joint_pos[:, ref]
                robot.set_joint_position_target(q)
                robot.write_data_to_sim()
                sim.step()
                robot.update(DT)
            if hold:                        # 到限位時檢查有沒有真的轉到（被卡住會差很多）
                real = float(robot.data.joint_pos[0, i])
                err = math.degrees(real - b)
                flag = "  ← 沒轉到！可能被卡住" if abs(err) > 3 else ""
                print(f"       目標 {math.degrees(b):+7.1f}°  實際 {math.degrees(real):+7.1f}°{flag}")
    if not args.loop:
        print("\n[sweep] 全部測完，關掉視窗即可（加 --loop 會重複）")
        while app.is_running():
            sim.step()
        break

app.close()

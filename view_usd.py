"""
view_usd.py — 打開 USD 看看
  只看外型：  ./isaaclab.sh -p view_usd.py "xxx.usd"
  跑物理：    ./isaaclab.sh -p view_usd.py "xxx.usd" --sim [--stiffness 5000]
  擺動關節：  ./isaaclab.sh -p view_usd.py "xxx_full.usd" --sim --wiggle R_finger_joint L_finger_joint
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("usd", type=str, help="USD 檔路徑")
parser.add_argument("--sim", action="store_true", help="跑物理（不加就只打開檔案看外型）")
parser.add_argument("--wiggle", nargs="*", default=[], help="要來回擺動的關節名稱（可用正規表示式）")
parser.add_argument("--lift", type=float, default=1.0, help="base 固定的高度 (m)")
parser.add_argument("--stiffness", type=float, default=200.0, help="關節剛性")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import math
import os

usd = os.path.abspath(os.path.expanduser(args.usd))
if not os.path.exists(usd):
    raise SystemExit(f"找不到檔案：{usd}")

if not args.sim:
    import omni.usd

    omni.usd.get_context().open_stage(usd)
    print(f"[view_usd] 已開啟 {usd}")
    while app.is_running():
        app.update()
else:
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg

    dt = 0.005
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt))
    sim.set_camera_view([1.8, 1.8, args.lift + 0.6], [0.0, 0.0, args.lift])
    sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
    light = sim_utils.DomeLightCfg(intensity=2000.0)
    light.func("/World/light", light)

    # Robotiq 夾爪：URDF 轉 USD 時 mimic 沒有被轉進來 → 用程式模擬 mimic：
    # 被動關節也給馬達，目標角度 = 倍數 × finger_joint 的角度
    PASSIVE = r".*_(left|right)_(inner|outer)_.*"
    MIMIC = {"left_inner_knuckle": 1.0, "left_inner_finger": -1.0, "right_inner_knuckle": -1.0,
             "right_inner_finger": 1.0, "right_outer_knuckle": -1.0}
    cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(fix_root_link=True),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, args.lift)),
        actuators={
            "active": ImplicitActuatorCfg(joint_names_expr=[rf"^(?!{PASSIVE}$).*"], stiffness=args.stiffness, damping=args.stiffness / 20),
            "passive": ImplicitActuatorCfg(joint_names_expr=[PASSIVE], stiffness=100.0, damping=2.0),
        },
    )
    robot = Articulation(cfg)
    sim.reset()

    mass = float(robot.root_physx_view.get_masses().sum())
    print(f"\n[view_usd] 總質量 {mass:.2f} kg")
    print(f"[view_usd] link {robot.num_bodies} 個：{robot.body_names}")
    print(f"[view_usd] 關節 {robot.num_joints} 個：{robot.joint_names}\n")

    ids = robot.find_joints(args.wiggle)[0] if args.wiggle else []
    if ids:
        print(f"[view_usd] 擺動：{[robot.joint_names[i] for i in ids]}")
    # 建立 mimic 對照表：(被動關節 index, 同一隻手 finger_joint 的 index, 倍數)
    mimic = []
    for i, n in enumerate(robot.joint_names):
        for key, k in MIMIC.items():
            if n.endswith(f"_{key}_joint"):
                side = n.split("_")[0]
                mimic.append((i, robot.joint_names.index(f"{side}_finger_joint"), k))
    if mimic:
        print(f"[view_usd] 用程式模擬 mimic：{len(mimic)} 個被動關節")
    lim = robot.data.soft_joint_pos_limits[0]
    t = 0.0
    while app.is_running():
        target = robot.data.default_joint_pos.clone()
        if ids:
            s = (math.sin(t * 1.5) + 1.0) / 2.0
            for i in ids:
                lo, hi = float(lim[i, 0]), float(lim[i, 1])
                lo, hi = max(lo, -1.5), min(hi, 1.5)
                target[:, i] = lo + s * (hi - lo)
        for i, ref, k in mimic:                           # 被動關節跟著 finger_joint 的實際角度
            target[:, i] = k * robot.data.joint_pos[:, ref]
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)
        t += dt

app.close()

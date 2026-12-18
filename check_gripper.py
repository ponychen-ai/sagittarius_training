import argparse
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser()
parser.add_argument("usd", type=str)
parser.add_argument("--side", type=str, default="R")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import os
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from pxr import Usd

usd = os.path.abspath(os.path.expanduser(args.usd))
stage = Usd.Stage.Open(usd)
print("\n===== USD 裡的夾爪關節 =====")
for p in stage.Traverse():
    n = p.GetName()
    if n.startswith(args.side + "_") and ("finger" in n or "knuckle" in n) and "joint" in n:
        schemas = [s for s in p.GetAppliedSchemas() if "Mimic" in s or "Drive" in s]
        attrs = {a.GetName(): a.Get() for a in p.GetAttributes()
                 if "mimic" in a.GetName().lower() or "gearing" in a.GetName().lower()
                 or "referenceJoint" in a.GetName() or a.GetName().endswith("offset")}
        rels = {r.GetName(): [str(t) for t in r.GetTargets()] for r in p.GetRelationships() if "mimic" in r.GetName().lower()}
        print(f"{n:32s} {p.GetTypeName():22s} {schemas} {attrs} {rels}")

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005))
PASSIVE = r".*_(left|right)_(inner|outer)_.*"
robot = Articulation(ArticulationCfg(
    prim_path="/World/Robot",
    spawn=sim_utils.UsdFileCfg(usd_path=usd,
                               articulation_props=sim_utils.ArticulationRootPropertiesCfg(fix_root_link=True)),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
    actuators={
        "active": ImplicitActuatorCfg(joint_names_expr=[rf"^(?!{PASSIVE}$).*"], stiffness=2000.0, damping=50.0),
        "passive": ImplicitActuatorCfg(joint_names_expr=[PASSIVE], stiffness=0.0, damping=0.0),
    },
))
sim.reset()
ids, names = robot.find_joints(rf"{args.side}_.*(finger|knuckle).*")
drive = robot.find_joints(rf"{args.side}_finger_joint")[0][0]
EXPECT = {"finger_joint": 1, "left_inner_knuckle": 1, "left_inner_finger": -1,
          "right_inner_knuckle": -1, "right_inner_finger": 1, "right_outer_knuckle": -1}
print("\n===== finger_joint 停在 0 / 0.35 / 0.7 時，各關節 實際 / 應該 (rad) =====")
rows = {n: [] for n in names}
for target in (0.0, 0.35, 0.7):
    for _ in range(400):
        q = robot.data.default_joint_pos.clone()
        q[:, drive] = target
        robot.set_joint_position_target(q)
        robot.write_data_to_sim()
        sim.step()
        robot.update(0.005)
    for i, n in zip(ids, names):
        rows[n].append(float(robot.data.joint_pos[0, i]))
for n in names:
    k = next((v for key, v in EXPECT.items() if n.endswith(key + "_joint") or n.endswith(key)), None)
    cells = [f"{v:+.2f} / {(f'{k*t:+.2f}' if k is not None else '  -  ')}" for t, v in zip((0.0, 0.35, 0.7), rows[n])]
    print(f"{n:32s} 倍數 {str(k):>4s}   " + "     ".join(cells))
print()
app.close()

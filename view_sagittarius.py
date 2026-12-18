import argparse
import math

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--usd", type=str, required=True)
parser.add_argument("--amp", type=float, default=0.5)
parser.add_argument("--hold", type=float, default=1.5)
parser.add_argument("--lift", type=float, default=1.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import os
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device=args.device))
    sim.set_camera_view([1.8, 1.8, 1.4], [0.0, 0.0, args.lift - 0.3])
    ground = sim_utils.GroundPlaneCfg()
    ground.func("/World/ground", ground)
    light = sim_utils.DomeLightCfg(intensity=2500.0)
    light.func("/World/light", light)

    cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=os.path.expanduser(args.usd),
            activate_contact_sensors=False,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, args.lift), joint_pos={".*": 0.0}),
        actuators={
            "all": ImplicitActuatorCfg(
                joint_names_expr=[".*"], effort_limit_sim=120.0, stiffness=200.0, damping=5.0
            )
        },
    )
    robot = Articulation(cfg)
    sim.reset()

    names = robot.joint_names
    masses = robot.root_physx_view.get_masses()[0]
    print("\n================ BODIES ================")
    for n, m in zip(robot.body_names, masses.tolist()):
        print(f"  {n:<28s} {m:8.3f} kg")
    print(f"  {'TOTAL':<28s} {masses.sum().item():8.3f} kg")

    data = robot.data
    limits = getattr(data, "joint_pos_limits", None)
    if limits is None:
        limits = data.joint_limits
    lim = limits[0].cpu()
    print(f"\n========== MOVABLE JOINTS ({len(names)}) ==========")
    for i, n in enumerate(names):
        lo, hi = lim[i].tolist()
        print(f"  [{i:2d}] {n:<20s} {math.degrees(lo):8.1f} ~ {math.degrees(hi):7.1f} deg")
    print("========================================\n")

    dt = sim.get_physics_dt()
    hold = int(args.hold / dt)
    seq = [(j, s) for j in range(len(names)) for s in (+1, -1)]
    seq.append((None, 0))
    default = data.default_joint_pos.clone()
    step = 0
    while app.is_running():
        k = (step // hold) % len(seq)
        j, s = seq[k]
        target = default.clone()
        if j is not None:
            lo, hi = lim[j].tolist()
            val = min(max(s * args.amp, lo + 0.02), hi - 0.02)
            target[:, j] = val
            if step % hold == 0:
                print(f"--> {names[j]:<20s} {'+' if s > 0 else '-'}  target {math.degrees(val):6.1f} deg")
        elif step % hold == 0:
            print("--> all zero\n")
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)
        step += 1


if __name__ == "__main__":
    main()
    app.close()

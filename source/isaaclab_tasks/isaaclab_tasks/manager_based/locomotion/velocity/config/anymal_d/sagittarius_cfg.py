"""
sagittarius_cfg.py — Sagittarius 人馬機器人的 ArticulationCfg
讀的是用 convert_urdf.py 轉好的 USD（不要加 --fix-base）
"""
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

USD_PATH = os.path.expanduser("~/Downloads/fang/IsaacLab/Sagittarius3/usd/Sagittarius3_legs.usd")

FOOT_RADIUS = 0.0415
STAND_HEIGHT = 0.547 + FOOT_RADIUS + 0.02

SAGITTARIUS_LEGS_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, STAND_HEIGHT),
        joint_pos={".*": 0.0},
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_HAA_joint", ".*_HFE_joint", ".*_KFE_joint"],
            effort_limit_sim=120.0,
            velocity_limit_sim=16.55,
            stiffness=100.0,
            damping=3.0,
            armature=0.0577,
        ),
    },
)


# ===== 只有下半身（Waist_Yaw_Link 以上全部拿掉）=====
USD_PATH_LOWER = os.path.expanduser("~/Downloads/fang/IsaacLab/Sagittarius3/usd_lower/Sagittarius3_lower.usd")
SAGITTARIUS_LOWER_CFG = SAGITTARIUS_LEGS_CFG.replace(
    spawn=SAGITTARIUS_LEGS_CFG.spawn.replace(usd_path=USD_PATH_LOWER)
)

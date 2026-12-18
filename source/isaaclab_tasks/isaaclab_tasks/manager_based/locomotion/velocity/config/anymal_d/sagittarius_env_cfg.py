"""
sagittarius_env_cfg.py — 沿用 alarm_env_cfg.py 的所有設定，只把機器人換成 Sagittarius
"""
import torch

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp

from .alarm_env_cfg import AnymalDAlarmEnvCfg
from .sagittarius_cfg import SAGITTARIUS_LEGS_CFG

def joint_deviation_deadzone(env, asset_cfg: SceneEntityCfg, margin: float):
    """關節偏離預設角度超過 margin (rad) 的部分才扣分；margin 以內完全不扣。"""
    asset = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    dev = asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]
    return torch.sum(torch.clamp(dev.abs() - margin, min=0.0), dim=1)


def knee_straight_penalty(env, asset_cfg_front: SceneEntityCfg, asset_cfg_rear: SceneEntityCfg,
                          straight: float = 1.047, margin: float = 0.087):
    """膝蓋快打直或反折就扣分。前腳 KFE=+60° 打直、後腳 KFE=-60° 打直；離打直 10° 以內開始扣。"""
    asset = env.scene[asset_cfg_front.name]
    qf = asset.data.joint_pos[:, asset_cfg_front.joint_ids]
    qr = asset.data.joint_pos[:, asset_cfg_rear.joint_ids]
    lim = straight - margin
    return torch.clamp(qf - lim, min=0.0).sum(dim=1) + torch.clamp(-qr - lim, min=0.0).sum(dim=1)



def terrain_max_level_ratio(env, env_ids):
    """到過最高級地形的機器人比例（每隻機器人一個旗標，到過一次就一直是 True）"""
    terrain = env.scene.terrain
    levels = terrain.terrain_levels
    top = terrain.max_terrain_level - 1                  # 10 列 -> 最高級是第 9 級
    if not hasattr(env, "_ever_max_level"):
        env._ever_max_level = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    env._ever_max_level |= levels >= top
    return {"ever": env._ever_max_level.float().mean().item(), "now": (levels >= top).float().mean().item()}


BASE = "base_link"
FEET = ".*_foot_Link"
THIGH = ".*_HFE_Link"
FALL_BODIES = ["base_link", "Waist_Yaw_Link", "Torso_Link", "Head_.*", ".*_SH_.*", ".*_EL_.*"]


@configclass
class SagittariusAlarmEnvCfg(AnymalDAlarmEnvCfg):
    cost_contact_body_names: list = [THIGH]

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = SAGITTARIUS_LEGS_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/" + BASE

        # 紀錄到過最高級地形的比例（放在 terrain_levels 後面，等它先更新等級）
        self.curriculum.max_level = CurrTerm(func=terrain_max_level_ratio)

        self.actions.joint_pos.joint_names = [".*_HAA_joint", ".*_HFE_joint", ".*_KFE_joint"]

        self.observations.privileged.body_incoming_wrench.params["asset_cfg"] = SceneEntityCfg(
            "robot", body_names=FEET)
        self.rewards.feet_air_time.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=FEET)
        self.rewards.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=THIGH)
        self.events.add_base_mass.params["asset_cfg"] = SceneEntityCfg("robot", body_names=BASE)
        self.events.base_com.params["asset_cfg"] = SceneEntityCfg("robot", body_names=BASE)
        self.events.base_external_force_torque.params["asset_cfg"] = SceneEntityCfg("robot", body_names=BASE)
        self.terminations.base_contact.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces", body_names=FALL_BODIES)

        self.events.reset_robot_joints = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={"position_range": (-0.2, 0.2), "velocity_range": (0.0, 0.0)},
        )

        # 5. 步態修正（v2）
        #   外八：HAA 離 0 度越遠扣越多
        self.rewards.haa_deviation = RewTerm(
            func=joint_deviation_deadzone, weight=-0.5,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_HAA_joint"]),
                    "margin": 0.4363})   # 0.4363 rad ≈ 25°，25° 以內自由使用
        #   拖腳：腳著地時還在滑就扣分
        self.rewards.feet_slide = RewTerm(
            func=mdp.feet_slide, weight=0, #-0.02
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET),
                    "asset_cfg": SceneEntityCfg("robot", body_names=FEET)})
        #   抬太高：空中時間門檻 0.5 → 0.3 秒
        self.rewards.feet_air_time.params["threshold"] = 0.5
        #   膝蓋不要打直 / 反折
        self.rewards.knee_straight = RewTerm(
            func=knee_straight_penalty, weight=-1.0,
            params={"asset_cfg_front": SceneEntityCfg("robot", joint_names=["F[LR]_KFE_joint"]),
                    "asset_cfg_rear": SceneEntityCfg("robot", joint_names=["R[LR]_KFE_joint"])})
        #   速度範圍縮小：以穩定為主
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-1.0, 1.0)
        #   機身平衡：穩定為主，上半身少晃）
        self.rewards.flat_orientation_l2.weight = -0.5


@configclass
class SagittariusAlarmEnvCfg_PLAY(SagittariusAlarmEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False
        self.observations.policy.enable_corruption = False
        self.observations.privileged.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None


# ===== 只有下半身的版本 =====
from .sagittarius_cfg import SAGITTARIUS_LOWER_CFG  # noqa: E402

FALL_BODIES_LOWER = ["base_link", "basket_Link", "Low_camera_Link"]


def _to_lower(cfg):
    cfg.scene.robot = SAGITTARIUS_LOWER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    cfg.terminations.base_contact.params["sensor_cfg"] = SceneEntityCfg(
        "contact_forces", body_names=FALL_BODIES_LOWER)
    push = getattr(cfg.events, "random_push", None)
    if push is not None:
        push.params["body_names"] = ["base_link"]
        push.params["body_scale"] = [1.0]


@configclass
class SagittariusLowerAlarmEnvCfg(SagittariusAlarmEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _to_lower(self)


@configclass
class SagittariusLowerAlarmEnvCfg_PLAY(SagittariusAlarmEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _to_lower(self)

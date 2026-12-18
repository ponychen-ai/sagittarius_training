# SPDX-License-Identifier: BSD-3-Clause
"""
ALARM 的五個 Cost 函式

這些函式計算 NP3O 需要的 cost signals，
要加到 alarm_env_cfg.py 的 ObservationsCfg 或是在 step() 後放進 extras["costs"]。

放置位置：
  legged_gym/mdp/costs.py  （或加到現有的 rewards.py 旁邊）

使用方式：
  在 alarm_env_cfg.py 的 __post_init__ 或 EventCfg 裡，
  透過 env.extras["costs"] 回傳。

  最簡單的做法是在 ManagerBasedRLEnv 的 step() 後，
  把這些 cost 塞進 extras。

  具體做法：繼承 ManagerBasedRLEnv，override _get_extras()，
  或是在 ObservationsCfg 裡加一個 "costs" group。
"""

from __future__ import annotations
from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# ============================================================
# Cost 0：關節位置超限
# ============================================================
def cost_joint_pos_limit(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    margin: float = 0.05,   # 距離限制的安全邊界（rad）
) -> torch.Tensor:
    """
    當關節位置超過軟限制時回傳 1，否則回傳 0。

    白話：關節不能轉到極限角度，快到了就算違規。
    margin 是安全邊界，讓機器人在快超限之前就開始被懲罰。
    """
    asset = env.scene[asset_cfg.name]
    # 取出關節位置、上下限
    joint_pos = asset.data.joint_pos          # [num_envs, num_joints]
    pos_limits = asset.data.soft_joint_pos_limits  # [num_envs, num_joints, 2]（lower, upper）

    lower_violation = joint_pos < (pos_limits[..., 0] + margin)
    upper_violation = joint_pos > (pos_limits[..., 1] - margin)
    violation = (lower_violation | upper_violation).any(dim=1).float()  # [num_envs]
    return violation


# ============================================================
# Cost 1：關節速度超限
# ============================================================
def cost_joint_vel_limit(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ratio: float = 0.9,     # 超過最大速度的 ratio 才算違規
) -> torch.Tensor:
    """
    當關節速度超過最大限制的 ratio 時回傳 1。

    白話：關節轉太快就算違規，ratio=0.9 代表超過 90% 才算。
    """
    asset = env.scene[asset_cfg.name]
    joint_vel = asset.data.joint_vel          # [num_envs, num_joints]
    vel_limits = asset.data.soft_joint_vel_limits  # [num_envs, num_joints]

    violation = (joint_vel.abs() > vel_limits * ratio).any(dim=1).float()
    return violation


# ============================================================
# Cost 2：關節扭矩超限
# ============================================================
def cost_joint_torque_limit(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ratio: float = 0.9,
) -> torch.Tensor:
    """
    當關節扭矩超過最大限制的 ratio 時回傳 1。

    白話：關節出力不能太大，避免馬達損壞。
    """
    asset = env.scene[asset_cfg.name]
    joint_torque = asset.data.applied_torque          # 實際施加的扭矩
    torque_limits = asset.data.joint_effort_limits    # 正確的扭矩上限
    violation = (joint_torque.abs() > torque_limits * ratio).any(dim=1).float()
    return violation
def cost_front_joint_torque_limit(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ratio: float = 1.0,
) -> torch.Tensor:
    """只檢查前腳（FL/FR）關節扭矩"""
    asset = env.scene[asset_cfg.name]
    joint_torque = asset.data.applied_torque[:, :6]
    torque_limits = asset.data.joint_effort_limits[:, :6]
    violation = (joint_torque.abs() > torque_limits * ratio).any(dim=1).float()
    return violation

def cost_rear_joint_torque_limit(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ratio: float = 1.0,
) -> torch.Tensor:
    """只檢查後腳（RL/RR）關節扭矩"""
    asset = env.scene[asset_cfg.name]
    joint_torque = asset.data.applied_torque[:, 6:]
    torque_limits = asset.data.joint_effort_limits[:, 6:]
    violation = (joint_torque.abs() > torque_limits * ratio).any(dim=1).float()
    return violation
# ============================================================
# Cost 3：非預期的身體碰撞
# ============================================================
def cost_undesired_body_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*THIGH"),
    threshold: float = 1.0,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    
    # 手動解析 body_ids（這是關鍵修正）
    if sensor_cfg.body_ids is None:
        sensor_cfg.resolve(env.scene)
    
    contact_forces = contact_sensor.data.net_forces_w_history  # [num_envs, history, num_bodies, 3]
    max_force = contact_forces[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0]
    violation = (max_force > threshold).any(dim=1).float()
    return violation

# ============================================================
# Cost 4：姿態 / 重心高度違規
# ============================================================
def cost_base_orientation(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_roll: float = 0.5,      # 最大允許滾轉角（rad，約 28 度）
    max_pitch: float = 0.5,     # 最大允許俯仰角（rad）
    min_height: float = 0.3,    # 最低允許重心高度（m）
) -> torch.Tensor:
    """
    當機身傾斜超過閾值，或重心高度過低時回傳 1。

    白話：機器人不能傾倒太多，也不能蹲太低（快摔倒了）。
    roll/pitch 對應滾轉/俯仰，用 projected_gravity 來判斷比較穩健。
    """
    asset = env.scene[asset_cfg.name]

    # 用 projected_gravity 判斷傾斜程度
    # projected_gravity 在 body frame 下，正常直立時應接近 [0, 0, -9.81]
    # 傾斜時 x, y 分量會變大
    gravity_proj = asset.data.projected_gravity_b  # [num_envs, 3]（body frame 重力投影）

    # xy 分量大小代表傾斜程度
    tilt = gravity_proj[:, :2].norm(dim=1)  # [num_envs]
    tilt_violation = tilt > torch.sin(torch.tensor(max(max_roll, max_pitch)))

    # 重心高度
    base_height = asset.data.root_pos_w[:, 2]  # [num_envs]
    height_violation = base_height < min_height

    violation = (tilt_violation | height_violation).float()
    return violation


# ============================================================
# 整合函式：一次計算所有 cost，回傳 [num_envs, num_costs] tensor
# ============================================================
def compute_all_costs(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*THIGH"),
) -> torch.Tensor:
    """
    計算所有五個 cost，回傳 shape [num_envs, 5] 的 tensor。

    在 env 的 _get_extras() 或 step() 後呼叫，
    把結果放進 extras["costs"]。

    順序對應 NP3O config 的 cost_names：
        [:, 0] = joint_pos_limit
        [:, 1] = joint_vel_limit
        [:, 2] = joint_torque_limit
        [:, 3] = body_contact
        [:, 4] = base_orientation
    """
    costs = torch.stack([
        cost_joint_pos_limit(env, asset_cfg),
        cost_joint_vel_limit(env, asset_cfg),
        cost_joint_torque_limit(env, asset_cfg),
        cost_undesired_body_contact(env, contact_sensor_cfg),
        cost_base_orientation(env, asset_cfg),
    ], dim=1)  # [num_envs, 5]

    return costs
# SPDX-License-Identifier: BSD-3-Clause
"""
ALARM 版 ManagerBasedRLEnv（Go1 版）

與 ANYmal-D 版唯一差異：
  body_names=".*THIGH" → body_names=".*_thigh"
  （Go1 的大腿 link 名稱是 FL_thigh / FR_thigh / RL_thigh / RR_thigh）

放置位置：
  config/go1/go1_alarm_env.py
"""
from __future__ import annotations
import torch
from isaaclab.envs import ManagerBasedRLEnv
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab.managers import SceneEntityCfg


class Go1AlarmEnv(ManagerBasedRLEnv):
    """
    在標準 ManagerBasedRLEnv 基礎上，
    每個 step 額外計算五個 cost signal 並放進 extras["costs"]。

    extras["costs"] shape: [num_envs, 5]
    順序：
        [:, 0] = joint_pos_limit
        [:, 1] = joint_vel_limit
        [:, 2] = joint_torque_limit
        [:, 3] = body_contact（監控 .*_thigh）
        [:, 4] = base_orientation
    """

    def step(self, action: torch.Tensor):
        obs, reward, terminated, truncated, extras = super().step(action)
        asset = self.scene["robot"]
        #print(f"[DEBUG] total mass: {asset.data.default_mass.sum():.2f} kg")
        extras["costs"] = self._compute_costs()
        return obs, reward, terminated, truncated, extras

    def _compute_costs(self) -> torch.Tensor:
        asset_cfg = SceneEntityCfg("robot")
        contact_cfg = SceneEntityCfg("contact_forces", body_names=".*_thigh")  # ★ Go1
        costs = torch.stack([
            mdp.cost_joint_pos_limit(self, asset_cfg),
            mdp.cost_joint_vel_limit(self, asset_cfg),
            mdp.cost_front_joint_torque_limit(self, asset_cfg),  # ★ 前腳
            mdp.cost_rear_joint_torque_limit(self, asset_cfg),   # ★ 後腳
            mdp.cost_undesired_body_contact(self, contact_cfg),
            mdp.cost_base_orientation(self, asset_cfg),
        ], dim=1)
        return costs
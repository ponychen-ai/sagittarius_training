# SPDX-License-Identifier: BSD-3-Clause
"""
ALARM 版 ManagerBasedRLEnv

繼承 ManagerBasedRLEnv，override step() 讓它在
extras 裡多回傳 "costs" tensor，供 NP3O 使用。

放置位置：
  anymal_d/alarm_env.py   （直接覆蓋舊的）

v2 修正（其他跟舊版一樣）：
  1. body_contact 的 SceneEntityCfg 先 resolve 再用。
     舊版沒 resolve → body_ids 是 slice(None) = 全部 body（連腳都算），
     costs.py 裡的 `if sensor_cfg.body_ids is None` 判斷永遠不會成立（預設不是 None 而是 slice）。
  2. 要看哪些 body 改成從 env cfg 讀 (cost_contact_body_names)：
     ANYmal 沒設就用預設 ".*THIGH"；Sagittarius 在 sagittarius_env_cfg.py 設 ".*_HFE_Link"。
  3. cfg 只建立一次，不用每個 step 重建。
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp


class AlarmEnv(ManagerBasedRLEnv):
    """
    extras["costs"] shape: [num_envs, 5]
    順序：
        [:, 0] = joint_pos_limit
        [:, 1] = joint_vel_limit
        [:, 2] = joint_torque_limit
        [:, 3] = body_contact
        [:, 4] = base_orientation
    """

    def step(self, action: torch.Tensor):
        obs, reward, terminated, truncated, extras = super().step(action)
        extras["costs"] = self._compute_costs()
        return obs, reward, terminated, truncated, extras

    def _init_cost_cfgs(self):
        """第一次呼叫時建立並 resolve（把名字轉成 index）。"""
        self._cost_asset_cfg = SceneEntityCfg("robot")
        self._cost_asset_cfg.resolve(self.scene)

        names = getattr(self.cfg, "cost_contact_body_names", [".*THIGH"])
        self._cost_contact_cfg = SceneEntityCfg("contact_forces", body_names=names)
        self._cost_contact_cfg.resolve(self.scene)

        print("[AlarmEnv] body_contact cost bodies:", self._cost_contact_cfg.body_names)

    def _compute_costs(self) -> torch.Tensor:
        if not hasattr(self, "_cost_contact_cfg"):
            self._init_cost_cfgs()

        costs = torch.stack([
            mdp.cost_joint_pos_limit(self, self._cost_asset_cfg),            # c1
            mdp.cost_joint_vel_limit(self, self._cost_asset_cfg),            # c2
            mdp.cost_joint_torque_limit(self, self._cost_asset_cfg),         # c3
            mdp.cost_undesired_body_contact(self, self._cost_contact_cfg),   # c4
            mdp.cost_base_orientation(self, self._cost_asset_cfg),           # c5
        ], dim=1)  # [num_envs, 5]

        return costs
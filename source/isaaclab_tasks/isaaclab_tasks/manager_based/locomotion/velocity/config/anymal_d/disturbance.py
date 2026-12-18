"""
disturbance.py — 隨機推力干擾（抗干擾訓練用）

只挑一部分環境（env_fraction）當「被推組」，每隔幾秒隨機選 base 或上半身，
從隨機水平方向推一下（持續 0.1~0.3 秒），推完就放開。

放置位置：
    anymal_d/disturbance.py
"""
from __future__ import annotations

import math

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg


class RandomBodyPush(ManagerTermBase):
    """每個 step 被呼叫一次（interval=0），自己用計時器決定什麼時候推、推多久。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        p = cfg.params
        self.asset = env.scene[p["asset_cfg"].name]
        self.body_ids, self.body_names = self.asset.find_bodies(p["body_names"], preserve_order=True)
        n, d = env.num_envs, env.device
        # 固定一部分環境當「被推組」
        self.active = torch.rand(n, device=d) < p["env_fraction"]
        self.timer = torch.empty(n, device=d).uniform_(*p["interval_s"])   # 距離下一次推還有幾秒
        self.remain = torch.zeros(n, device=d)                               # 這次推還剩幾秒
        self.forces = torch.zeros(n, len(self.body_ids), 3, device=d)
        self.torques = torch.zeros_like(self.forces)
        self.body_scale = torch.tensor(p["body_scale"], device=d, dtype=torch.float)
        print(f"[RandomBodyPush] 被推的 body: {self.body_names}，被推組 {int(self.active.sum())}/{n} 個環境")

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self.forces[env_ids] = 0.0
        self.remain[env_ids] = 0.0

    def __call__(self, env, env_ids, asset_cfg: SceneEntityCfg, body_names, env_fraction,
                 interval_s, duration_s, force_range, body_scale, start_step):
        if env.common_step_counter < start_step:      # 前面先讓它學會走，再開始推
            return
        dt, d = env.step_dt, env.device
        self.timer -= dt
        self.remain -= dt

        # 1. 時間到的推力放開
        self.forces[self.remain <= 0] = 0.0

        # 2. 計時到了、而且是被推組的 → 推一下
        due = self.timer <= 0
        idx = (due & self.active).nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() > 0:
            k = idx.numel()
            b = torch.randint(0, len(self.body_ids), (k,), device=d)           # 推 base 還是上半身
            ang = torch.rand(k, device=d) * 2 * math.pi                          # 水平方向隨機
            vz = torch.empty(k, device=d).uniform_(-0.2, 0.2)                    # 一點點上下分量
            direc = torch.stack([torch.cos(ang), torch.sin(ang), vz], dim=-1)
            direc = direc / direc.norm(dim=-1, keepdim=True)
            mag = torch.empty(k, device=d).uniform_(*force_range) * self.body_scale[b]
            self.forces[idx] = 0.0
            self.forces[idx, b] = direc * mag.unsqueeze(-1)
            self.remain[idx] = torch.empty(k, device=d).uniform_(*duration_s)

        # 3. 重新抽下一次的間隔
        n_due = int(due.sum())
        if n_due > 0:
            self.timer[due] = torch.empty(n_due, device=d).uniform_(*interval_s)

        # 4. 每個 step 都把完整的力寫進去（全部環境、全部 body 一起寫，避免互相蓋掉）
        self.asset.set_external_force_and_torque(self.forces, self.torques, body_ids=self.body_ids)

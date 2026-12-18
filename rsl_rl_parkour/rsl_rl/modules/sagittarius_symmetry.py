"""
sagittarius_symmetry.py — 左右鏡像（y -> -y）的資料增強，給 NP3O 用

做法和 rsl_rl 的 symmetry data augmentation 一樣：每個 mini-batch 除了原本的樣本，
再加一份「左右鏡像」的樣本（觀測、action 都鏡像，advantage / return 照抄），
讓策略學到「左右對稱的情況要做左右對稱的動作」，就不會有固定往某一邊偏的習慣。

所有對照關係都從 Isaac Lab 環境自動讀出來，不用手寫：
  - 關節：名稱 FL<->FR、RL<->RR 互換；HAA（繞 x 轉）變號，HFE / KFE（繞 y 轉）不變號
  - 腳（body_incoming_wrench）：同樣左右互換；力 (fx, -fy, fz)、力矩 (-tx, ty, -tz)
  - 高度掃描：用每條射線的 (x, y) 位置，找 (x, -y) 的那一條
  - 向量：線速度 / 重力 (x, -y, z)；角速度 (-x, y, -z)；速度命令 (vx, -vy, -wz)

為什麼 HAA 變號、HFE/KFE 不變號：
  左右鏡像時，角速度這種「轉軸」向量的 x、z 分量會變號、y 分量不變。
  所以繞 x 軸轉的 HAA 角度要變號，繞 y 軸轉的 HFE / KFE 角度不變。
  你的 URDF 左右腳的軸都是正方向，限位也剛好呼應：FL_HAA [-15°, 180°]、FR_HAA [-180°, 15°]。
"""
from __future__ import annotations

import re

import torch

# 每個觀測項目：怎麼鏡像（"joint" / "foot_wrench" / "scan" / 符號向量 / "same"）
TERM_RULES = {
    "base_lin_vel": [1.0, -1.0, 1.0],
    "base_ang_vel": [-1.0, 1.0, -1.0],
    "projected_gravity": [1.0, -1.0, 1.0],
    "velocity_commands": [1.0, -1.0, -1.0],
    "joint_pos": "joint",
    "joint_vel": "joint",
    "joint_effort": "joint",
    "actions": "joint",
    "body_incoming_wrench": "foot_wrench",
    "height_scan": "scan",
    "base_pos_z": "same",
}
# explicit latent ê = (vx, vy, vz, 機身高度)
EXPLICIT_SIGNS = [1.0, -1.0, 1.0, 1.0]


def _lr_swap(name: str) -> str:
    """FL_xxx <-> FR_xxx，RL_xxx <-> RR_xxx"""
    m = re.match(r"^([FR])([LR])_(.*)$", name)
    if not m:
        raise ValueError(f"看不出 {name} 是哪一邊的腳（要像 FL_、FR_、RL_、RR_ 開頭）")
    side = "R" if m.group(2) == "L" else "L"
    return f"{m.group(1)}{side}_{m.group(3)}"


def _joint_sign(name: str) -> float:
    if "HAA" in name:
        return -1.0
    if "HFE" in name or "KFE" in name:
        return 1.0
    raise ValueError(f"不知道 {name} 鏡像時要不要變號（只認得 HAA / HFE / KFE）")


class LeftRightMirror:
    def __init__(self, joint_names, foot_names, scan_xy, layouts, history_len, explicit_dim, device):
        self.device = device
        self.history_len = history_len
        # 關節：mirrored[:, j] = sign[j] * x[:, perm[j]]
        self.j_perm = torch.tensor([joint_names.index(_lr_swap(n)) for n in joint_names], device=device)
        self.j_sign = torch.tensor([_joint_sign(n) for n in joint_names], device=device)
        # 腳
        self.f_perm = torch.tensor([foot_names.index(_lr_swap(n)) for n in foot_names], device=device) \
            if foot_names else None
        self.w_sign = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], device=device)
        # 高度掃描：找 (x, -y) 的射線
        self.s_perm = None
        if scan_xy is not None:
            xy = torch.as_tensor(scan_xy, dtype=torch.float32, device=device)
            target = xy * torch.tensor([1.0, -1.0], device=device)
            dist = torch.cdist(target, xy)
            self.s_perm = dist.argmin(dim=1)
            if dist.min(dim=1).values.max() > 1e-3:
                raise ValueError("高度掃描的射線不是左右對稱的，找不到鏡像的那一條")
        self.layouts = layouts            # {group: [(term, dim_per_frame, frames)]}
        self.e_sign = torch.tensor(EXPLICIT_SIGNS[:explicit_dim], device=device)
        self.vec_signs = {k: torch.tensor(v, device=device) for k, v in TERM_RULES.items() if isinstance(v, list)}

    # ------------------------------------------------------------------ 建立
    @staticmethod
    def from_env(env, alarm_encoder_cfg: dict, device) -> "LeftRightMirror":
        """從 Isaac Lab 環境讀關節順序、腳的順序、射線位置、每個觀測項目的維度"""
        uenv = env.unwrapped
        robot = uenv.scene["robot"]
        joint_names = list(robot.joint_names)
        if uenv.action_manager.total_action_dim != len(joint_names):
            raise ValueError("action 維度和關節數不同，這個鏡像只處理「每顆關節一個 action」的情況")
        om = uenv.observation_manager
        H = alarm_encoder_cfg.get("history_len", 20)
        layouts, foot_names, scan_xy = {}, None, None
        for group in ("policy", "privileged", "history"):
            names = om.active_terms[group]
            dims = om.group_obs_term_dim[group]
            cfgs = om._group_obs_term_cfgs[group]
            items = []
            for name, dim, tcfg in zip(names, dims, cfgs):
                if name not in TERM_RULES:
                    raise ValueError(f"觀測項目 {group}/{name} 沒有鏡像規則，請在 TERM_RULES 加上")
                total = int(torch.tensor(dim).prod())
                frames = H if (tcfg.history_length or 0) > 0 else 1
                items.append((name, total // frames, frames))
                if name == "body_incoming_wrench" and foot_names is None:
                    ids = tcfg.params["asset_cfg"].body_ids
                    ids = range(robot.num_bodies) if isinstance(ids, slice) else ids
                    foot_names = [robot.body_names[i] for i in ids]
                if name == "height_scan" and scan_xy is None:
                    sensor = uenv.scene.sensors[tcfg.params["sensor_cfg"].name]
                    scan_xy = sensor.ray_starts[0, :, :2].detach().cpu()
            layouts[group] = items
        m = LeftRightMirror(joint_names, foot_names, scan_xy, layouts, H,
                            alarm_encoder_cfg.get("explicit_dim", 4), device)
        m.print_summary(joint_names, foot_names)
        return m

    def print_summary(self, joint_names, foot_names):
        print("[symmetry] 左右鏡像對照：")
        for j, n in enumerate(joint_names):
            print(f"    {n:14s} <- {'-' if self.j_sign[j] < 0 else '+'}{joint_names[int(self.j_perm[j])]}")
        if foot_names:
            print(f"    腳: {foot_names} -> {[foot_names[int(i)] for i in self.f_perm]}")
        if self.s_perm is not None:
            print(f"    高度掃描: {len(self.s_perm)} 條射線，左右配對完成")
        for g, items in self.layouts.items():
            print(f"    {g}: {[(t, d) if n == 1 else (t, f'{d}x{n}') for t, d, n in items]}")

    # ------------------------------------------------------------------ 鏡像
    def _term(self, name, x):
        """x: [B, frames, dim]"""
        rule = TERM_RULES[name]
        if rule == "same":
            return x
        if rule == "joint":
            return x[..., self.j_perm] * self.j_sign
        if rule == "foot_wrench":
            B, F, D = x.shape
            w = x.view(B, F, -1, 6)[:, :, self.f_perm, :] * self.w_sign
            return w.reshape(B, F, D)
        if rule == "scan":
            return x[..., self.s_perm]
        return x * self.vec_signs[name]

    def group(self, group: str, x: torch.Tensor) -> torch.Tensor:
        out, i = [], 0
        B = x.shape[0]
        for name, dim, frames in self.layouts[group]:
            n = dim * frames
            chunk = x[:, i:i + n].reshape(B, frames, dim)   # 每一幀各自鏡像（history 是 term-major）
            out.append(self._term(name, chunk).reshape(B, n))
            i += n
        if i != x.shape[1]:
            raise ValueError(f"{group} 維度對不上：鏡像規則算出 {i}，實際 {x.shape[1]}")
        return torch.cat(out, dim=1)

    def actions(self, a: torch.Tensor) -> torch.Tensor:
        return a[..., self.j_perm] * self.j_sign

    def explicit(self, e: torch.Tensor) -> torch.Tensor:
        return e * self.e_sign
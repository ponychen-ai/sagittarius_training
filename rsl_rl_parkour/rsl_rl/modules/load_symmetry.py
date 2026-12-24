"""
load_symmetry.py — 左右鏡像（y -> -y）的對照表，給 LoadPPO（GRU 策略）用

規則和 sagittarius_symmetry.py（給 NP3O 用）相同，這裡多了負載相關的項目：
  - 負載狀態（critic）：位置、相對速度的 y 變號
  - 慣性標籤（估測器的監督目標、critic）：dcy、dIxy、dIyz 變號（剛好含一個 y 的項）
  - 腳的位置（critic）：左右腳互換，y 變號
每個觀測群組最後都變成「一個索引 + 一個正負號」：鏡像後 x' = x[..., perm] * sign。
"""
from __future__ import annotations

import torch
from tensordict import TensorDict

from rsl_rl.modules.sagittarius_symmetry import _joint_sign, _lr_swap

LABEL_SIGNS = [1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0]  # dm, dc xyz, dI xx yy zz, xy yz xz
LABEL_ORDER = ["dm", "dcx", "dcy", "dcz", "dIxx", "dIyy", "dIzz", "dIxy", "dIyz", "dIxz"]
# 固定排列的向量：只變號、不換位置
VECTOR_SIGNS = {
    "base_lin_vel": [1.0, -1.0, 1.0],
    "base_ang_vel": [-1.0, 1.0, -1.0],
    "projected_gravity": [1.0, -1.0, 1.0],
    "velocity_commands": [1.0, -1.0, -1.0],
    "base_pos_z": [1.0],
    # 在籃子裡, 質量, 位置 xyz, 相對速度 xyz, μ, 種類 one-hot(3)
    "load_truth": [1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    "inertia": LABEL_SIGNS,
    "inertia_truth": LABEL_SIGNS,
}
JOINT_TERMS = ("joint_pos", "joint_vel", "joint_effort", "actions")
FOOT_TERMS = {  # 每隻腳的分量：左右腳互換後再變號
    "body_incoming_wrench": [1.0, -1.0, 1.0, -1.0, 1.0, -1.0],  # 力 xyz、力矩 xyz
    "feet_pos": [1.0, -1.0, 1.0],
}


def _paired(names: list[str], signs: list[list[float]]) -> tuple[list[int], list[float]]:
    """左右互換的項目：names[i] 有 len(signs[i]) 個分量，回傳 (索引, 正負號)。"""
    k = len(signs[0])
    perm = [names.index(_lr_swap(n)) * k + j for n in names for j in range(k)]
    return perm, [s for row in signs for s in row]


def _scan_pairs(ray_xy: torch.Tensor) -> list[int]:
    """高度點：每條射線 (x, y) 找 (x, -y) 的那一條。"""
    d = torch.cdist(ray_xy * torch.tensor([1.0, -1.0]), ray_xy)
    if d.min(dim=1).values.max() > 1e-3:
        raise ValueError("高度點不是左右對稱的，找不到鏡像的那一點")
    return d.argmin(dim=1).tolist()


class LoadMirror:
    """obs(td)：鏡像整個觀測；actions(a)：鏡像動作。最後一維以外的形狀不限。"""

    def __init__(self, tables: dict[str, tuple[list[int], list[float]]], joints: tuple[list[int], list[float]], device):
        def to(t):
            return torch.tensor(t[0], device=device), torch.tensor(t[1], device=device)

        self.tables = {g: to(t) for g, t in tables.items()}
        self.joint = to(joints)

    def obs(self, obs: TensorDict) -> TensorDict:
        """只處理有對照表的群組（θ̂ 快取沒有表：鏡像的 θ̂ 要由鏡像那條 GRU 自己算）。"""
        out = {g: obs[g][..., p] * s for g, (p, s) in self.tables.items()}
        return TensorDict(out, batch_size=obs.batch_size, device=obs.device)

    def actions(self, a: torch.Tensor) -> torch.Tensor:
        return a[..., self.joint[0]] * self.joint[1]

    @staticmethod
    def from_env(env, device, label_names: list[str]) -> LoadMirror:
        """從 Isaac Lab 環境讀關節順序、腳的順序、射線位置，把每個觀測群組的對照表接起來。"""
        if list(label_names) != LABEL_ORDER:
            raise ValueError(f"鏡像規則只支援 simple 標籤 {LABEL_ORDER}，現在是 {label_names}")
        uenv = env.unwrapped
        robot, om = uenv.scene["robot"], uenv.observation_manager
        joint_names = list(robot.joint_names)
        action_term = uenv.action_manager.get_term(uenv.action_manager.active_terms[0])
        if list(action_term._joint_names) != joint_names:
            raise ValueError("動作的關節順序和機器人的關節順序不同，鏡像對照會錯")
        joints = _paired(joint_names, [[_joint_sign(n)] for n in joint_names])

        tables = {}
        for group, names in om.active_terms.items():
            perm, sign = [], []
            for name, dim, cfg in zip(names, om.group_obs_term_dim[group], om._group_obs_term_cfgs[group]):
                n = int(torch.tensor(dim).prod())
                if name in JOINT_TERMS:
                    p, s = joints
                elif name in FOOT_TERMS:
                    ids = cfg.params["asset_cfg"].body_ids
                    feet = [robot.body_names[i] for i in ids]
                    p, s = _paired(feet, [FOOT_TERMS[name]] * len(feet))
                elif name == "height_scan":
                    sensor = uenv.scene.sensors[cfg.params["sensor_cfg"].name]
                    p = _scan_pairs(sensor.ray_starts[0, :, :2].detach().cpu().float())
                    s = [1.0] * len(p)
                elif name in VECTOR_SIGNS:
                    s = VECTOR_SIGNS[name]
                    p = list(range(len(s)))
                else:
                    raise ValueError(f"觀測項目 {group}/{name} 沒有鏡像規則，請在 load_symmetry.py 加上")
                if len(p) != n:
                    raise ValueError(f"{group}/{name} 維度對不上：規則 {len(p)}，實際 {n}")
                perm += [len(sign) + i for i in p]
                sign += s
            tables[group] = (perm, sign)
        print("[load_symmetry] 關節對照：" + ", ".join(
            f"{n}<-{'-' if s < 0 else '+'}{joint_names[i]}" for n, i, s in zip(joint_names, *joints)))
        return LoadMirror(tables, joints, device)

"""
sagittarius_load_math.py — 背上負載環境用到的純數學（只依賴 torch，可以離線單元測試）

1. 慣性參數標籤（TRAINING_SPEC.md 1：θ̂ 的標籤）
   「機身 + 籃子 + 負載」相對「名目（機身 + 空籃子）」的慣性參數差，全部在機身（base_link）座標：
   - simple：[Δm, Δc(3), ΔI 對角(3), ΔI 非對角 xy/yz/xz]（I 對整體質心）
   - log_cholesky：LOAD Sec. III-C 的 10 維 [½·log m, 3 對角, 3 非對角, 3 維質心項]，取兩者之差
2. 負載在籃子座標的「半寬」（旋轉後的外接盒），用來量離護欄多遠
3. 撞護欄事件（接觸 → 離開 3 mm 以上 → 再接觸才算下一次）
"""

from __future__ import annotations

import torch

LABEL_NAMES = {
    "simple": ["dm", "dcx", "dcy", "dcz", "dIxx", "dIyy", "dIzz", "dIxy", "dIyz", "dIxz"],
    "log_cholesky": ["d_half_log_m", "d_d1", "d_d2", "d_d3", "d_s12", "d_s23", "d_s13", "d_t1", "d_t2", "d_t3"],
}

# 標籤 z-score 的固定常數 (平均, 標準差)：Sagittarius3/compute_label_norm.py 抽 20 萬組算出（規格 1）
LABEL_NORM = {
    "simple": (
        [3.43784, -0.0439, 0.00018, 0.01929, 0.0692, 0.12283, 0.09048, 0.00041, -0.00033, 0.0422],
        [4.4053, 0.06382, 0.04889, 0.03, 0.07946, 0.16638, 0.16118, 0.03787, 0.0312, 0.0577],
    ),
}


def skew_sq(r: torch.Tensor) -> torch.Tensor:
    """平行軸定理用的 (r·r)E − r rᵀ，r: (N, 3) → (N, 3, 3)。"""
    eye = torch.eye(3, device=r.device, dtype=r.dtype).expand(r.shape[0], 3, 3)
    return (r * r).sum(-1)[:, None, None] * eye - r[:, :, None] * r[:, None, :]


def combine_bodies(
    m1: torch.Tensor, c1: torch.Tensor, I1: torch.Tensor, m2: torch.Tensor, c2: torch.Tensor, I2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """兩個剛體合成一個（同一座標系）。I1、I2 是各自對自己質心的慣量，回傳的 I 對合成質心。

    m: (N,)，c: (N, 3)，I: (N, 3, 3)。m2 可以是 0（沒負載）。
    """
    m = m1 + m2
    c = (m1[:, None] * c1 + m2[:, None] * c2) / m[:, None]
    I = I1 + m1[:, None, None] * skew_sq(c1 - c) + I2 + m2[:, None, None] * skew_sq(c2 - c)
    return m, c, I


def log_cholesky_params(m: torch.Tensor, c: torch.Tensor, I_c: torch.Tensor) -> torch.Tensor:
    """慣性參數的 log-Cholesky 參數化（Rucker & Wensing 2022；LOAD 用的就是這個）。

    pseudo-inertia（對座標原點）J = [[Σ, h], [hᵀ, m]]，Σ = ½tr(I_o)E − I_o，h = m c，I_o 是對原點的慣量。
    J = U Uᵀ（U 上三角）→ [log U33(=½ log m), log U00, log U11, log U22, U01, U12, U02, U03, U13, U23]。
    """
    I_o = I_c + m[:, None, None] * skew_sq(c)
    eye = torch.eye(3, device=m.device, dtype=m.dtype).expand(m.shape[0], 3, 3)
    sigma = 0.5 * torch.diagonal(I_o, dim1=-2, dim2=-1).sum(-1)[:, None, None] * eye - I_o
    h = m[:, None] * c
    J = torch.zeros(m.shape[0], 4, 4, device=m.device, dtype=m.dtype)
    J[:, :3, :3] = sigma
    J[:, :3, 3] = h
    J[:, 3, :3] = h
    J[:, 3, 3] = m
    # 上三角分解：把順序反過來做下三角 Cholesky，再反回來
    flip = torch.arange(3, -1, -1, device=m.device)
    L, info = torch.linalg.cholesky_ex(J[:, flip][:, :, flip])
    U = L[:, flip][:, :, flip]
    params = torch.stack(
        [
            torch.log(U[:, 3, 3]),
            torch.log(U[:, 0, 0]),
            torch.log(U[:, 1, 1]),
            torch.log(U[:, 2, 2]),
            U[:, 0, 1],
            U[:, 1, 2],
            U[:, 0, 2],
            U[:, 0, 3],
            U[:, 1, 3],
            U[:, 2, 3],
        ],
        dim=-1,
    )
    # 非物理（J 不正定）的情況理論上不會出現；真的出現就給 0，避免 NaN 傳進網路
    return torch.where((info == 0)[:, None], params, torch.zeros_like(params))


def simple_params(m: torch.Tensor, c: torch.Tensor, I_c: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        [
            m[:, None],
            c,
            torch.stack([I_c[:, 0, 0], I_c[:, 1, 1], I_c[:, 2, 2]], dim=-1),
            torch.stack([I_c[:, 0, 1], I_c[:, 1, 2], I_c[:, 0, 2]], dim=-1),
        ],
        dim=-1,
    )


def inertia_label(
    label_type: str,
    m_base: torch.Tensor,
    c_base: torch.Tensor,
    I_base: torch.Tensor,
    m_load: torch.Tensor,
    c_load: torch.Tensor,
    I_load: torch.Tensor,
    m_nom: torch.Tensor,
    c_nom: torch.Tensor,
    I_nom: torch.Tensor,
) -> torch.Tensor:
    """θ 標籤 =（機身 + 負載）的參數 −（名目機身）的參數。全部在機身座標；I 都是對各自質心。"""
    m, c, I = combine_bodies(m_base, c_base, I_base, m_load, c_load, I_load)
    fn = {"simple": simple_params, "log_cholesky": log_cholesky_params}[label_type]
    return fn(m, c, I) - fn(m_nom, c_nom, I_nom)


def box_inertia(mass: torch.Tensor, size: tuple[float, float, float]) -> torch.Tensor:
    """實心長方體對質心的慣量（自身座標），回傳 (N, 3, 3)。"""
    x, y, z = size
    d = torch.tensor([y * y + z * z, x * x + z * z, x * x + y * y], device=mass.device, dtype=mass.dtype) / 12.0
    return torch.diag_embed(mass[:, None] * d)


def cylinder_inertia(mass: torch.Tensor, radius: float, length: float, axis: int) -> torch.Tensor:
    """實心圓柱對質心的慣量（自身座標，軸向 = axis），回傳 (N, 3, 3)。"""
    radial = (3 * radius * radius + length * length) / 12.0
    d = [radial, radial, radial]
    d[axis] = 0.5 * radius * radius
    d = torch.tensor(d, device=mass.device, dtype=mass.dtype)
    return torch.diag_embed(mass[:, None] * d)


def box_half_extents_in_frame(R: torch.Tensor, half_size: torch.Tensor) -> torch.Tensor:
    """旋轉後長方體在參考座標各軸的半寬：e_i = Σ_j |R_ij| h_j。R: (N,3,3)（物體 → 參考），half_size: (3,)。"""
    return (R.abs() * half_size[None, None, :]).sum(-1)


def cylinder_half_extents_in_frame(R: torch.Tensor, radius: float, half_length: float, axis: int) -> torch.Tensor:
    """旋轉後圓柱在參考座標各軸的半寬：e_i = |a_i|·L + r·sqrt(1 − a_i²)，a = 軸方向。"""
    a = R[:, :, axis]
    return a.abs() * half_length + radius * torch.sqrt(torch.clamp(1.0 - a * a, min=0.0))


def wall_gaps(pos_k: torch.Tensor, half_ext: torch.Tensor, inner_half: tuple[float, float]) -> torch.Tensor:
    """負載到四面護欄的距離（籃子座標，>0 代表沒碰到），順序 [+x, −x, +y, −y]，回傳 (N, 4)。"""
    hx, hy = inner_half
    return torch.stack(
        [
            hx - (pos_k[:, 0] + half_ext[:, 0]),
            (pos_k[:, 0] - half_ext[:, 0]) + hx,
            hy - (pos_k[:, 1] + half_ext[:, 1]),
            (pos_k[:, 1] - half_ext[:, 1]) + hy,
        ],
        dim=-1,
    )


WALL_NORMALS = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
"""四面護欄的「往外」方向（籃子座標 xy），和 wall_gaps 的順序相同。"""


def guardrail_events(
    gaps: torch.Tensor,
    vel_k_xy: torch.Tensor,
    armed: torch.Tensor,
    contact_gap: float,
    release_gap: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """撞護欄事件偵測（每面護欄各自計）。

    - 接觸：gap < contact_gap
    - armed：上一次接觸之後，曾經離開 release_gap 以上（一開始是 True）
    - 新事件 = 接觸 且 armed；事件發生後 armed = False，直到 gap > release_gap 才再變 True

    回傳 (events (N,4) bool, v_n (N,4) 朝護欄的法向速度 m/s, 新的 armed)。
    """
    contact = gaps < contact_gap
    events = contact & armed
    armed = torch.where(events, torch.zeros_like(armed), armed)
    armed = armed | (gaps > release_gap)
    normals = WALL_NORMALS.to(vel_k_xy.device, vel_k_xy.dtype)
    v_n = vel_k_xy @ normals.T
    return events, v_n, armed

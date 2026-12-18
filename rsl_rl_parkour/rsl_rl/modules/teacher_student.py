# SPDX-License-Identifier: BSD-3-Clause
"""
ALARM Teacher-Student Encoder 實作

修改重點：
  - TeacherEncoder 只輸出 i_t（32維 implicit）
    ẽ_t 改為直接從 privileged obs 切片取得：
      priv_obs[:, 0:3]     → base_lin_vel（3維）
      priv_obs[:, -1:] → base_pos_z（1維）
    合計 explicit_dim = 4，有明確物理意義
  - Student Encoder 輸出 ê_t（4維）+ î_t（32維）= 36維
  - Actor 輸入：45 + 4 + 32 = 81維
"""

from __future__ import annotations
import torch
import torch.nn as nn


def _build_mlp(
    input_dim: int,
    hidden_dims: list[int],
    output_dim: int,
    activation: str = "elu",
) -> nn.Sequential:
    act_fn = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh}[activation]
    layers = []
    in_dim = input_dim
    for h in hidden_dims:
        layers += [nn.Linear(in_dim, h), act_fn()]
        in_dim = h
    layers.append(nn.Linear(in_dim, output_dim))
    return nn.Sequential(*layers)


# ============================================================
# Teacher Encoder（只輸出 i_t，32維）
# ============================================================
class TeacherEncoder(nn.Module):
    """
    Teacher Encoder（TE）
    輸入：privileged obs（254維）
    輸出：i_t（32維 implicit）

    ★ ẽ_t 不再由 network 預測，改為直接從 privileged obs 切片：
        base_lin_vel : priv_obs[:, 0:3]
        base_pos_z   : priv_obs[:, -1:]
      合計 4維，有明確物理意義
    """

    def __init__(
        self,
        privileged_obs_dim: int,
        implicit_dim: int = 32,
        hidden_dims: list[int] = None,
        activation: str = "elu",
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128]
        self.implicit_dim = implicit_dim
        self.backbone = _build_mlp(privileged_obs_dim, hidden_dims, hidden_dims[-1], activation)
        self.implicit_head = nn.Linear(hidden_dims[-1], implicit_dim)

    def forward(self, privileged_obs: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(privileged_obs)
        return self.implicit_head(feat)  # i_t（32維）


# ============================================================
# Student Encoder（輸出 ê_t 4維 + î_t 32維）
# ============================================================
class StudentEncoder(nn.Module):
    """
    Student Encoder（SE）
    輸入：policy obs 歷史（20幀 × 45維 = 900維）
    輸出：
      ê_t：估計顯式狀態（4維，對應 base_lin_vel + base_pos_z）
      î_t：估計隱式 latent（32維）

    兩種模式（由 history_term_dims 決定）：

    ● 新版（history_term_dims 有給，例如 [3, 3, 3, 12, 12, 12]）
      1. 重排：Isaac Lab 的 history 是 term-major
           [ang_vel×20 | gravity×20 | cmd×20 | joint_pos×20 | joint_vel×20 | actions×20]
         先切開每一項、各自 view 成 (20, dim)，再沿最後一維接起來 → (20, 45)，
         這樣 LSTM 每個時間步看到的才是「同一幀」的完整 45 維觀測（最舊 → 最新）。
      2. 無狀態：每一步 LSTM 記憶都從 0 開始，跑完這 20 幀，取最後輸出。
         不在步與步之間帶記憶 → 不會重複看同一幀、也不會累積誤差，
         訓練 / 鏡像增強 / 部署三邊的算法完全一樣，ONNX 也不用 h_in / c_in。

    ● 舊版（history_term_dims=None，只為了能載入、播放、匯出舊的 checkpoint）
      直接 view(20, 45)（時間順序是亂的）+ 步與步之間帶 LSTM 記憶。新訓練不要用。
    """

    def __init__(
        self,
        obs_dim: int = 45,
        history_len: int = 20,
        explicit_dim: int = 4,    # ★ 4維
        implicit_dim: int = 32,
        lstm_hidden_dim: int = 256,
        lstm_num_layers: int = 1,
        hidden_dims: list[int] = None,
        activation: str = "elu",
        history_term_dims: list[int] | None = None,
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128]

        self.obs_dim = obs_dim
        self.history_len = history_len
        self.explicit_dim = explicit_dim
        self.implicit_dim = implicit_dim
        self.lstm_hidden_dim = lstm_hidden_dim
        self.lstm_num_layers = lstm_num_layers

        self.legacy = history_term_dims is None
        if self.legacy:
            print("[StudentEncoder] 警告：沒有設定 history_term_dims → 舊版模式（歷史順序錯亂 + 帶記憶），只該用在舊 checkpoint")
            self.history_term_dims = None
        else:
            self.history_term_dims = [int(d) for d in history_term_dims]
            if sum(self.history_term_dims) != obs_dim:
                raise ValueError(f"history_term_dims {self.history_term_dims} 加起來是 "
                                 f"{sum(self.history_term_dims)}，應該等於 obs_dim = {obs_dim}")

        self.lstm = nn.LSTM(
            input_size=obs_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_num_layers,
            batch_first=True,
        )
        self.explicit_head = _build_mlp(lstm_hidden_dim, hidden_dims, explicit_dim, activation)
        self.implicit_head = _build_mlp(lstm_hidden_dim, hidden_dims, implicit_dim, activation)

        # 只有舊版模式會用到
        self._hidden = None
        self._cell = None

    def to_frames(self, history_obs: torch.Tensor) -> torch.Tensor:
        """[B, H*45] → [B, H, 45]，第 k 個時間步 = 第 k 幀（最舊 → 最新）的完整觀測"""
        B = history_obs.shape[0]
        if self.legacy:
            return history_obs.view(B, self.history_len, self.obs_dim)
        parts = torch.split(history_obs, [d * self.history_len for d in self.history_term_dims], dim=-1)
        return torch.cat(
            [p.reshape(B, self.history_len, d) for p, d in zip(parts, self.history_term_dims)], dim=-1
        )

    def reset(self, dones: torch.Tensor) -> None:
        # 新版沒有跨步記憶，什麼都不用做
        if self.legacy and self._hidden is not None and dones.any():
            self._hidden[:, dones.bool(), :] = 0.0
            self._cell[:, dones.bool(), :] = 0.0

    def forward(
        self,
        history_obs: torch.Tensor,
        dones: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = history_obs.shape[0]
        x = self.to_frames(history_obs)

        if not self.legacy:
            lstm_out, _ = self.lstm(x)          # 記憶從 0 開始，跑完這 20 幀
            last_out = lstm_out[:, -1, :]
            return self.explicit_head(last_out), self.implicit_head(last_out)

        # ---------------- 舊版（保留原本行為，不要改） ----------------
        if self._hidden is None or self._hidden.shape[1] != batch_size:
            device = history_obs.device
            self._hidden = torch.zeros(self.lstm_num_layers, batch_size, self.lstm_hidden_dim, device=device)
            self._cell   = torch.zeros(self.lstm_num_layers, batch_size, self.lstm_hidden_dim, device=device)

        if dones is not None:
            self.reset(dones)

        lstm_out, (self._hidden, self._cell) = self.lstm(
            x, (self._hidden.detach().clone(), self._cell.detach().clone())
        )
        last_out = lstm_out[:, -1, :]
        return self.explicit_head(last_out), self.implicit_head(last_out)


# ============================================================
# Context Decoder
# ============================================================
class ContextDecoder(nn.Module):
    """
    輸入：i_t（32維）
    輸出：預測下一幀 policy obs（45維）
    """

    def __init__(
        self,
        implicit_dim: int = 32,
        obs_dim: int = 45,
        hidden_dims: list[int] = None,
        activation: str = "elu",
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 256]
        self.decoder = _build_mlp(implicit_dim, hidden_dims, obs_dim, activation)

    def forward(self, implicit: torch.Tensor) -> torch.Tensor:
        return self.decoder(implicit)


# ============================================================
# ALARMEncoderBundle
# ============================================================
class ALARMEncoderBundle(nn.Module):
    """
    整合 TeacherEncoder + StudentEncoder + ContextDecoder。

    ẽ_t 取法（在 np3o.py 的 _inject_latent 裡）：
      e_t = torch.cat([
          priv_obs[:, 0:3],      # base_lin_vel（3維）
          priv_obs[:, -1:],  # base_pos_z（1維）
      ], dim=-1)                 # [N, 4]

    Actor 輸入：policy_obs（45）+ e_mix（4）+ i_mix（32）= 81維
    """

    def __init__(
        self,
        privileged_obs_dim: int,
        policy_obs_dim: int = 45,
        history_len: int = 20,
        explicit_dim: int = 4,    # ★ 4維
        implicit_dim: int = 32,
        teacher_hidden: list[int] = None,
        student_lstm_hidden: int = 256,
        student_hidden: list[int] = None,
        decoder_hidden: list[int] = None,
        activation: str = "elu",
        history_term_dims: list[int] | None = None,   # 例如 [3, 3, 3, 12, 12, 12]；None = 舊版
    ) -> None:
        super().__init__()

        self.explicit_dim = explicit_dim
        self.implicit_dim = implicit_dim
        self.policy_obs_dim = policy_obs_dim
        self.history_len = history_len

        self.teacher = TeacherEncoder(
            privileged_obs_dim=privileged_obs_dim,
            implicit_dim=implicit_dim,
            hidden_dims=teacher_hidden or [256, 128],
            activation=activation,
        )
        self.student = StudentEncoder(
            obs_dim=policy_obs_dim,
            history_len=history_len,
            explicit_dim=explicit_dim,
            implicit_dim=implicit_dim,
            lstm_hidden_dim=student_lstm_hidden,
            hidden_dims=student_hidden or [256, 128],
            activation=activation,
            history_term_dims=history_term_dims,
        )
        self.decoder = ContextDecoder(
            implicit_dim=implicit_dim,
            obs_dim=policy_obs_dim,
            hidden_dims=decoder_hidden or [128, 256],
            activation=activation,
        )

    def mix(
        self,
        e_t: torch.Tensor,
        i_t: torch.Tensor,
        e_hat: torch.Tensor,
        i_hat: torch.Tensor,
        beta: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e_mixed = (1.0 - beta) * e_t + beta * e_hat
        i_mixed = (1.0 - beta) * i_t + beta * i_hat
        return e_mixed, i_mixed

    def compute_lreg(
        self,
        e_t: torch.Tensor,
        i_t: torch.Tensor,
        e_hat: torch.Tensor,
        i_hat: torch.Tensor,
        next_obs_pred: torch.Tensor,
        next_obs_gt: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        mse = nn.functional.mse_loss
        l_explicit = mse(e_hat, e_t.detach())
        l_implicit = mse(i_hat, i_t.detach())
        l_recons   = mse(next_obs_pred, next_obs_gt.detach())
        return {
            "lreg/explicit": l_explicit,
            "lreg/implicit": l_implicit,
            "lreg/recons":   l_recons,
            "lreg/total":    l_explicit + l_implicit + l_recons,
        }
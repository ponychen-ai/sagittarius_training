# SPDX-License-Identifier: BSD-3-Clause
"""
ALARM Teacher-Student Encoder 實作（原版）

TeacherEncoder 有 explicit_head + implicit_head，
輸出 ẽ_t（3維）+ i_t（32維）= 35維 latent。
Actor 輸入：45 + 35 = 80維。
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
# Teacher Encoder（輸出 ẽ_t 3維 + i_t 32維）
# ============================================================
class TeacherEncoder(nn.Module):
    """
    Teacher Encoder（TE）
    輸入：privileged obs（272維）
    輸出：
      ẽ_t：顯式狀態（3維，learned explicit）
      i_t：隱式 latent（32維）
    """

    def __init__(
        self,
        privileged_obs_dim: int,
        explicit_dim: int = 3,
        implicit_dim: int = 32,
        hidden_dims: list[int] = None,
        activation: str = "elu",
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128]

        self.explicit_dim = explicit_dim
        self.implicit_dim = implicit_dim

        self.backbone = _build_mlp(
            privileged_obs_dim, hidden_dims, hidden_dims[-1], activation
        )
        self.explicit_head = nn.Linear(hidden_dims[-1], explicit_dim)
        self.implicit_head = nn.Linear(hidden_dims[-1], implicit_dim)

    def forward(self, privileged_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(privileged_obs)
        explicit = self.explicit_head(feat)   # ẽ_t（3維）
        implicit = self.implicit_head(feat)   # i_t（32維）
        return explicit, implicit


# ============================================================
# Student Encoder（輸出 ê_t 3維 + î_t 32維）
# ============================================================
class StudentEncoder(nn.Module):
    """
    Student Encoder（SE）
    輸入：policy obs 歷史（20幀 × 45維 = 900維）
    輸出：
      ê_t：估計顯式狀態（3維）
      î_t：估計隱式 latent（32維）
    """

    def __init__(
        self,
        obs_dim: int = 45,
        history_len: int = 20,
        explicit_dim: int = 3,
        implicit_dim: int = 32,
        lstm_hidden_dim: int = 256,
        lstm_num_layers: int = 1,
        hidden_dims: list[int] = None,
        activation: str = "elu",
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

        self.lstm = nn.LSTM(
            input_size=obs_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_num_layers,
            batch_first=True,
        )
        self.explicit_head = _build_mlp(lstm_hidden_dim, hidden_dims, explicit_dim, activation)
        self.implicit_head = _build_mlp(lstm_hidden_dim, hidden_dims, implicit_dim, activation)

        self._hidden = None
        self._cell = None

    def reset(self, dones: torch.Tensor) -> None:
        if self._hidden is not None and dones.any():
            self._hidden[:, dones.bool(), :] = 0.0
            self._cell[:, dones.bool(), :] = 0.0

    def forward(
        self,
        history_obs: torch.Tensor,
        dones: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = history_obs.shape[0]
        x = history_obs.view(batch_size, self.history_len, self.obs_dim)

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
    整合 TeacherEncoder + StudentEncoder + ContextDecoder（原版）

    Actor 輸入：policy_obs（45）+ e_mix（3）+ i_mix（32）= 80維
    """

    def __init__(
        self,
        privileged_obs_dim: int,
        policy_obs_dim: int = 45,
        history_len: int = 20,
        explicit_dim: int = 3,
        implicit_dim: int = 32,
        teacher_hidden: list[int] = None,
        student_lstm_hidden: int = 256,
        student_hidden: list[int] = None,
        decoder_hidden: list[int] = None,
        activation: str = "elu",
    ) -> None:
        super().__init__()

        self.explicit_dim = explicit_dim
        self.implicit_dim = implicit_dim
        self.policy_obs_dim = policy_obs_dim
        self.history_len = history_len

        self.teacher = TeacherEncoder(
            privileged_obs_dim=privileged_obs_dim,
            explicit_dim=explicit_dim,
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
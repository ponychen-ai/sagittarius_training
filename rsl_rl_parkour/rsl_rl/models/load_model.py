# SPDX-License-Identifier: BSD-3-Clause
"""LOAD 式 actor（第一版，照 TRAINING_SPEC.md 第 1 節）。

    本體觀測 ──► 隱式 GRU(64) → MLP → z_Dyn (6)            ← PPO 梯度訓練
    本體觀測 ──► 顯式 GRU(64) → MLP → θ̂ (10) ──detach──┐    ← 監督式 MSE（LoadPPO 另外更新）
    高度點(特權) ─► MLP → z_Ter                          │
    [當下觀測, z_Dyn, θ̂, z_Ter] ──► MLP actor ─► 12 個關節目標角

- 兩個 GRU 不共享參數，也不共享 hidden state。hidden state 用 tuple (h_dyn, h_exp) 存，
  RolloutStorage 會把它當成「LSTM 的 (h, c)」一樣切 minibatch，所以兩個 GRU 的 hidden 維度要相同。
- θ̂ 預測的是「正規化後」的標籤（每一維各自用 running mean / std 正規化），送進 actor 前 detach。
- GRU 本身就有記憶，所以輸入只用「當下」的本體觀測，不另外疊歷史幀。
"""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import MLP, RNN, EmpiricalNormalization, HiddenState
from rsl_rl.utils import unpad_trajectories


class LoadActorModel(MLPModel):
    """LOAD 式 actor：隱式 GRU + 顯式 GRU（detach）+ 地形 MLP + MLP actor。"""

    is_recurrent: bool = True

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
        obs_normalization: bool = True,
        distribution_cfg: dict | None = None,
        # ---- LOAD 專用 ----
        rnn_obs_set: str = "proprio",
        terrain_obs_set: str = "terrain",
        explicit_target_set: str = "load_label",
        rnn_type: str = "gru",
        rnn_hidden_dim: int = 64,
        dyn_latent_dim: int = 6,
        dyn_mlp_hidden: tuple[int, ...] | list[int] = (64,),
        explicit_mlp_hidden: tuple[int, ...] | list[int] = (64,),
        terrain_latent_dim: int = 32,
        terrain_mlp_hidden: tuple[int, ...] | list[int] = (128, 64),
        explicit_names: list[str] | None = None,
    ) -> None:
        # 各輸入的群組與維度（要在 super().__init__ 之前算好，因為它會呼叫 _get_latent_dim）
        self.rnn_groups, self.rnn_obs_dim = self._dim_of(obs, obs_groups, rnn_obs_set)
        self.terrain_groups, self.terrain_obs_dim = self._dim_of(obs, obs_groups, terrain_obs_set)
        self.target_groups, self.explicit_dim = self._dim_of(obs, obs_groups, explicit_target_set)
        self.dyn_latent_dim = dyn_latent_dim
        self.terrain_latent_dim = terrain_latent_dim

        super().__init__(
            obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization, distribution_cfg
        )

        # 正規化：GRU 輸入、地形、顯式標籤各一個
        if obs_normalization:
            self.rnn_normalizer = EmpiricalNormalization(self.rnn_obs_dim)
            self.terrain_normalizer = EmpiricalNormalization(self.terrain_obs_dim)
        else:
            self.rnn_normalizer = nn.Identity()
            self.terrain_normalizer = nn.Identity()
        # 標籤一定要正規化（每一維量級差很多：質量是 kg，慣量是 0.01 kg·m²）；eps 給小一點
        self.target_normalizer = EmpiricalNormalization(self.explicit_dim, eps=1e-4)

        # 隱式分支（PPO 梯度）
        self.rnn_dyn = RNN(self.rnn_obs_dim, rnn_hidden_dim, 1, rnn_type)
        self.dyn_head = MLP(rnn_hidden_dim, dyn_latent_dim, dyn_mlp_hidden, activation)
        # 顯式分支（監督式，送進 actor 前 detach）
        self.rnn_exp = RNN(self.rnn_obs_dim, rnn_hidden_dim, 1, rnn_type)
        self.exp_head = MLP(rnn_hidden_dim, self.explicit_dim, explicit_mlp_hidden, activation)
        # 地形編碼
        self.terrain_encoder = MLP(self.terrain_obs_dim, terrain_latent_dim, terrain_mlp_hidden, activation)

        self.explicit_names = explicit_names or [f"dim{i}" for i in range(self.explicit_dim)]
        # 最近一次 forward 的顯式預測（正規化空間，帶梯度），LoadPPO 用它算監督損失
        self.explicit_pred: torch.Tensor | None = None

    # ------------------------------------------------------------------ 前向
    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        batch_mode = masks is not None
        h_dyn, h_exp = (None, None) if hidden_state is None else (hidden_state[0], hidden_state[1])

        # GRU 吃「填充過」的序列（batch mode）或單步（rollout）；輸出已經去掉填充
        rnn_in = self.rnn_normalizer(self._cat(obs, self.rnn_groups))
        z_dyn = self.dyn_head(self.rnn_dyn(rnn_in, masks, h_dyn).squeeze(0))
        theta = self.exp_head(self.rnn_exp(rnn_in, masks, h_exp).squeeze(0))
        self.explicit_pred = theta

        # 非遞迴的部分要先去掉填充
        flat_obs = unpad_trajectories(obs, masks) if batch_mode else obs
        x = self.obs_normalizer(self._cat(flat_obs, self.obs_groups))
        z_ter = self.terrain_encoder(self.terrain_normalizer(self._cat(flat_obs, self.terrain_groups)))

        return torch.cat([x, z_dyn, theta.detach(), z_ter], dim=-1)

    def explicit_target(self, obs: TensorDict, masks: torch.Tensor | None = None) -> torch.Tensor:
        """正規化後的顯式標籤（和 explicit_pred 對齊；不更新統計量）。"""
        flat_obs = unpad_trajectories(obs, masks) if masks is not None else obs
        return self.target_normalizer(self._cat(flat_obs, self.target_groups))

    def explicit_denormalize_scale(self) -> torch.Tensor:
        """把正規化空間的誤差換回原單位用的倍率（std + eps）。"""
        return self.target_normalizer.std + self.target_normalizer.eps

    # ------------------------------------------------------------------ 參數分組
    def explicit_parameters(self):
        """顯式分支的參數（只由監督損失更新）。"""
        return list(self.rnn_exp.parameters()) + list(self.exp_head.parameters())

    def policy_parameters(self):
        """其餘參數（PPO 更新）。"""
        exp_ids = {id(p) for p in self.explicit_parameters()}
        return [p for p in self.parameters() if id(p) not in exp_ids]

    # ------------------------------------------------------------------ 正規化
    def update_normalization(self, obs: TensorDict) -> None:
        if self.obs_normalization:
            self.obs_normalizer.update(self._cat(obs, self.obs_groups))  # type: ignore
            self.rnn_normalizer.update(self._cat(obs, self.rnn_groups))  # type: ignore
            self.terrain_normalizer.update(self._cat(obs, self.terrain_groups))  # type: ignore
        self.target_normalizer.update(self._cat(obs, self.target_groups))

    # ------------------------------------------------------------------ hidden state
    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        if hidden_state is None:
            self.rnn_dyn.reset(dones, None)
            self.rnn_exp.reset(dones, None)
        else:
            self.rnn_dyn.reset(dones, hidden_state[0])
            self.rnn_exp.reset(dones, hidden_state[1])

    def get_hidden_state(self) -> HiddenState:
        # 第一次 act 之前兩個都是 None；RolloutStorage 遇到 None 會跳過（等同全 0）
        if self.rnn_dyn.hidden_state is None or self.rnn_exp.hidden_state is None:
            return None
        return (self.rnn_dyn.hidden_state, self.rnn_exp.hidden_state)  # type: ignore

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        self.rnn_dyn.detach_hidden_state(dones)
        self.rnn_exp.detach_hidden_state(dones)

    # ------------------------------------------------------------------ 匯出
    def as_jit(self) -> nn.Module:
        raise NotImplementedError("LoadActorModel 的 JIT/ONNX 匯出還沒做（部署階段再補）。")

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        raise NotImplementedError("LoadActorModel 的 JIT/ONNX 匯出還沒做（部署階段再補）。")

    # ------------------------------------------------------------------ 小工具
    def _get_latent_dim(self) -> int:
        return self.obs_dim + self.dyn_latent_dim + self.explicit_dim + self.terrain_latent_dim

    @staticmethod
    def _cat(obs: TensorDict, groups: list[str]) -> torch.Tensor:
        return torch.cat([obs[g] for g in groups], dim=-1)

    @staticmethod
    def _dim_of(obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str) -> tuple[list[str], int]:
        if obs_set not in obs_groups:
            raise ValueError(f"LoadActorModel 需要 obs_groups['{obs_set}']，目前只有 {list(obs_groups)}")
        groups = obs_groups[obs_set]
        return groups, sum(obs[g].shape[-1] for g in groups)

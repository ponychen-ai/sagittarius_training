# SPDX-License-Identifier: BSD-3-Clause
"""
Normalized Penalized Proximal Policy Optimization (NP3O)
實作參考：
  - ALARM 論文 (Zhou et al., 2025) 公式 (5)(6)(7)(8)
  - P3O 論文 (Zhang et al., 2022)

繼承自 IsaacLab 的 PPO，只新增 cost 相關邏輯，
原本的 reward PPO 流程完全不動。

使用方式：
  把這個檔案放到：
  rsl_rl/algorithms/np3o.py

  在 rsl_rl/algorithms/__init__.py 加上：
  from .np3o import NP3O
"""

from __future__ import annotations

import torch
import torch.nn as nn
from itertools import chain
from tensordict import TensorDict

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.env import VecEnv
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_callable, resolve_obs_groups, resolve_optimizer
from rsl_rl.modules.teacher_student import ALARMEncoderBundle

# ===== 小步更新排程（stable update schedule）=====
# 條件：iteration >= start_iter 且（require_beta_full 時）beta 已經到 1
# 條件成立後，在 ramp_iters 輪內把下面三個值從「原本設定」線性換到「目標值」
STABLE_SCHED = {
    "enable": True,
    "start_iter": 5000,          # 至少練到第幾輪才開始
    "require_beta_full": True,   # 還要等 beta = 1（學生完全接手）
    "ramp_iters": 1000,          # 花幾輪慢慢切換
    "desired_kl_to": 0.005,      # 原本 0.01
    "entropy_coef_to": 0.005,    # 原本 0.01
    "lr_cap_to": 3.0e-4,         # adaptive 學習率的上限（原本 1e-2）
}


class NP3O(PPO):
    """Normalized Penalized Proximal Policy Optimization (NP3O).

    在標準 PPO 的基礎上加入多個安全約束（cost constraints）。
    對應 ALARM 論文公式 (5)：

        L_NP3O(θ) = L̃CLIP_R(θ) - Σᵢ κᵢ · max(0, L̃VIOL_Cᵢ(θ))

    其中：
        L̃VIOL_Cᵢ(θ) = L̃CLIP_Cᵢ(θ) + (1-γ)(JCᵢ(πθ) - εᵢ) + μCᵢ/σCᵢ

    ALARM 用到的五個 cost（對應 env 回傳的 extras["costs"]）：
        cost_0: 關節位置超限
        cost_1: 關節速度超限
        cost_2: 關節扭矩超限
        cost_3: 非預期的身體碰撞
        cost_4: 姿態 / 重心高度違規
    """

    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        cost_critics: list[MLPModel],   # ★ 每個 constraint 一個 cost critic
        storage: RolloutStorage,
        # NP3O 新增參數
        cost_names: list[str] | None = None,       # 每個 cost 的名稱（log 用）
        cost_limits: list[float] | None = None,    # εᵢ：每個 cost 的上限閾值
        cost_penalty_weights: list[float] | None = None,  # κᵢ：每個 cost 的懲罰係數
        cost_warmup_steps:int =  500,
        cost_ramp_steps: int = 400,              # cost 從 0 加到全強度要幾輪
        # ALARM encoder 參數
        alarm_encoder_cfg: dict | None = None,
        # Adaptive β 參數
        beta_delta: float = 0.005,        # β 每次增加的步長
        beta_terrain_threshold: int = 5,  # 老師需要達到的地形等級門檻
        # 左右對稱資料增強（sagittarius_symmetry.LeftRightMirror；None = 不用）
        lr_mirror=None,
        # 繼承自 PPO 的所有參數
        **ppo_kwargs,
    ) -> None:
        # 先初始化 PPO 的所有東西
        super().__init__(actor, critic, storage, **ppo_kwargs)

        # ---- Cost Critic 設定 ----
        self.num_costs = len(cost_critics)
        self.cost_critics = nn.ModuleList([c.to(self.device) for c in cost_critics])

        # 把 cost critics 的參數也加進 optimizer
        # 注意：用同一個 optimizer 統一管理
        # self.optimizer = resolve_optimizer(ppo_kwargs.get("optimizer", "adam"))(
        #     chain(
        #         self.actor.parameters(),
        #         self.critic.parameters(),
        #         *[cc.parameters() for cc in self.cost_critics],
        #     ),
        #     lr=ppo_kwargs.get("learning_rate", 1e-3),
        # )
        # 把 cost critics 加進 PPO 已建好的 optimizer
        for cc in self.cost_critics:
            self.optimizer.add_param_group({"params": cc.parameters()})

        # cost optimizer 獨立（不動 actor/critic）
        self.cost_optimizer = torch.optim.Adam(
            chain(*[cc.parameters() for cc in self.cost_critics]),
            lr=ppo_kwargs.get("learning_rate", 1e-3),
        )
        # ---- NP3O 超參數 ----
        # 預設名稱
        self.cost_names = cost_names or [f"cost_{i}" for i in range(self.num_costs)]
        # εᵢ：cost 的上限，預設 25（P3O 論文預設值）
        self.cost_limits = cost_limits or [25.0] * self.num_costs
        # κᵢ：懲罰係數，預設 1.0
        self.cost_penalty_weights = cost_penalty_weights or [1.0] * self.num_costs

        # ---- Cost 緩衝區 ----
        # 用來存每個 step 的 cost 值（類似 rewards buffer）
        # shape: [num_steps, num_envs, num_costs]
        num_steps = storage.num_transitions_per_env
        num_envs = storage.num_envs  # type: ignore
        self.cost_buffer = torch.zeros(num_steps, num_envs, self.num_costs, device=self.device)
        # cost value estimates（每個 cost critic 的輸出）
        self.cost_values = torch.zeros(num_steps, num_envs, self.num_costs, device=self.device)
        # cost returns & advantages（GAE）
        self.cost_returns = torch.zeros(num_steps, num_envs, self.num_costs, device=self.device)
        self.cost_advantages = torch.zeros(num_steps, num_envs, self.num_costs, device=self.device)

        # 滾動平均 JCᵢ（用來計算 L̃VIOL 裡的 (1-γ)(JCᵢ - εᵢ) 項）
        self.mean_cost_returns = torch.zeros(self.num_costs, device=self.device)

        # 追蹤當前 step 在 buffer 的位置
        self._step_idx = 0
        self.current_learning_iteration = 0
        self.cost_warmup_steps = cost_warmup_steps
        self.cost_ramp_steps = max(1, cost_ramp_steps)

        # ---- ALARM Teacher-Student Encoder ----
        self.beta = 0.0  # 初始完全用 teacher
        self.beta_delta = beta_delta
        self.beta_terrain_threshold = beta_terrain_threshold
        self.prev_hae = None  # 上一個 iteration 的 HAE

        if alarm_encoder_cfg is not None:
            self.encoder_bundle = ALARMEncoderBundle(
                **alarm_encoder_cfg
            ).to(self.device)
            self.encoder_optimizer = torch.optim.Adam(
                self.encoder_bundle.parameters(),
                lr=ppo_kwargs.get("learning_rate", 1e-3),
            )
            self._policy_obs_dim = alarm_encoder_cfg.get("policy_obs_dim", 45)
        else:
            self.encoder_bundle = None
            self.encoder_optimizer = None
            self._policy_obs_dim = 45

        # ---- 左右對稱資料增強 ----
        self.lr_mirror = lr_mirror
        if lr_mirror is not None:
            print("[NP3O] 左右對稱資料增強：開啟（每個 mini-batch 多一份鏡像樣本）")

        # 用來存下一幀 obs（Lrecons 需要）
        self._next_policy_obs = None
        self._current_terrain_level = 0.0
    # =========================================================
    # Override act()：額外記錄 cost values
    # =========================================================
    def act(self, obs: TensorDict) -> torch.Tensor:
        #obs = self._inject_latent(obs)
        actions = super().act(obs)  # ← 現在 actor 會用含 latent 的 obs

        # cost critic
        with torch.inference_mode():
            for i, cost_critic in enumerate(self.cost_critics):
                self.cost_values[self._step_idx, :, i] = cost_critic(obs).squeeze(-1)

        return actions

    # =========================================================
    # Override process_env_step()：額外記錄 costs
    # =========================================================
    def process_env_step(
        self,
        obs: TensorDict,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extras: dict[str, torch.Tensor],
    ) -> None:
        """Record one environment step（含 cost signals）."""
        # 先讓 PPO 處理 reward 的部分
        
        super().process_env_step(obs, rewards, dones, extras)
        # 存下一幀 policy obs（用於 Lrecons）
        if self.encoder_bundle is not None:
            self._next_policy_obs = obs.get("policy", None)
            # 從 extras 讀取 terrain level
            if "log" in extras and "Curriculum/terrain_levels" in extras["log"]:
                val = extras["log"]["Curriculum/terrain_levels"]
                self.current_terrain_level = float(val.mean()) if hasattr(val, 'mean') else float(val)
        # 讀取 env 回傳的 costs
        # env 需要在 extras["costs"] 裡放一個 shape [num_envs, num_costs] 的 tensor
        if "costs" in extras:
            costs = extras["costs"].to(self.device)  # [num_envs, num_costs]
            self.cost_buffer[self._step_idx] = costs
        else:
            # 如果 env 還沒回傳 costs，先填 0（相容舊環境）
            self.cost_buffer[self._step_idx] = 0.0

        self._step_idx = (self._step_idx + 1) % self.cost_buffer.shape[0]

    # =========================================================
    # Override compute_returns()：額外計算 cost GAE
    # =========================================================
    def compute_returns(self, obs: TensorDict) -> None:
        """Compute reward returns + cost returns（GAE for each cost）."""
        # 先讓 PPO 計算 reward 的 GAE
        #obs = self._inject_latent(obs) 
        super().compute_returns(obs)

        # 計算每個 cost 的 GAE
        with torch.inference_mode():
            for i, cost_critic in enumerate(self.cost_critics):
                last_cost_values = cost_critic(obs).squeeze(-1)  # [num_envs]

                cost_advantage = torch.zeros_like(last_cost_values)
                for step in reversed(range(self.storage.num_transitions_per_env)):
                    next_cost_values = (
                        last_cost_values
                        if step == self.storage.num_transitions_per_env - 1
                        else self.cost_values[step + 1, :, i]
                    )
                    next_is_not_terminal = 1.0 - self.storage.dones[step].float().squeeze(-1)
                    # TD error for cost
                    delta = (
                        self.cost_buffer[step, :, i]
                        + next_is_not_terminal * self.gamma * next_cost_values
                        - self.cost_values[step, :, i]
                    )
                    cost_advantage = delta + next_is_not_terminal * self.gamma * self.lam * cost_advantage
                    self.cost_returns[step, :, i] = cost_advantage + self.cost_values[step, :, i]

                self.cost_advantages[:, :, i] = self.cost_returns[:, :, i] - self.cost_values[:, :, i]

        # 更新滾動平均的 JCᵢ（用全 buffer 的 cost returns 平均）
        self.mean_cost_returns = self.cost_returns.mean(dim=(0, 1))  # [num_costs]

    # =========================================================
    # Override update()：NP3O loss
    # =========================================================
    def _apply_stable_schedule(self) -> None:
        sc = STABLE_SCHED
        if not hasattr(self, "_sched_init"):
            self._sched_init = True
            self._kl0, self._ent0, self._cap0 = self.desired_kl, self.entropy_coef, 1e-2
            self._sched_t0 = None
            self._sched_f = 0.0
            self._lr_cap = self._cap0
        if not sc["enable"] or self.desired_kl is None:
            return
        it = self.current_learning_iteration
        ready = it >= sc["start_iter"] and (self.beta >= 1.0 or not sc["require_beta_full"])
        if ready and self._sched_t0 is None:
            self._sched_t0 = it
            print(f"[NP3O] 第 {it} 輪開始切換到小步更新（{sc['ramp_iters']} 輪內完成）")
        if self._sched_t0 is not None:
            self._sched_f = min(1.0, (it - self._sched_t0) / max(1, sc["ramp_iters"]))
        f = self._sched_f
        self.desired_kl = (1 - f) * self._kl0 + f * sc["desired_kl_to"]
        self.entropy_coef = (1 - f) * self._ent0 + f * sc["entropy_coef_to"]
        self._lr_cap = (1 - f) * self._cap0 + f * sc["lr_cap_to"]
        if self.learning_rate > self._lr_cap:
            self.learning_rate = self._lr_cap
            for g in self.optimizer.param_groups:
                g["lr"] = self.learning_rate

    def _np3o_mini_batch_generator(self, num_mini_batches: int, num_epochs: int):
        """和 RolloutStorage.mini_batch_generator 一樣，但同一組打亂的 index 也拿來切 cost advantage / return

        原本的寫法是 storage 的 mini-batch（打亂順序）配上 cost advantage 依原順序切一段，
        兩邊的樣本對不起來，cost 那一項等於拿別人的 advantage 在算。
        """
        st = self.storage
        batch_size = st.num_envs * st.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        indices = torch.randperm(num_mini_batches * mini_batch_size, requires_grad=False, device=self.device)
        observations = st.observations.flatten(0, 1)
        actions = st.actions.flatten(0, 1)
        values = st.values.flatten(0, 1)
        returns = st.returns.flatten(0, 1)
        old_actions_log_prob = st.actions_log_prob.flatten(0, 1)
        advantages = st.advantages.flatten(0, 1)
        old_distribution_params = tuple(p.flatten(0, 1) for p in st.distribution_params)
        cost_adv = self.cost_advantages.flatten(0, 1)   # [T*N, num_costs]，和上面同樣的 (step, env) 順序
        cost_ret = self.cost_returns.flatten(0, 1)
        for _ in range(num_epochs):
            for i in range(num_mini_batches):
                batch_idx = indices[i * mini_batch_size:(i + 1) * mini_batch_size]
                batch = RolloutStorage.Batch(
                    observations=observations[batch_idx],
                    actions=actions[batch_idx],
                    values=values[batch_idx],
                    advantages=advantages[batch_idx],
                    returns=returns[batch_idx],
                    old_actions_log_prob=old_actions_log_prob[batch_idx],
                    old_distribution_params=tuple(p[batch_idx] for p in old_distribution_params),
                )
                batch.cost_advantages = cost_adv[batch_idx]
                batch.cost_returns = cost_ret[batch_idx]
                yield batch

    def _augment_batch_lr(self, batch, original_batch_size: int) -> None:
        """在 batch 後面接一份左右鏡像的樣本（和 rsl_rl 的 symmetry data augmentation 同一個做法）

        actor 的輸入是 [policy obs 45, ê 4, î 32]：
          - policy obs 和 ê 有明確的物理意義，直接照規則鏡像
          - î 是網路自己學的 latent，沒辦法直接鏡像 -> 把 privileged / history 先鏡像，
            再丟進 teacher / student 重新算一次，照目前的 beta 混合（和 rollout 時一樣）
            student 的 LSTM 這裡從 0 記憶開始算（新版 rollout 也是每步從 0 開始，所以完全一致；
            舊版 rollout 帶著上一步的記憶，這裡只是近似）
        """
        m = self.lr_mirror
        obs = batch.observations
        P = self._policy_obs_dim
        bundle = self.encoder_bundle
        with torch.no_grad():
            priv_m = m.group("privileged", obs["privileged"])
            hist_m = m.group("history", obs["history"])
            pol = obs["policy"]
            parts = [m.group("policy", pol[:, :P])]
            if bundle is not None:
                ne = bundle.explicit_dim
                parts.append(m.explicit(pol[:, P:P + ne]))
                st = bundle.student
                # 分段算：一次把 2 萬多筆 x 20 幀丟進 LSTM 要 2 GB 以上的顯存（3060 會爆），每段 4096 筆就夠省
                i_list = []
                for k in range(0, hist_m.shape[0], 4096):
                    h_k = hist_m[k:k + 4096]
                    out, _ = st.lstm(st.to_frames(h_k))   # 先重排成 (20 幀, 45)，記憶從 0 開始
                    i_hat = st.implicit_head(out[:, -1, :])
                    i_t = bundle.teacher(priv_m[k:k + 4096]) if self.beta < 1.0 else i_hat
                    i_list.append((1.0 - self.beta) * i_t + self.beta * i_hat)
                    del out
                parts.append(torch.cat(i_list, dim=0))
            obs_m = obs.clone()
            obs_m["policy"] = torch.cat(parts, dim=-1)
            obs_m["privileged"] = priv_m
            obs_m["history"] = hist_m
        batch.observations = torch.cat([obs, obs_m], dim=0)
        batch.actions = torch.cat([batch.actions, m.actions(batch.actions)], dim=0)
        # 鏡像樣本的 advantage、return、舊的 log prob 照抄原本的（假設最佳策略是對稱的）
        batch.old_actions_log_prob = batch.old_actions_log_prob.repeat(2, *[1] * (batch.old_actions_log_prob.dim() - 1))
        batch.advantages = batch.advantages.repeat(2, *[1] * (batch.advantages.dim() - 1))
        batch.returns = batch.returns.repeat(2, *[1] * (batch.returns.dim() - 1))
        batch.values = batch.values.repeat(2, *[1] * (batch.values.dim() - 1))

    @torch.no_grad()
    def _compute_delta_hae(self, chunk: int = 16384) -> float:
        """ΔHAE = mean((r − 1)·Ã_R) − Σ κᵢ · mean((r − 1)·Ã_Cᵢ)

        r 用「更新後的 actor」在這一輪 rollout 資料上重新算 log prob，除以收資料時的 log prob。
        Ã_R、Ã_Cᵢ 都用整份 buffer 正規化（平均 0、標準差 1），和論文式 12 一樣。
        只用原本的樣本（不含左右鏡像），分段算省顯存。
        """
        st = self.storage
        obs = st.observations.flatten(0, 1)
        actions = st.actions.flatten(0, 1)
        old_logp = st.actions_log_prob.flatten(0, 1).squeeze(-1)
        adv_r = st.advantages.flatten(0, 1).squeeze(-1)
        adv_r = (adv_r - adv_r.mean()) / (adv_r.std() + 1e-8)
        adv_c = self.cost_advantages.flatten(0, 1)                                   # [T*N, num_costs]
        adv_c = (adv_c - adv_c.mean(dim=0)) / (adv_c.std(dim=0) + 1e-8)
        kappa = torch.as_tensor(self.cost_penalty_weights, device=adv_c.device, dtype=adv_c.dtype)
        hae = adv_r - (adv_c * kappa).sum(dim=-1)                                     # 每筆樣本的 Ã_R − Σκ Ã_C

        total = 0.0
        for k in range(0, actions.shape[0], chunk):
            self.actor(obs[k:k + chunk], stochastic_output=True)
            new_logp = self.actor.get_output_log_prob(actions[k:k + chunk]).view(-1)
            ratio = torch.exp(new_logp - old_logp[k:k + chunk])
            total += ((ratio - 1.0) * hae[k:k + chunk]).sum().item()
        return total / actions.shape[0]

    def update(self) -> dict[str, float]:
        """Run NP3O optimization epochs."""
        self._apply_stable_schedule()
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_cost_losses = [0.0] * self.num_costs   
        mean_cost_value_losses = [0.0] * self.num_costs
        mean_lreg_explicit = 0.0
        mean_lreg_implicit = 0.0
        mean_lreg_recons = 0.0
        flat_cost_adv = self.cost_advantages.view(-1, self.num_costs)  # [T*N, num_costs]
        flat_cost_ret = self.cost_returns.view(-1, self.num_costs)
        batch_offset = 0
        total_flat = flat_cost_adv.shape[0]
        # Mini-batch generator（跟 PPO 一樣）
        if self.actor.is_recurrent or self.critic.is_recurrent:
            raise NotImplementedError("NP3O 的 cost advantage 對齊目前只支援非 recurrent 的 actor / critic")
        generator = self._np3o_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        print(f"flat_cost_adv shape: {flat_cost_adv.shape}")
        print(f"flat_cost_ret shape: {flat_cost_ret.shape}")
        print(f"cost_advantages shape: {self.cost_advantages.shape}")
        # recurrent mini-batch 的 batch size 計算方式不同
        
        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]
            if self.actor.is_recurrent:
                num_envs_per_batch = self.storage.num_envs // self.num_mini_batches
            else:
                num_envs_per_batch = original_batch_size
            # ---- 標準 PPO 的部分（reward）----
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (
                        batch.advantages.std() + 1e-8
                    )

            # ---- 左右對稱資料增強：batch 變成 [原本, 鏡像]，後面只有 PPO 的部分用到鏡像樣本 ----
            if self.lr_mirror is not None:
                self._augment_batch_lr(batch, original_batch_size)

            # 重新計算 log prob 和 entropy
            self.actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(
                batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1]
            )
            entropy = self.actor.output_entropy[:original_batch_size]
            distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)

            # Adaptive learning rate（跟 PPO 一樣）
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)
                    kl_mean = torch.mean(kl)
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-4, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(getattr(self, '_lr_cap', 1e-2), self.learning_rate * 1.5)
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # ---- L̃CLIP_R：reward surrogate loss（公式 7）----
            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))

            # 正規化 reward advantage（μR, σR）
            adv_r = batch.advantages
           #adv_r_norm = (adv_r - adv_r.mean()) / (adv_r.std() + 1e-8)

            surrogate_r = -torch.squeeze(adv_r) * ratio
            surrogate_r_clipped = -torch.squeeze(adv_r) * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
            surrogate_loss = torch.max(surrogate_r, surrogate_r_clipped).mean()  # L̃CLIP_R

            # ---- Reward value loss ----
            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            # ---- NP3O：cost constraint terms（公式 5, 6, 8）----
            # 取出當前 mini-batch 對應的 cost advantages 和 returns
            # batch 的 indices 需要從 storage 取出，這裡用簡化版（flat index）
            batch_idx = slice(0, original_batch_size)  # 簡化處理

            total_cost_penalty = torch.tensor(0.0, device=self.device)
            cost_value_loss_total = torch.tensor(0.0, device=self.device)

            # ===== 第一段：只算 reward 相關的東西 =====
            for i, cost_critic in enumerate(self.cost_critics):
                cost_adv = batch.cost_advantages[:, i]          # 和這個 mini-batch 的樣本一一對應
                mu_ci = cost_adv.mean()
                sigma_ci = cost_adv.std() + 1e-8
                cost_adv_norm = (cost_adv - mu_ci) / sigma_ci
                ratio_0 = ratio[:original_batch_size]           # 只用原本的樣本（鏡像樣本沒有 cost advantage）
                surrogate_ci = cost_adv_norm * ratio_0
                surrogate_ci_clipped = cost_adv_norm * torch.clamp(
                    ratio_0, 1.0 - self.clip_param, 1.0 + self.clip_param
                )
                clip_ci = torch.max(surrogate_ci, surrogate_ci_clipped).mean()
                jci = self.mean_cost_returns[i]
                epsilon_i = self.cost_limits[i]
                violation_i = clip_ci + (1 - self.gamma) * (jci - epsilon_i) + mu_ci / sigma_ci
                cost_penalty_i = self.cost_penalty_weights[i] * torch.clamp(violation_i, min=0.0)
                total_cost_penalty = total_cost_penalty + cost_penalty_i
                mean_cost_losses[i] += cost_penalty_i.item()
                # ★ 注意：這裡不算 cost_value_loss，不 forward cost critic

            # # warm-up
            # if self.current_learning_iteration < self.cost_warmup_steps:
            #     cost_warmup_coef = 0.0
            # else:
            #     cost_warmup_coef = min((self.current_learning_iteration - self.cost_warmup_steps) /1000.0, 1.0)
            # cost 的暖身照 iteration：第 cost_warmup_steps 輪開始，cost_ramp_steps 輪內從 0 加到 1。
            # 原本是 cost_warmup_coef = self.beta，cost 約束會和學生交接「同時」開始，
            # 兩個干擾疊在一起，地形掉到門檻以下，beta 就卡住不動了。
            it = self.current_learning_iteration
            cost_warmup_coef = min(max((it - self.cost_warmup_steps) / self.cost_ramp_steps, 0.0), 1.0)
            total_cost_penalty = total_cost_penalty * cost_warmup_coef
            # reward loss backward
            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy.mean()
                + total_cost_penalty      # ★ 加號：這裡的 loss 是「越小越好」，違規懲罰要加上去才會被壓低
            )
            self.optimizer.zero_grad()
            loss.backward()  # 不需要 retain_graph
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()

            # ===== 第二段：cost critic 完全獨立更新 =====
            cost_value_loss_total = torch.tensor(0.0, device=self.device)
            for i, cost_critic in enumerate(self.cost_critics):
                cost_ret = batch.cost_returns[:, i]
                cost_values_pred = cost_critic(
                    batch.observations[:original_batch_size], masks=batch.masks, hidden_state=batch.hidden_states[1]
                ).squeeze(-1)                       # 只用原本的樣本（cost_ret 沒有鏡像版）
                cost_value_loss_i = (cost_values_pred - cost_ret).pow(2).mean()
                cost_value_loss_total = cost_value_loss_total + cost_value_loss_i
                mean_cost_value_losses[i] += cost_value_loss_i.item()

            self.cost_optimizer.zero_grad()
            cost_value_loss_total.backward()
            for cc in self.cost_critics:
                nn.utils.clip_grad_norm_(cc.parameters(), self.max_grad_norm)
            self.cost_optimizer.step()
            # # ---- 最終 NP3O loss（公式 5）----
            # # L_NP3O = L̃CLIP_R - Σ κᵢ·max(0, L̃VIOL_Cᵢ)  + value losses
            # loss = (
            #     surrogate_loss                              # reward policy loss
            #     + self.value_loss_coef * value_loss         # reward value loss
            #     #+ self.value_loss_coef * cost_value_loss_total*0.01  # cost value losses
            #     - self.entropy_coef * entropy.mean()        # entropy bonus
            #     - total_cost_penalty                        # ★ cost penalty（負號！）
            # )

            # # ---- Backward ----
            # self.optimizer.zero_grad()
            # loss.backward()
            # if self.is_multi_gpu:
            #     self.reduce_parameters()
            # nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            # nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            # for cc in self.cost_critics:
            #     nn.utils.clip_grad_norm_(cc.parameters(), self.max_grad_norm)
            # self.optimizer.step()

            # 累加 loss
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()

            batch_offset += num_envs_per_batch

        # 平均 loss
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        for i in range(self.num_costs):
            mean_cost_losses[i] /= num_updates
            mean_cost_value_losses[i] /= num_updates
        # ===== 第三段：Encoder Lreg 更新 =====
        # 修正（2026-11-29）：
        #   1) 舊版只拿「第 0 步」的 obs，卻配「第 T 步之後」的 next obs 當重建目標（差了約 0.5 秒），
        #      decoder 等於在猜半秒後的事，teacher latent 被亂推、一直漂移。
        #      → 改成整段 rollout 都用：第 t 步的 priv/history 配第 t+1 步的 policy obs，剛 reset 的樣本丟掉。
        #   2) 舊版每輪只更新 1 次、只用 4096 筆 → 改成每輪 LREG_STEPS 次、每次 LREG_BATCH 筆。
        #   3) implicit 的目標 i_t 先 detach：學生追老師，老師不被學生往回拉。
        #   4) beta = 1 之後凍結 teacher + decoder：actor 這時只看學生的 î，
        #      老師如果還在變，學生就追著一個移動的目標跑，actor 的輸入意義一直在變 → 越練越差。
        LREG_STEPS = 8
        LREG_BATCH = 4096
        FREEZE_TEACHER_AFTER_HANDOFF = True
        mean_lreg_i_std = 0.0
        mean_lreg_implicit_rel = 0.0
        if self.encoder_bundle is not None and self._next_policy_obs is not None:
            bundle = self.encoder_bundle
            T, N = self.storage.num_transitions_per_env, self.storage.num_envs
            priv_all = self.storage.observations["privileged"]              # [T, N, Dp]
            hist_all = self.storage.observations["history"]                 # [T, N, Dh]
            pol_all = self.storage.observations["policy"][..., :self._policy_obs_dim]
            next_pol = torch.cat([pol_all[1:], self._next_policy_obs[:, :self._policy_obs_dim].unsqueeze(0)], dim=0)
            valid = (self.storage.dones.view(T, N).float() < 0.5).flatten()        # 這一步之後沒 reset，next obs 才是同一隻
            valid_idx = valid.nonzero(as_tuple=False).squeeze(1)          # 只存 index，不複製整份資料（省顯存）
            priv_f = priv_all.flatten(0, 1)
            hist_f = hist_all.flatten(0, 1)
            next_f = next_pol.flatten(0, 1)
            freeze = FREEZE_TEACHER_AFTER_HANDOFF and self.beta >= 1.0
            frozen_params = list(bundle.teacher.parameters()) + list(bundle.decoder.parameters()) if freeze else []

            n_valid = valid_idx.shape[0]
            steps = 0
            mean_lreg_explicit = mean_lreg_implicit = mean_lreg_recons = 0.0
            for _ in range(LREG_STEPS):
                idx = valid_idx[torch.randint(0, n_valid, (min(LREG_BATCH, n_valid),), device=valid_idx.device)]
                priv_b, hist_b, next_b = priv_f[idx], hist_f[idx], next_f[idx]

                i_t = bundle.teacher(priv_b)
                e_t = torch.cat([priv_b[:, 0:3], priv_b[:, -1:]], dim=-1)   # base_lin_vel + base_pos_z
                e_hat, i_hat = bundle.student(hist_b)
                next_obs_pred = bundle.decoder(i_t)

                lreg_dict = bundle.compute_lreg(e_t, i_t.detach(), e_hat, i_hat, next_obs_pred, next_b)
                self.encoder_optimizer.zero_grad()
                lreg_dict["lreg/total"].backward()
                for p in frozen_params:          # 凍結：把梯度清掉，Adam 就不會動它
                    p.grad = None
                self.encoder_optimizer.step()

                with torch.no_grad():
                    i_var = i_t.var(dim=0).mean()
                    mean_lreg_i_std += i_var.sqrt().item()
                    mean_lreg_implicit_rel += ((i_hat - i_t) ** 2).mean().item() / (i_var.item() + 1e-8)
                mean_lreg_explicit += lreg_dict["lreg/explicit"].item()
                mean_lreg_implicit += lreg_dict["lreg/implicit"].item()
                mean_lreg_recons += lreg_dict["lreg/recons"].item()
                steps += 1

            mean_lreg_explicit /= steps
            mean_lreg_implicit /= steps
            mean_lreg_recons /= steps
            mean_lreg_i_std /= steps
            mean_lreg_implicit_rel /= steps
        # ===== Adaptive β 更新 =====
        if self.encoder_bundle is not None:
            # HAE 改善量（論文式 12、13 的 Ā_{π_θ'} − Ā_{π_θ}）
            # 舊版直接比「這一輪 mean(advantage)」和「上一輪」：reward advantage 已經被正規化成平均 0，
            # 剩下 cost advantage 的平均只反映 critic 準不準，結果等於丟銅板。
            # 新版：用這一輪的資料，量「更新後的新策略 π_θ'」比「收資料的舊策略 π_θ」好多少：
            #   ΔHAE = mean((r − 1)·Ã_R) − Σ κᵢ · mean((r − 1)·Ã_Cᵢ)，r = π_θ'(a|s) / π_θ(a|s)
            # 也就是 PPO surrogate 在更新前後的變化；> 0 代表 reward 變好且 / 或 cost 變少。
            current_hae = self._compute_delta_hae()

            # β 更新條件（論文式 13）：
            # ① 老師達到地形門檻
            # ② 新策略的 HAE > 舊策略的 HAE（ΔHAE > 0）
            # 論文的條件是「老師到過最高級」：一旦達成就一直算數（鎖住），
            # 不然交接造成的地形下降會讓 beta 停住，又因為 beta 停住地形回不去，互相卡死。
            # （beta > 0 表示之前已經達成過，用 --resume 接著跑時也會維持鎖住）
            self._terrain_reached = (getattr(self, "_terrain_reached", False) or self.beta > 0.0
                                     or self.current_terrain_level >= self.beta_terrain_threshold)
            # 而且要等 cost 暖身完成才開始交接：先學會少違規，再換學生
            cost_ready = self.current_learning_iteration >= self.cost_warmup_steps + self.cost_ramp_steps
            terrain_ok = self._terrain_reached and cost_ready
            hae_improved = current_hae > 0.0

            if terrain_ok and hae_improved:
                self.beta = min(1.0, self.beta + self.beta_delta)

            self.prev_hae = current_hae          # 只留著給 log 看
        # 重設 buffer 索引
        self.current_learning_iteration += 1
        self._step_idx = 0
        self.storage.clear()

        # 回傳 loss dict（供 logger 使用）
        loss_dict = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "beta": self.beta
        }
        # 每一項 cost 的實際違規率（這一輪 rollout 裡有幾 % 的步數違規），用來對照 cost_limits：
        # γ = 0.99 時，limit ≈ 100 × 允許的違規率（limit 10 ≈ 允許 10 % 的步數違規）
        cost_rate = self.cost_buffer.mean(dim=(0, 1))
        for i, name in enumerate(self.cost_names):
            loss_dict[f"cost_rate/{name}"] = cost_rate[i].item()
            loss_dict[f"cost_return/{name}"] = self.mean_cost_returns[i].item()
        for i, name in enumerate(self.cost_names):
            loss_dict[f"cost_penalty/{name}"] = mean_cost_losses[i]
            loss_dict[f"cost_value/{name}"] = mean_cost_value_losses[i]
        loss_dict["lreg/explicit"] = mean_lreg_explicit
        loss_dict["lreg/implicit"] = mean_lreg_implicit
        loss_dict["lreg/recons"] = mean_lreg_recons
        loss_dict["lreg/teacher_latent_std"] = mean_lreg_i_std        # 老師 latent 的大小，一直變大代表在漂
        loss_dict["lreg/implicit_rel"] = mean_lreg_implicit_rel       # 相對誤差 = MSE / 老師 latent 變異數，< 0.3 算學得不錯
        loss_dict["beta"] = self.beta
        if self.prev_hae is not None:
            loss_dict["hae_delta"] = self.prev_hae                    # > 0 的那幾輪 beta 才會加
        loss_dict["sched_progress"] = getattr(self, "_sched_f", 0.0)
        loss_dict["desired_kl"] = self.desired_kl
        loss_dict["entropy_coef"] = self.entropy_coef

        return loss_dict

    # =========================================================
    # Override save() / load()：加入 cost critics
    # =========================================================
    def save(self) -> dict:
        saved_dict = super().save()
        for i, cc in enumerate(self.cost_critics):
            saved_dict[f"cost_critic_{i}_state_dict"] = cc.state_dict()
        if self.encoder_bundle is not None:
            saved_dict["encoder_bundle_state_dict"] = self.encoder_bundle.state_dict()
            saved_dict["beta"] = self.beta
        return saved_dict

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        result = super().load(loaded_dict, load_cfg, strict)
        for i, cc in enumerate(self.cost_critics):
            key = f"cost_critic_{i}_state_dict"
            if key in loaded_dict:
                cc.load_state_dict(loaded_dict[key], strict=strict)
        if self.encoder_bundle is not None and "encoder_bundle_state_dict" in loaded_dict:
            self.encoder_bundle.load_state_dict(loaded_dict["encoder_bundle_state_dict"], strict=strict)
            self.beta = loaded_dict.get("beta", 0.0)
        return result

    def train_mode(self) -> None:
        super().train_mode()
        for cc in self.cost_critics:
            cc.train()

    def eval_mode(self) -> None:
        super().eval_mode()
        for cc in self.cost_critics:
            cc.eval()
    def compile(self, mode: str | None = None) -> None:
        """Compile actor and critic（此版本不支援 torch.compile，直接跳過）"""
        pass
    # =========================================================
    # construct_algorithm()：建立 NP3O 實例
    # =========================================================
    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> "NP3O":
        """Construct the NP3O algorithm."""
        from rsl_rl.extensions import resolve_rnd_config, resolve_symmetry_config

        alg_class: type[NP3O] = resolve_callable(cfg["algorithm"].pop("class_name"))
        actor_class: type[MLPModel] = resolve_callable(cfg["actor"].pop("class_name"))
        critic_class: type[MLPModel] = resolve_callable(cfg["critic"].pop("class_name"))

        # 取出 NP3O 專用參數
        np3o_cfg = cfg["algorithm"].pop("np3o_cfg", {})
        cost_names = np3o_cfg.get("cost_names", None)
        cost_limits = np3o_cfg.get("cost_limits", None)
        cost_penalty_weights = np3o_cfg.get("cost_penalty_weights", None)
        cost_warmup_steps = np3o_cfg.get("cost_warmup_steps", 1500)
        cost_ramp_steps = np3o_cfg.get("cost_ramp_steps", 1000)
        alarm_encoder_cfg = np3o_cfg.get("alarm_encoder_cfg", None)
        beta_delta = np3o_cfg.get("beta_delta", 0.005)
        beta_terrain_threshold = np3o_cfg.get("beta_terrain_threshold", 5)
        num_costs = np3o_cfg.get("num_costs", 5)  # ALARM 預設 5 個 cost
        use_symmetry = np3o_cfg.get("use_symmetry", False)

        # Resolve obs groups
        default_sets = ["actor", "critic"]
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets)

        # Resolve symmetry/rnd
        cfg["algorithm"] = resolve_rnd_config(cfg["algorithm"], obs, cfg["obs_groups"], env)
        cfg["algorithm"].pop("share_cnn_encoders", None)
        cfg["algorithm"] = resolve_symmetry_config(cfg["algorithm"], env)

        # 建立 actor
        if alarm_encoder_cfg is not None:
            explicit_dim = alarm_encoder_cfg.get("explicit_dim", 3)
            implicit_dim = alarm_encoder_cfg.get("implicit_dim", 32)
            latent_dim = explicit_dim + implicit_dim  # 35維

            # 取出原本 policy obs 的維度
            policy_obs_dim = obs["policy"].shape[-1]  # 45維

            # 暫時修改 obs 讓 actor 建出正確大小的網路
            
            obs_for_actor = obs.clone()
            obs_for_actor["policy"] = torch.zeros(
                obs["policy"].shape[0], policy_obs_dim + latent_dim,
                device=obs["policy"].device
            )
        else:
            obs_for_actor = obs
        actor: MLPModel = actor_class(obs_for_actor, cfg["obs_groups"], "actor", env.num_actions, **cfg["actor"]).to(device)
        print(f"Actor Model: {actor}")

        # 建立 reward critic
        critic: MLPModel = critic_class(obs, cfg["obs_groups"], "critic", 1, **cfg["critic"]).to(device)
        print(f"Critic Model: {critic}")

        # 建立 cost critics（每個 constraint 一個，結構跟 reward critic 一樣）
        cost_critics = []
        for i in range(num_costs):
            cc = critic_class(obs, cfg["obs_groups"], "critic", 1, **cfg["critic"]).to(device)
            cost_critics.append(cc)
        print(f"Cost Critics: {num_costs} critics built")

        # 建立 storage
        storage = RolloutStorage(
            "rl", env.num_envs, cfg["num_steps_per_env"], obs_for_actor, [env.num_actions], device
        )

        # 左右對稱：從環境讀關節 / 腳 / 射線的對照
        lr_mirror = None
        if use_symmetry:
            from rsl_rl.modules.sagittarius_symmetry import LeftRightMirror
            lr_mirror = LeftRightMirror.from_env(env, alarm_encoder_cfg or {}, device)

        # 學生 LSTM 的 history 重排：設定裡的每項維度要和 env 實際的 history 組一致
        if alarm_encoder_cfg is not None and alarm_encoder_cfg.get("history_term_dims") is not None:
            om = env.unwrapped.observation_manager
            H = alarm_encoder_cfg.get("history_len", 20)
            env_dims = [int(torch.tensor(d).prod()) // H for d in om.group_obs_term_dim["history"]]
            cfg_dims = [int(d) for d in alarm_encoder_cfg["history_term_dims"]]
            if env_dims != cfg_dims:
                raise ValueError(f"history_term_dims 和環境不一致：設定 {cfg_dims}，環境 "
                                 f"{list(zip(om.active_terms['history'], env_dims))}")
            print(f"[NP3O] 學生 LSTM：history 重排成 ({H} 幀, {sum(cfg_dims)})，每步記憶從 0 開始")

        # 建立 NP3O
        alg = alg_class(
            actor=actor,
            critic=critic,
            cost_critics=cost_critics,
            storage=storage,
            device=device,
            cost_names=cost_names,
            cost_limits=cost_limits,
            cost_penalty_weights=cost_penalty_weights,
            cost_warmup_steps=cost_warmup_steps, 
            cost_ramp_steps=cost_ramp_steps,
            alarm_encoder_cfg=alarm_encoder_cfg,      
            beta_delta=beta_delta,                     
            beta_terrain_threshold=beta_terrain_threshold, 
            lr_mirror=lr_mirror,
            **cfg["algorithm"],
            multi_gpu_cfg=cfg["multi_gpu"],
        )

        alg.compile(cfg.get("torch_compile_mode"))
        return alg
    def _inject_latent(self, obs: TensorDict) -> TensorDict:
        if self.encoder_bundle is None:
            return obs
        priv_obs = obs.get("privileged", None)
        hist_obs = obs.get("history", None)
        if priv_obs is None or hist_obs is None:
            return obs
    
        policy_obs = obs.get("policy")
        expected_dim = self._policy_obs_dim + self.encoder_bundle.explicit_dim + self.encoder_bundle.implicit_dim
        if policy_obs.shape[-1] == expected_dim:
            return obs  # 已經注入過了
    
        # ★ teacher 只輸出 i_t（32維）
        i_t = self.encoder_bundle.teacher(priv_obs)
    
        # ★ ẽ_t 直接從 priv_obs 切片（有明確物理意義）
        e_t = torch.cat([
            priv_obs[:, 0:3],       # base_lin_vel（3維）
            priv_obs[:, -1:],   # base_pos_z（1維）
        ], dim=-1)                  # [N, 4]
    
        e_hat, i_hat = self.encoder_bundle.student(hist_obs)
        e_mix, i_mix = self.encoder_bundle.mix(e_t, i_t, e_hat, i_hat, self.beta)
    
        new_obs = obs.clone()
        # actor 收到：policy_obs（45）+ e_mix（4）+ i_mix（32）= 81維
        new_obs["policy"] = torch.cat([policy_obs, e_mix, i_mix], dim=-1).clone()
        return new_obs
# SPDX-License-Identifier: BSD-3-Clause
"""PPO + LOAD 顯式估測器的監督損失（第一版，TRAINING_SPEC.md 第 1 節與 8-1）。

每個 iteration 的順序：
1. rollout：act() 把當下的 θ̂ 一起存進 storage。
2. PPO 更新：actor 用存下來的 θ̂（固定不變），不重算，所以 KL 只反映策略自己的改變。
3. 估測器更新：PPO 更新「結束後」才用同一批資料做監督式回歸，獨立的 Adam。
4. 量「估測器造成的 KL」（只換 θ̂），用它自動調整估測器的學習率。

保護：動作平均值超過 action_bound 的部分平方懲罰、action std 上限、自動警報（self.stop_reason，
runner 看到就存檔並停止訓練）。遞迴策略不支援 rsl_rl 內建的 symmetry / RND。

左右對稱（mirror_augmentation，規格 8-2 第 3 點）：
- rollout 時，鏡像觀測另外跑一條 GRU（有自己的 hidden state），它算出的 θ̂ 也存下來。
- 更新時，每個 minibatch = 原本的樣本 + 鏡像樣本；鏡像樣本用自己的 hidden state 和自己的 θ̂。
- 鏡像樣本的動作是「原動作的鏡像」，advantage / return / 舊機率照抄（鏡像世界裡發生的事一樣好、一樣機率）。
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
from itertools import chain
from tensordict import TensorDict

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.models.load_model import EXPLICIT_CACHE_KEY, LoadActorModel
from rsl_rl.modules.load_symmetry import LoadMirror
from rsl_rl.utils import resolve_optimizer

PPO_LR_MIN = 1.0e-5
MIRROR_CACHE_KEY = EXPLICIT_CACHE_KEY + "_mirror"  # 鏡像那條 GRU 在 rollout 當下算出的 θ̂


class CollapseGuard:
    """崩潰警報（規格 8-1 第 5 點）：任何一個條件成立就回傳原因，否則回傳 None。"""

    def __init__(
        self,
        lr_floor_iters: int = 200,
        surrogate_pos_iters: int = 100,
        terrain_drop_ratio: float = 0.3,
        terrain_min_peak: float = 1.0,
        terrain_warmup_iters: int = 200,
    ) -> None:
        self.lr_floor_iters = lr_floor_iters
        self.surrogate_pos_iters = surrogate_pos_iters
        self.terrain_drop_ratio = terrain_drop_ratio
        # 剛開訓時等級從隨機初始值掉到 0 是正常的，所以前面不算，而且最高點要先到 terrain_min_peak
        self.terrain_min_peak = terrain_min_peak
        self.terrain_warmup_iters = terrain_warmup_iters
        self.iters = self.lr_floor_run = self.surrogate_pos_run = 0
        self.terrain_peak = 0.0

    def check(self, lr: float, surrogate: float, terrain: float | None) -> str | None:
        self.iters += 1
        self.lr_floor_run = self.lr_floor_run + 1 if lr <= PPO_LR_MIN * 1.001 else 0
        self.surrogate_pos_run = self.surrogate_pos_run + 1 if surrogate > 0 else 0
        if self.lr_floor_run >= self.lr_floor_iters:
            return f"PPO 學習率連續 {self.lr_floor_run} 輪在下限 {PPO_LR_MIN:g}"
        if self.surrogate_pos_run >= self.surrogate_pos_iters:
            return f"surrogate loss 連續 {self.surrogate_pos_run} 輪 > 0"
        if terrain is not None and self.iters > self.terrain_warmup_iters:
            self.terrain_peak = max(self.terrain_peak, terrain)
            if self.terrain_peak >= self.terrain_min_peak and terrain < (1 - self.terrain_drop_ratio) * self.terrain_peak:
                return f"地形等級從最高 {self.terrain_peak:.2f} 掉到 {terrain:.2f}"
        return None


class LoadPPO(PPO):
    actor: LoadActorModel

    def __init__(
        self,
        actor: LoadActorModel,
        critic,
        storage,
        explicit_learning_rate: float = 1.0e-4,
        explicit_lr_range: tuple[float, float] | list[float] = (1.0e-6, 1.0e-4),
        explicit_kl_range: tuple[float, float] | list[float] = (0.001, 0.005),
        max_action_std: float | None = 1.0,
        action_bound: float | None = None,
        action_bound_coef: float = 1.0e-3,
        guard_cfg: dict | None = None,
        mirror_augmentation: bool = False,
        **kwargs,
    ) -> None:
        if kwargs.get("rnd_cfg") or kwargs.get("symmetry_cfg"):
            raise ValueError("LoadPPO 不支援 RND / symmetry（遞迴策略）。")
        super().__init__(actor, critic, storage, **kwargs)
        if not isinstance(self.actor, LoadActorModel):
            raise TypeError("LoadPPO 的 actor 必須是 LoadActorModel")
        if self.is_multi_gpu:
            raise NotImplementedError("LoadPPO 的估測器更新只支援單張 GPU。")

        self.explicit_learning_rate = explicit_learning_rate
        self.explicit_lr_range = tuple(explicit_lr_range)
        self.explicit_kl_range = tuple(explicit_kl_range)
        self.max_action_std = max_action_std
        self.action_bound = action_bound
        self.action_bound_coef = action_bound_coef
        # 重建 PPO optimizer：排除顯式分支
        self.optimizer = resolve_optimizer(kwargs.get("optimizer", "adam"))(
            chain(self.actor.policy_parameters(), self.critic.parameters()), lr=self.learning_rate
        )  # type: ignore
        self.explicit_optimizer = torch.optim.Adam(self.actor.explicit_parameters(), lr=explicit_learning_rate)
        # storage 多一格放 rollout 當下的 θ̂
        obs_buf = self.storage.observations
        obs_buf[EXPLICIT_CACHE_KEY] = torch.zeros(*obs_buf.batch_size, self.actor.explicit_dim, device=self.device)

        # 左右對稱：對照表由 construct_algorithm 從環境建立；twin = 鏡像那條的 (隱式, 顯式) hidden state
        self.mirror_augmentation = mirror_augmentation
        self.mirror: LoadMirror | None = None
        self._twin_hidden: tuple[torch.Tensor, torch.Tensor] | None = None
        if mirror_augmentation:
            obs_buf[MIRROR_CACHE_KEY] = torch.zeros_like(obs_buf[EXPLICIT_CACHE_KEY])

        self.guard = CollapseGuard(**guard_cfg) if guard_cfg is not None else None
        self.stop_reason: str | None = None  # 有值 → runner 存檔並停止
        self._terrain_level: float | None = None

    @staticmethod
    def construct_algorithm(obs: TensorDict, env, cfg: dict, device: str) -> LoadPPO:
        alg = PPO.construct_algorithm(obs, env, cfg, device)
        if alg.mirror_augmentation:
            alg.mirror = LoadMirror.from_env(env, device, alg.actor.explicit_names)
        return alg

    # ------------------------------------------------------------------ rollout
    def act(self, obs: TensorDict) -> torch.Tensor:
        actions = super().act(obs)
        stored = obs.clone(recurse=False)  # 淺複製，不改到環境的 obs
        stored[EXPLICIT_CACHE_KEY] = self.actor.explicit_pred.detach()
        if self.mirror is not None:
            stored[MIRROR_CACHE_KEY] = self._step_twin(obs)
        self.transition.observations = stored
        return actions

    def _step_twin(self, obs: TensorDict) -> torch.Tensor:
        """鏡像那條 GRU 走一步，回傳它的 θ̂。hidden state 接在原本的後面一起存進 storage：
        (隱式, 顯式, 鏡像隱式, 鏡像顯式)。借用 actor 的兩個 GRU，算完把原本的 hidden state 放回去。"""
        actor = self.actor
        own = actor.get_hidden_state()
        if self.transition.hidden_states[0] is not None:
            if self._twin_hidden is None:  # 中途才開始有 hidden state（不會發生，保險起見從 0 開始）
                self._twin_hidden = tuple(torch.zeros_like(h) for h in own)
            self.transition.hidden_states = (
                (*self.transition.hidden_states[0], *self._twin_hidden), self.transition.hidden_states[1])
        actor.reset(hidden_state=self._twin_hidden)
        actor.get_latent(self.mirror.obs(obs))
        theta = actor.explicit_pred.detach()
        self._twin_hidden = actor.get_hidden_state()
        actor.reset(hidden_state=own)
        return theta

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        level = extras.get("log", {}).get("Curriculum/terrain_levels")
        if level is not None:
            self._terrain_level = float(level)
        super().process_env_step(obs, rewards, dones, extras)
        if self.mirror is not None:
            # 正規化的統計量也要左右對稱
            mirrored = self.mirror.obs(obs)
            self.actor.update_normalization(mirrored)
            self.critic.update_normalization(mirrored)
            for h in self._twin_hidden:
                h[..., dones == 1, :] = 0.0

    # ------------------------------------------------------------------ 更新
    def _recurrent_inputs(self, batch) -> tuple[TensorDict, torch.Tensor, tuple[torch.Tensor, ...]]:
        """(觀測, mask, hidden state)。開左右對稱時，軌跡那一維接上鏡像的那一份（原本的在前、鏡像在後）。"""
        obs, masks, hidden = batch.observations, batch.masks, batch.hidden_states[0]
        if self.mirror is None:
            return obs, masks, hidden
        mirrored = self.mirror.obs(obs)
        mirrored[EXPLICIT_CACHE_KEY] = obs[MIRROR_CACHE_KEY]
        obs = torch.cat([obs.select(*mirrored.keys()), mirrored], dim=1)
        hidden = tuple(torch.cat([hidden[i], hidden[i + 2]], dim=1) for i in range(2))
        return obs, torch.cat([masks, masks], dim=1), hidden

    def _twice(self, x: torch.Tensor) -> torch.Tensor:
        """鏡像樣本照抄原本的值（advantage、return、舊機率、舊 value）；沒開對稱就原樣回傳。"""
        return x if self.mirror is None else torch.cat([x, x], dim=1)

    def update(self) -> dict[str, float]:
        loss_dict = self._update_policy()
        loss_dict.update(self._update_explicit())
        self.storage.clear()
        if self.guard is not None:
            # 開左右對稱時只看原本的樣本：鏡像那一半用原本樣本的舊機率，左右有差時會偏正（LOAD_TEST 第九批 5）
            surrogate = loss_dict.get("surrogate_orig", loss_dict["surrogate"])
            self.stop_reason = self.guard.check(self.learning_rate, surrogate, self._terrain_level)
        return loss_dict

    def _update_policy(self) -> dict[str, float]:  # noqa: C901
        """標準 PPO（θ̂ 用 rollout 存下來的值）。"""
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_bound_loss = 0.0
        mean_kl = 0.0
        mean_mirror_gap = 0.0
        mean_surrogate_orig = 0.0  # 只記錄：surrogate 裡「原本的樣本」那一半

        generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for batch in generator:
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)

            # 重新算 log prob / entropy（開左右對稱時，後半是鏡像樣本）
            obs, masks, hidden = self._recurrent_inputs(batch)
            num_envs = batch.actions.shape[1]
            actions = batch.actions
            if self.mirror is not None:
                actions = torch.cat([actions, self.mirror.actions(actions)], dim=1)
                for name in ("advantages", "returns", "values", "old_actions_log_prob"):
                    setattr(batch, name, self._twice(getattr(batch, name)))
            self.actor(obs, masks=masks, hidden_state=hidden, stochastic_output=True)
            actions_log_prob = self.actor.get_output_log_prob(actions)
            values = self.critic(obs, masks=masks, hidden_state=batch.hidden_states[1])
            means = self.actor.output_mean
            # KL（調學習率用）和 entropy 只看原本的樣本
            distribution_params = tuple(p[:, :num_envs] for p in self.actor.output_distribution_params)
            entropy = self.actor.output_entropy[:, :num_envs]
            if self.mirror is not None:
                with torch.no_grad():
                    gap = self.mirror.actions(means[:, :num_envs]) - means[:, num_envs:]
                    mean_mirror_gap += gap.abs().mean().item()

            # adaptive learning rate（只調 PPO 的 optimizer）
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)
                    kl_mean = torch.mean(kl)
                    mean_kl += kl_mean.item()
                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(PPO_LR_MIN, self.learning_rate / 1.5)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # PPO surrogate
            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))
            surrogate = -torch.squeeze(batch.advantages) * ratio
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_all = torch.max(surrogate, surrogate_clipped)
            surrogate_loss = surrogate_all.mean()
            mean_surrogate_orig += surrogate_all[:, :num_envs].mean().item()

            # value loss
            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

            # action-bound：平均動作超過門檻的部分平方（LOAD 權重 1e-3）
            if self.action_bound is not None:
                excess = (means.abs() - self.action_bound).clamp(min=0.0)
                bound_loss = excess.pow(2).sum(dim=-1).mean()
                loss = loss + self.action_bound_coef * bound_loss
                mean_bound_loss += bound_loss.item()

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor.policy_parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            self._clamp_action_std()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        loss_dict = {
            "value": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
            "kl": mean_kl / num_updates,
        }
        if self.mirror is not None:
            loss_dict["mirror_gap"] = mean_mirror_gap / num_updates  # 左右動作差多少（0 = 完全對稱）
            loss_dict["surrogate_orig"] = mean_surrogate_orig / num_updates
            loss_dict["surrogate_mirror"] = 2.0 * loss_dict["surrogate"] - loss_dict["surrogate_orig"]
        if self.action_bound is not None:
            loss_dict["action_bound"] = mean_bound_loss / num_updates
            # 取樣動作超出裁切範圍的比例（正常應接近 0）
            loss_dict["action_clip_frac"] = (self.storage.actions.abs() > self.action_bound).float().mean().item()
        return loss_dict

    def _update_explicit(self) -> dict[str, float]:
        """監督式更新估測器，再用「估測器造成的 KL」調整它的學習率。"""
        actor = self.actor
        mean_loss = 0.0
        errs, targets = [], []  # 第一個 epoch 的誤差（還沒被這批資料反覆訓練過，比較公平）
        for i, batch in enumerate(self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)):
            obs, masks, hidden = self._recurrent_inputs(batch)
            pred = actor.explicit_forward(obs, masks, hidden)
            target = actor.explicit_target(obs, masks).detach()
            err = pred - target
            loss = err.pow(2).mean()
            self.explicit_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor.explicit_parameters(), self.max_grad_norm)
            self.explicit_optimizer.step()
            mean_loss += loss.item()
            if i < self.num_mini_batches:
                errs.append(err.detach().reshape(-1, actor.explicit_dim))
                targets.append(target.reshape(-1, actor.explicit_dim))

        kl = 0.0
        with torch.no_grad():
            for batch in self.storage.recurrent_mini_batch_generator(self.num_mini_batches, 1):
                args = (batch.observations, batch.masks, batch.hidden_states[0])
                kl += actor.kl_from_theta_change(*args, actor.explicit_forward(*args)).mean().item()
        kl /= self.num_mini_batches

        used_lr = self.explicit_learning_rate
        if kl > self.explicit_kl_range[1]:
            self._set_explicit_lr(used_lr / 1.5)
        elif kl < self.explicit_kl_range[0]:
            self._set_explicit_lr(used_lr * 1.5)

        info = {
            "explicit_mse": mean_loss / (self.num_learning_epochs * self.num_mini_batches),
            "explicit_kl": kl,
            "explicit_lr": used_lr,
        }
        # 每一維的 RMSE，換回原單位（kg、m、kg·m²）
        rmse_n = torch.cat(errs).pow(2).mean(dim=0).sqrt()
        for name, v in zip(actor.explicit_names, (rmse_n * actor.explicit_denormalize_scale()).tolist()):
            info[f"explicit_rmse/{name}"] = v
        # 正規化誤差 = 誤差 ÷「這批資料」標籤的標準差：1 = 只猜平均值，< 0.5 才算估得出來。
        # 不用固定常數的標準差：那是負載 0–10 kg 算的，課程初期負載輕，會看起來比實際準
        nrmse = rmse_n / torch.cat(targets).std(dim=0).clamp(min=1e-6)
        for name, v in zip(actor.explicit_names, nrmse.tolist()):
            info[f"explicit_nrmse/{name}"] = v
        return info

    def _set_explicit_lr(self, lr: float) -> None:
        lo, hi = self.explicit_lr_range
        self.explicit_learning_rate = min(max(lr, lo), hi)
        for group in self.explicit_optimizer.param_groups:
            group["lr"] = self.explicit_learning_rate

    def _clamp_action_std(self) -> None:
        if self.max_action_std is None:
            return
        dist = self.actor.distribution
        with torch.no_grad():
            if dist.std_type == "scalar":
                dist.std_param.clamp_(max=self.max_action_std)
            else:
                dist.log_std_param.clamp_(max=math.log(self.max_action_std))

    # ------------------------------------------------------------------ 存讀檔
    def save(self) -> dict:
        saved = super().save()
        saved["explicit_optimizer_state_dict"] = self.explicit_optimizer.state_dict()
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        it = super().load(loaded_dict, load_cfg, strict)
        if load_cfg is None or load_cfg.get("optimizer"):
            # 續訓時學習率也要接上；否則 adaptive schedule 會從設定檔的 1e-3 重新開始，把策略一次改太多
            self.learning_rate = self.optimizer.param_groups[0]["lr"]
        if (load_cfg is None or load_cfg.get("optimizer")) and "explicit_optimizer_state_dict" in loaded_dict:
            self.explicit_optimizer.load_state_dict(loaded_dict["explicit_optimizer_state_dict"])
            self._set_explicit_lr(self.explicit_optimizer.param_groups[0]["lr"])
        return it

# SPDX-License-Identifier: BSD-3-Clause
"""PPO + LOAD 顯式估測器的監督損失（第一版，TRAINING_SPEC.md 第 1 節）。

和原本 PPO 的差別只有三件事：
1. 顯式分支（LoadActorModel.explicit_parameters）不放進 PPO 的 optimizer，
   改用獨立的 Adam、固定學習率，只吃監督損失：
   PPO 的 adaptive learning rate 是照 KL 在調，不該拿來調監督式回歸。
2. 每個 minibatch 同時算 explicit_mse = MSE(θ̂, 正規化標籤)，權重 explicit_loss_coef（規格：1）。
   θ̂ 送進 actor 前已經 detach，所以 PPO 的梯度不會回到顯式分支。
3. loss_dict 多記 explicit_mse 和每一維「原單位」的 RMSE（tensorboard 的 Loss/explicit_rmse/...）。

遞迴策略本來就不支援對稱資料增強，所以這裡也不做 symmetry / RND。
"""

from __future__ import annotations

import torch
import torch.nn as nn
from itertools import chain

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.models.load_model import LoadActorModel
from rsl_rl.utils import resolve_optimizer


class LoadPPO(PPO):
    actor: LoadActorModel

    def __init__(
        self,
        actor: LoadActorModel,
        critic,
        storage,
        explicit_loss_coef: float = 1.0,
        explicit_learning_rate: float = 1.0e-3,
        **kwargs,
    ) -> None:
        if kwargs.get("rnd_cfg") or kwargs.get("symmetry_cfg"):
            raise ValueError("LoadPPO 不支援 RND / symmetry（遞迴策略）。")
        super().__init__(actor, critic, storage, **kwargs)
        if not isinstance(self.actor, LoadActorModel):
            raise TypeError("LoadPPO 的 actor 必須是 LoadActorModel")

        self.explicit_loss_coef = explicit_loss_coef
        self.explicit_learning_rate = explicit_learning_rate
        # 重建 PPO optimizer：排除顯式分支
        self.optimizer = resolve_optimizer(kwargs.get("optimizer", "adam"))(
            chain(self.actor.policy_parameters(), self.critic.parameters()), lr=self.learning_rate
        )  # type: ignore
        self.explicit_optimizer = torch.optim.Adam(self.actor.explicit_parameters(), lr=explicit_learning_rate)

    def update(self) -> dict[str, float]:  # noqa: C901
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_explicit_loss = 0.0
        sq_err_sum = torch.zeros(self.actor.explicit_dim, device=self.device)
        sq_err_count = 0

        generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for batch in generator:
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)

            # 重新算 log prob / entropy（同時也算出 θ̂）
            self.actor(
                batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True
            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
            distribution_params = self.actor.output_distribution_params
            entropy = self.actor.output_entropy

            # 顯式估測的監督損失（正規化空間）
            explicit_pred = self.actor.explicit_pred
            explicit_target = self.actor.explicit_target(batch.observations, batch.masks).detach()
            explicit_err = explicit_pred - explicit_target
            explicit_loss = explicit_err.pow(2).mean()

            # adaptive learning rate（只調 PPO 的 optimizer）
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)
                    kl_mean = torch.mean(kl)
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # PPO surrogate
            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))
            surrogate = -torch.squeeze(batch.advantages) * ratio
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # value loss
            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            ppo_loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()
            # 兩個損失碰到的參數互不重疊（θ̂ 已 detach），一起 backward 再各自 step
            loss = ppo_loss + self.explicit_loss_coef * explicit_loss

            self.optimizer.zero_grad()
            self.explicit_optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(self.actor.policy_parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.actor.explicit_parameters(), self.max_grad_norm)
            self.optimizer.step()
            self.explicit_optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            mean_explicit_loss += explicit_loss.item()
            with torch.no_grad():
                flat_err = explicit_err.reshape(-1, self.actor.explicit_dim)
                sq_err_sum += flat_err.pow(2).sum(dim=0)
                sq_err_count += flat_err.shape[0]

        num_updates = self.num_learning_epochs * self.num_mini_batches
        self.storage.clear()

        loss_dict = {
            "value": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
            "explicit_mse": mean_explicit_loss / num_updates,
        }
        # 每一維的 RMSE，換回原單位（kg、m、kg·m²）
        rmse = torch.sqrt(sq_err_sum / max(sq_err_count, 1)) * self.actor.explicit_denormalize_scale()
        for name, v in zip(self.actor.explicit_names, rmse.tolist()):
            loss_dict[f"explicit_rmse/{name}"] = v
        return loss_dict

    def save(self) -> dict:
        saved = super().save()
        saved["explicit_optimizer_state_dict"] = self.explicit_optimizer.state_dict()
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        it = super().load(loaded_dict, load_cfg, strict)
        if (load_cfg is None or load_cfg.get("optimizer")) and "explicit_optimizer_state_dict" in loaded_dict:
            self.explicit_optimizer.load_state_dict(loaded_dict["explicit_optimizer_state_dict"])
        return it

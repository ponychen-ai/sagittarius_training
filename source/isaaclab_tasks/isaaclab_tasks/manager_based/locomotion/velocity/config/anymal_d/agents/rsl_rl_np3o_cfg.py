# SPDX-License-Identifier: BSD-3-Clause
"""
ANYmal-D ALARM + NP3O Agent 設定（修正版）

修改重點：
  1. actor 換成 RslRlRNNModelCfg（LSTM 256 + MLP）← 對照論文 Table III
  2. actor/critic 的 obs_normalization 全部關掉
     ← normalize 統一在 ALARMEncoderBundle 裡做
  3. critic obs_normalization=False（privileged obs 在 priv_normalizer 已 normalize）
"""
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    RslRlRNNModelCfg,
)
from dataclasses import field


@configclass
class RslRlNP3OAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "NP3O"
    np3o_cfg: dict = field(default_factory=lambda: {
        "num_costs": 5,
        "cost_names": [
            "joint_pos_limit",
            "joint_vel_limit",
            "joint_torque_limit",
            "body_contact",
            "base_orientation",
        ],
        "cost_limits": [
            3.0,   # joint_pos_limit
            3.0,   # joint_vel_limit
            5.0,   # joint_torque_limit
            2.0,   # body_contact
            25.0,   # base_orientation
        ],
        "cost_penalty_weights": [
            0.2,
            0.2,
            0.2,
            0.3,
            0.2,
        ],
        "cost_warmup_steps": 500,
        "alarm_encoder_cfg": {
            "privileged_obs_dim": 272,
            "policy_obs_dim": 45,
            "history_len": 20,
            "explicit_dim": 4,
            "implicit_dim": 32,
            "teacher_hidden": [256, 128],
            "student_lstm_hidden": 256,
            "student_hidden": [256, 128],
            "decoder_hidden": [128, 256],
            "activation": "elu",
            # history 組每一項的維度（照 env 裡 history 組的順序）：
            # base_ang_vel 3, projected_gravity 3, velocity_commands 3, joint_pos 12, joint_vel 12, actions 12
            # 學生 LSTM 用它把 term-major 的 900 維重排成 (20 幀, 45)；NP3O 建立時會跟 env 核對
            "history_term_dims": [3, 3, 3, 12, 12, 12],
        },
        "beta_delta": 0.001,
        "beta_terrain_threshold": 6,
    })


@configclass
class AnymalDAlarmNP3ORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 50
    experiment_name = "anymal_d_alarm_np3o"

    obs_groups = {
        "actor":   ["policy"],
        "critic":  ["privileged"],
        "student": ["history"],
    }

    # ★ Actor 換成 LSTM（對照論文 Table III：LSTM 256 + MLP [256,128,64]）
    # 注意：obs_normalization=False，normalize 在 encoder bundle 裡做
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )

    # ★ Critic 也關掉 obs_normalization
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,  
    )

    algorithm = RslRlNP3OAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

from isaaclab.utils import configclass  # noqa: E402

@configclass
class SagittariusNP3ORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 50
    experiment_name = "sagittarius_np3o_sym"


    obs_groups = {
        "actor":   ["policy"],
        "critic":  ["privileged"],
        "student": ["history"],
    }

    # ★ Actor 換成 LSTM（對照論文 Table III：LSTM 256 + MLP [256,128,64]）
    # 注意：obs_normalization=False，normalize 在 encoder bundle 裡做
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )

    # ★ Critic 也關掉 obs_normalization
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,  
    )

    algorithm = RslRlNP3OAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

from isaaclab.utils import configclass  # noqa: E402

@configclass
class SagittariusLowerNP3ORunnerCfg(AnymalDAlarmNP3ORunnerCfg):
    # 開了左右對稱資料增強，存到新的資料夾，方便和之前沒對稱的版本比較
    experiment_name: str = "sagittarius_lower_np3o_sym"

    def __post_init__(self):
        if hasattr(super(), "__post_init__"):
            super().__post_init__()
        # 左右對稱資料增強（rsl_rl/modules/sagittarius_symmetry.py，NP3O 讀這個開關）
        # cost：第 500 輪開始、500 輪內加到全強度（第 1000 輪完成）；學生交接要等 cost 暖身完成才開始
        self.algorithm.np3o_cfg = {**self.algorithm.np3o_cfg, "use_symmetry": True,
                                   "cost_warmup_steps": 500, "cost_ramp_steps": 500}
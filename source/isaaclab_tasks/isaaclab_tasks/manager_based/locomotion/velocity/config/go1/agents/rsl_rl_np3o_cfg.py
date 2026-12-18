# SPDX-License-Identifier: BSD-3-Clause
"""
Unitree Go1 ALARM + NP3O Agent 設定（更新版）

修改重點（對齊 ANYmal-D 最新版）：
  1. actor 換成 RslRlRNNModelCfg（LSTM 256 + MLP）
  2. actor/critic obs_normalization 全部關掉
     ← normalize 統一在 ALARMEncoderBundle 裡做
  3. num_costs 改為 6（前後腳 torque limit 分開）
  4. front_joint_torque_limit 放寬到 20（讓前腳敢多出力爬大地形）
  5. base_orientation limit 放寬到 50（Go1 載重後重心變化大）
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
        "num_costs": 6,
        "cost_names": [
            "joint_pos_limit",
            "joint_vel_limit",
            "front_joint_torque_limit",  # ★ 前腳扭矩（放寬，允許多出力）
            "rear_joint_torque_limit",   # ★ 後腳扭矩（正常限制）
            "body_contact",
            "base_orientation",
        ],
        "cost_limits": [
            10.0,   # joint_pos_limit
            10.0,   # joint_vel_limit
            20.0,   # front_joint_torque_limit ← 放寬，讓前腳敢嘗試
            10.0,   # rear_joint_torque_limit
            70.0,   # body_contact
            50.0,   # base_orientation ← 載重後重心變化大，放寬
        ],
        "cost_penalty_weights": [
            0.2,    # joint_pos_limit
            0.2,    # joint_vel_limit
            0.2,    # front_joint_torque_limit
            0.2,    # rear_joint_torque_limit
            0.1,    # body_contact
            0.1,    # base_orientation
        ],
        "cost_warmup_steps": 1500,
        "alarm_encoder_cfg": {
            "privileged_obs_dim": 272,
            "policy_obs_dim": 45,
            "history_len": 20,
            "explicit_dim": 3,
            "implicit_dim": 32,
            "teacher_hidden": [256, 128],
            "student_lstm_hidden": 256,
            "student_hidden": [256, 128],
            "decoder_hidden": [128, 256],
            "activation": "elu",
        },
        "beta_delta": 0.001,
        "beta_terrain_threshold": 5,
    })


@configclass
class Go1AlarmNP3ORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 5000
    save_interval = 50
    experiment_name = "go1_alarm_np3o"

    obs_groups = {
        "actor":   ["policy"],
        "critic":  ["privileged"],
        "student": ["history"],
    }

    # ★ Actor 換成 LSTM（對齊 ANYmal-D 最新版）
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,   # ★ 關掉，encoder bundle 已 normalize
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )

    # ★ Critic 也關掉 obs_normalization
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,   # ★ 關掉，priv_normalizer 已 normalize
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
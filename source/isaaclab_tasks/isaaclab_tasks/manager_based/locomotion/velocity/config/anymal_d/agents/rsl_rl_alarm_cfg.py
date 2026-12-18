# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
ANYmal-D ALARM 版 Agent 設定

目前版本：階段一（拆 obs，標準 PPO 先跑通）
  - actor 吃 policy obs（純本體感知）
  - critic 吃 privileged obs（特權資訊，訓練時才有）
  - 演算法還是標準 PPO，確認能跑之後才改成 NP3O

obs_groups 對應說明：
  "actor":  ["policy"]      → 學生能拿到的，部署時用這個
  "critic": ["privileged"]  → 老師才有，訓練時幫 critic 估值用
"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    RslRlRNNModelCfg,
)


@configclass
class AnymalDAlarmPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """
    ALARM 版 PPO Runner（階段一：先跑通）

    網路大小參考 ALARM 論文設定：
      - actor/critic hidden: [512, 256, 128]
      - 之後 actor 會換成 LSTM-based student encoder
    """

    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 50
    experiment_name = "anymal_d_alarm_stage1"

    # ★ 核心：obs_groups 告訴 runner 誰吃哪個 group
    #   actor  → policy group（本體感知）
    #   critic → privileged group（特權資訊，Asymmetric Actor-Critic）
    obs_groups = {
        "actor":  ["policy"],
        "critic": ["privileged"],
    }

    # Actor（學生）：只看本體感知
    # 之後階段二會換成 LSTM，先用 MLP 確認整體流程
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,   # ★ ALARM 有 Empirical Normalization，這裡開啟
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )

    # Critic（老師）：看特權資訊，估計更準確的 value
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )

    # 演算法：目前還是標準 PPO，等跑通後改 NP3O
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class AnymalDAlarmPPORunnerLSTMCfg(AnymalDAlarmPPORunnerCfg):
    """
    階段二預備版：Actor 換成 LSTM
    （等階段一跑通後使用這個設定）

    LSTM 讓 actor 有記憶能力，
    可以從「過去幾幀的本體感知」推出隱藏狀態，
    取代老師的特權資訊。
    """

    experiment_name = "anymal_d_alarm_stage1_lstm"

    actor = RslRlRNNModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
        rnn_type="lstm",
        rnn_hidden_dim=256,
        rnn_num_layers=1,
    )
    # critic 保持 MLP，因為訓練時可以看完整特權資訊，不需要記憶
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
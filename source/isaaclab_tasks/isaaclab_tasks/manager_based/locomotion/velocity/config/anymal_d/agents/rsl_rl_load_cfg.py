# SPDX-License-Identifier: BSD-3-Clause
"""
PPO + LOAD 式架構的 agent 設定（第一版，TRAINING_SPEC.md 第 1、2 節）

obs_groups（rsl_rl 的「觀測集合」→ 環境的觀測群組）：
  actor      : policy        當下的本體觀測 + 速度命令（45 維），直接進 actor MLP
  proprio    : policy        兩個 GRU 的輸入（GRU 自己有記憶，不疊歷史）
  terrain    : height        特權高度點 → 地形 MLP → z_Ter
  load_label : load_label    顯式估測器的監督標籤（10 維，只用來算損失）
  critic     : privileged    非對稱 critic（含負載真值、摩擦、相對速度、線速度、接觸力、腳位置）
"""
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from ..sagittarius_load_math import LABEL_NAMES

LABEL_TYPE = "log_cholesky"  # 要改成 "simple" 時，env cfg 的 LABEL_TYPE 也要一起改


@configclass
class RslRlLoadActorCfg(RslRlMLPModelCfg):
    class_name: str = "LoadActorModel"
    rnn_obs_set: str = "proprio"
    terrain_obs_set: str = "terrain"
    explicit_target_set: str = "load_label"
    rnn_type: str = "gru"
    rnn_hidden_dim: int = 64  # LOAD：兩個 GRU 都是 hidden 64
    dyn_latent_dim: int = 6  # LOAD：z_Dyn 6 維
    dyn_mlp_hidden: list[int] = [64]
    explicit_mlp_hidden: list[int] = [64]
    terrain_latent_dim: int = 32  # 之後學生地形 latent 要同維度（改版 B 直接複製 actor）
    terrain_mlp_hidden: list[int] = [128, 64]
    explicit_names: list[str] = LABEL_NAMES[LABEL_TYPE]


@configclass
class RslRlLoadPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "LoadPPO"
    explicit_loss_coef: float = 1.0  # LOAD：unit weight
    explicit_learning_rate: float = 1.0e-3


@configclass
class SagittariusLoadPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 20000  # 規格：先抓 15,000–20,000，看三條曲線平了再停
    save_interval = 100
    experiment_name = "sagittarius_load_v1"

    obs_groups = {
        "actor": ["policy"],
        "proprio": ["policy"],
        "terrain": ["height"],
        "load_label": ["load_label"],
        "critic": ["privileged"],
    }

    actor = RslRlLoadActorCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlLoadPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=8,  # 規格 2：8192 環境時從 4 改 8，維持每個 minibatch 大小
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

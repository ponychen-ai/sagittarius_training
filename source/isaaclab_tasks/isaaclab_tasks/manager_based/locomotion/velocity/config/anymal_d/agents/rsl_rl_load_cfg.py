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

from ..sagittarius_load_math import LABEL_NAMES, LABEL_NORM

LABEL_TYPE = "simple"  # 規格 1：第一版用簡單版；要換時 env cfg 的 LABEL_TYPE 也要一起改
# S1_v2 的 300–1000 輪存檔，原始動作 99.9 百分位最大 6.24，× 1.5 ≈ 9.4 → 取 10（部署時也要同樣裁切）
ACTION_CLIP = 10.0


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
    # 標籤 z-score 的固定常數（開訓前抽樣算好）；沒有常數的標籤種類給 None → 邊訓練邊統計
    explicit_mean: list[float] | None = LABEL_NORM.get(LABEL_TYPE, (None, None))[0]
    explicit_std: list[float] | None = LABEL_NORM.get(LABEL_TYPE, (None, None))[1]


@configclass
class RslRlLoadPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "LoadPPO"
    # 估測器（規格 8-1 第 2 點）：PPO 更新完才更新，lr 依「估測器造成的 KL」自動調整
    explicit_learning_rate: float = 1.0e-4
    explicit_lr_range: list[float] = [1.0e-6, 1.0e-4]
    explicit_kl_range: list[float] = [0.001, 0.005]  # > 上限 → lr ÷ 1.5；< 下限 → lr × 1.5
    # 動作保護（規格 8-1 第 4 點）
    max_action_std: float = 1.0
    action_bound: float = ACTION_CLIP  # 平均動作超過這個值的部分平方懲罰
    action_bound_coef: float = 1.0e-3
    # 左右對稱（規格 8-2 第 3 點）：每個 minibatch 加一份鏡像樣本，鏡像樣本用自己的 GRU hidden state
    mirror_augmentation: bool = False
    # 自動警報並停止（規格 8-1 第 5 點）
    guard_cfg: dict = {"lr_floor_iters": 200, "surrogate_pos_iters": 100, "terrain_drop_ratio": 0.3}


@configclass
class SagittariusLoadPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 20000  # 規格：先抓 15,000–20,000，看三條曲線平了再停
    save_interval = 50  # 規格 8
    clip_actions = ACTION_CLIP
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


@configclass
class SagittariusLoadS2PPORunnerCfg(SagittariusLoadPPORunnerCfg):
    """S2：從 S1 最後的存檔接著訓練（--resume）。和 S1 只差估測器學習率上限 1e-4 → 1e-3；
    實際學習率仍由「估測器造成的 KL」自動調整，KL 太大就會自己降下來。"""

    def __post_init__(self):
        self.max_iterations = 5000  # 續訓時是「再跑幾輪」，不是總輪數；先看 3000–5000 輪的掉出率
        self.algorithm.explicit_lr_range = [1.0e-6, 1.0e-3]


# ===== 規格 8-2 的修正版 =====
@configclass
class SagittariusLoadProbePPORunnerCfg(SagittariusLoadS2PPORunnerCfg):
    """短測試：從 S2 最後存檔接著練，只看正面會不會爬樓梯。不開左右對稱
    （S2 本身左右差很多，突然混進鏡像資料容易不穩）。"""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 2000


@configclass
class SagittariusLoadS1FixPPORunnerCfg(SagittariusLoadPPORunnerCfg):
    """正式版 S1：從頭訓練，開左右對稱（鏡像資料增強，LoadPPO 的 GRU 版）。"""

    def __post_init__(self):
        self.algorithm.mirror_augmentation = True


@configclass
class SagittariusLoadS2FixPPORunnerCfg(SagittariusLoadS2PPORunnerCfg):
    """正式版 S2 / S3：從同樣開了左右對稱的前一階段接著練。"""

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.mirror_augmentation = True

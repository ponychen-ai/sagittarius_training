"""
sagittarius_load_env_cfg.py — 第一版背上負載訓練環境（PPO + LOAD 式架構，照 TRAINING_SPEC.md）

沿用 SagittariusAlarmEnvCfg（同一套步態獎勵、地形、隨機化），改的地方：
  - 機器人換成「籃子 = 底板 + 護欄」的 USD，場景加兩個負載剛體（箱子、圓筒）
  - 觀測：policy（45 維）/ height（特權高度點）/ load_label（顯式標籤）/ privileged（critic，加負載真值）
  - 命令：ZeroAwareVelocityCommand（各組零命令機率、5–10 s 重抽、|v|<0.1→0、錨點）+ LoadSchedulerCommand
  - 終止：加 load_out；課程：terrain_levels_cmd + load_mass_curriculum（兩個獨立）
  - 獎勵分三階段（規格 7-5）：S1 = 站好 + 姿態；S2 = + 負載速度、機身加速度；S3 = + 撞護欄

第一次用之前先轉 USD（在 repo 根目錄）：
  python Sagittarius3/urdf/make_basket_urdf.py   （已經產生好 Sagittarius3_legs_basket.urdf，可略過）
  ./isaaclab.sh -p scripts/tools/convert_urdf.py Sagittarius3/urdf/Sagittarius3_legs_basket.urdf \
      Sagittarius3/usd_basket/Sagittarius3_legs_basket.usd --joint-stiffness 100 --joint-damping 1 --headless
"""
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp

from . import sagittarius_load_mdp as lmdp
from .sagittarius_cfg import SAGITTARIUS_LEGS_BASKET_CFG
from .sagittarius_env_cfg import FEET, SagittariusAlarmEnvCfg

LABEL_TYPE = "simple"  # 和 agents/rsl_rl_load_cfg.py 的 LABEL_TYPE 一致


def _load_object_cfg(prim_name: str, spawn) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + prim_name,
        spawn=spawn,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -3.0)),
    )


_LOAD_RIGID = sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0, solver_position_iteration_count=8)
# multiply：和籃子（μ = 1）接觸時，實際摩擦係數 = 負載自己的 μ（優先權 multiply > min > average）
_LOAD_MAT = sim_utils.RigidBodyMaterialCfg(
    static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
    friction_combine_mode="multiply", restitution_combine_mode="min",
)
LOAD_BOX_CFG = _load_object_cfg(
    "LoadBox",
    sim_utils.CuboidCfg(
        size=lmdp.BOX_SIZE, rigid_props=_LOAD_RIGID, mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
        collision_props=sim_utils.CollisionPropertiesCfg(), physics_material=_LOAD_MAT,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.55, 0.15)),
    ),
)
LOAD_CYL_CFG = _load_object_cfg(
    "LoadCylinder",
    sim_utils.CylinderCfg(
        radius=lmdp.CYL_RADIUS, height=lmdp.CYL_LENGTH, axis="X", rigid_props=_LOAD_RIGID,
        mass_props=sim_utils.MassPropertiesCfg(mass=1.0), collision_props=sim_utils.CollisionPropertiesCfg(),
        physics_material=_LOAD_MAT, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.6, 0.9)),
    ),
)


@configclass
class HeightCfg(ObsGroup):
    """特權高度點（teacher 地形輸入）：沿用原本的 height_scanner，加 ±0.1 m 雜訊。"""
    height_scan = ObsTerm(
        func=mdp.height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")},
        noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-1.0, 1.0),
    )

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class LoadLabelCfg(ObsGroup):
    """顯式估測器的監督標籤（10 維慣性參數差，不加雜訊）。"""
    inertia = ObsTerm(func=lmdp.load_inertia_label, params={"label_type": LABEL_TYPE})

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class SagittariusLoadS1EnvCfg(SagittariusAlarmEnvCfg):
    """第一階段獎勵：原有步態項 + 終止 + 零命令站好 + flat_orientation_l2（規格 7-5 第 1 步）。"""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 8192
        # 每個環境多了 2 個負載剛體 + 籃子 5 個碰撞盒 → 接觸對變多，PhysX GPU 緩衝放大一點
        self.sim.physx.gpu_max_rigid_patch_count = 2**20
        self.sim.physx.gpu_found_lost_pairs_capacity = 2**23
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 2**23

        # ---------------- 場景：籃子版機器人 + 兩個負載
        self.scene.robot = SAGITTARIUS_LEGS_BASKET_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.load_box = LOAD_BOX_CFG
        self.scene.load_cyl = LOAD_CYL_CFG

        # ---------------- 觀測
        self.observations.history = None  # GRU 自己有記憶，不用 20 幀歷史
        self.observations.height = HeightCfg()
        self.observations.load_label = LoadLabelCfg()
        # critic：加負載真值（在籃子裡、質量、位置、相對速度、μ、種類）、慣性標籤真值、腳的位置
        priv = self.observations.privileged
        priv.load_truth = ObsTerm(func=lmdp.load_privileged)
        priv.inertia_truth = ObsTerm(func=lmdp.load_inertia_label, params={"label_type": LABEL_TYPE})
        priv.feet_pos = ObsTerm(func=lmdp.feet_pos_b, params={"asset_cfg": SceneEntityCfg("robot", body_names=FEET)})

        # ---------------- 命令（規格 5）
        old = self.commands.base_velocity
        self.commands.base_velocity = lmdp.ZeroAwareVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(5.0, 10.0),
            rel_standing_envs=0.0,  # 改由 standing_prob_per_group 決定
            rel_heading_envs=old.rel_heading_envs,
            heading_command=old.heading_command,
            heading_control_stiffness=old.heading_control_stiffness,
            debug_vis=old.debug_vis,
            ranges=old.ranges,
        )
        self.commands.load = lmdp.LoadSchedulerCommandCfg()

        # ---------------- 隨機化
        # 機身質心：往後加大（8 kg 靠後護欄時整機重心約後移 3 cm）
        self.events.base_com.params["com_range"] = {"x": (-0.15, 0.10), "y": (-0.10, 0.10), "z": (-0.05, 0.05)}
        # 籃子的摩擦固定 1.0（排在 physics_material 之後，覆蓋掉隨機值）
        self.events.basket_material = EventTerm(
            func=mdp.randomize_rigid_body_material, mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", body_names="basket_Link"),
                    "static_friction_range": (1.0, 1.0), "dynamic_friction_range": (1.0, 1.0),
                    "restitution_range": (0.0, 0.0), "num_buckets": 1},
        )

        # ---------------- 終止（規格 6）
        self.terminations.load_out = DoneTerm(func=lmdp.load_out)

        # ---------------- 課程（規格 6：兩個獨立）
        self.curriculum.terrain_levels = CurrTerm(func=lmdp.terrain_levels_cmd)
        self.curriculum.load_mass = CurrTerm(func=lmdp.load_mass_curriculum)

        # ---------------- 獎勵 7-1（沿用）、7-4、7-2
        self.rewards.flat_orientation_l2.weight = -1.0
        # 跌倒 / 負載掉出（非 time_out 的終止）懲罰，規格 6、7-1、7-3：−200
        self.rewards.termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
        self.rewards.stand_still_vel_exp = RewTerm(func=lmdp.stand_still_vel_exp, weight=1.0)
        self.rewards.stand_still_anchor = RewTerm(func=lmdp.stand_still_anchor, weight=-1.0)
        self.rewards.stand_still_feet_air = RewTerm(
            func=lmdp.stand_still_feet_air, weight=-0.25,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)},
        )
        self.rewards.stand_posture_exp = RewTerm(func=lmdp.stand_posture_exp, weight=0.5)


@configclass
class SagittariusLoadS2EnvCfg(SagittariusLoadS1EnvCfg):
    """第二階段：+ 負載相對速度、機身水平加速度（規格 7-3）。"""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.load_rel_vel_l2 = RewTerm(func=lmdp.load_rel_vel_l2, weight=-1.0)
        self.rewards.base_acc_xy_l2 = RewTerm(func=lmdp.base_acc_xy_l2, weight=-0.01)


@configclass
class SagittariusLoadS3EnvCfg(SagittariusLoadS2EnvCfg):
    """第三階段：+ 撞護欄（−10，依撞擊速度加權，規格 7-3）。
    開這階段之前先看 S1/S2 的 Metrics/load/rail_*（地形 × 負載種類），確認這項約占追蹤獎勵的 5–20%。"""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.guardrail_hit = RewTerm(func=lmdp.guardrail_hit, weight=-10.0,
                                             params={"velocity_weighted": True})


def _apply_fix(cfg):
    """規格 8-2 的修正（S1/S2 只會斜著爬樓梯）。獨立成函式，三個階段共用；原本的 S1/S2/S3 不受影響。"""
    # 1. 命令：側向縮小、少倒退，另外 25% 抽純往前
    c = cfg.commands.base_velocity
    c.ranges = c.ranges.replace(lin_vel_x=(-0.6, 1.0), lin_vel_y=(-0.4, 0.4))
    c.forward_only_prob = 0.25
    # 2. 速度追蹤：粗 + 細兩個核，總權重不變（1.0 / 0.5）
    cfg.rewards.track_lin_vel_xy_exp = RewTerm(
        func=lmdp.track_lin_vel_xy_dual, weight=1.0, params={"command_name": "base_velocity"})
    cfg.rewards.track_ang_vel_z_exp = RewTerm(
        func=lmdp.track_ang_vel_z_dual, weight=0.5, params={"command_name": "base_velocity"})
    # 4. 分組不和地形綁在一起
    cfg.commands.load.group_layout = "interleave"


@configclass
class SagittariusLoadS1FixEnvCfg(SagittariusLoadS1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_fix(self)


@configclass
class SagittariusLoadS2FixEnvCfg(SagittariusLoadS2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_fix(self)


@configclass
class SagittariusLoadS3FixEnvCfg(SagittariusLoadS3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_fix(self)


@configclass
class SagittariusLoadS1R83EnvCfg(SagittariusLoadS1FixEnvCfg):
    """規格 8-3：S1fix 的獎勵改成「爬樓梯比站著划算」，其他照 8-2。"""

    def __post_init__(self):
        super().__post_init__()
        r = self.rewards
        feet = SceneEntityCfg("robot", body_names=FEET)
        # 1. 傾斜拆兩項：roll 照舊，pitch 相對地形坡度
        r.flat_orientation_l2 = None
        r.roll_l2 = RewTerm(func=lmdp.roll_l2, weight=-1.0)
        r.pitch_rel_terrain_l2 = RewTerm(func=lmdp.pitch_rel_terrain_l2, weight=-1.0)
        # 2. 抬腳高度
        r.foot_clearance = RewTerm(func=lmdp.foot_clearance_exp, weight=0.5, params={"asset_cfg": feet})
        # 3、4. 騰空時間門檻、拖腳
        r.feet_air_time.params["threshold"] = 0.25
        r.feet_slide.weight = -0.25
        # 5. 細核只用在非樓梯地形
        r.track_lin_vel_xy_exp.func = lmdp.track_lin_vel_xy_terrain
        r.track_ang_vel_z_exp.func = lmdp.track_ang_vel_z_terrain


@configclass
class SagittariusLoadB1EnvCfg(SagittariusLoadS1R83EnvCfg):
    """對照組：8-3 + 修好的負載摩擦 + 前傾懲罰，沒有負載獎勵（權重依據：LOAD_TEST 第十三批）。"""

    def __post_init__(self):
        super().__post_init__()
        # 引擎取兩者平均：籃子 0、負載 2μ → 實際摩擦 = μ
        self.events.basket_material.params.update(
            static_friction_range=(0.0, 0.0), dynamic_friction_range=(0.0, 0.0))
        self.commands.load.friction_scale = 2.0
        self.rewards.forward_lean_l2 = RewTerm(func=lmdp.forward_lean_l2, weight=-3.0, params={"max_deg": 25.0})


@configclass
class SagittariusLoadB2EnvCfg(SagittariusLoadB1EnvCfg):
    """B1 + 負載獎勵（唯一差別）。撞護欄只記錄不扣分。"""

    def __post_init__(self):
        super().__post_init__()
        # 平地 −10、樓梯 −2.5
        self.rewards.load_rel_vel_l2 = RewTerm(
            func=lmdp.load_rel_vel_terrain, weight=-10.0, params={"stairs_scale": 0.25})
        # 平地 −0.01、樓梯 −0.005
        self.rewards.base_acc_xy_l2 = RewTerm(
            func=lmdp.base_acc_xy_terrain, weight=-0.01, params={"stairs_scale": 0.5})


def _add_steady_lean(cfg):
    """第十六批：負載獎勵讓「多仰一點」有賺，原本的 pitch 扣分擋不住 → 加罰持續的偏斜（B1v2、B2v2 共用）。"""
    cfg.rewards.steady_lean_l2 = RewTerm(func=lmdp.steady_lean_l2, weight=-15.0, params={"tau": 1.0})


@configclass
class SagittariusLoadB1V2EnvCfg(SagittariusLoadB1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _add_steady_lean(self)


@configclass
class SagittariusLoadB2V2EnvCfg(SagittariusLoadB2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _add_steady_lean(self)


def _to_play(cfg):
    cfg.scene.num_envs = 50
    cfg.scene.terrain.max_init_terrain_level = None
    if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.curriculum = False
    cfg.observations.policy.enable_corruption = False
    cfg.observations.privileged.enable_corruption = False
    cfg.observations.height.enable_corruption = False
    cfg.events.base_external_force_torque = None
    cfg.events.push_robot = None


@configclass
class SagittariusLoadS1EnvCfg_PLAY(SagittariusLoadS1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _to_play(self)


@configclass
class SagittariusLoadS2EnvCfg_PLAY(SagittariusLoadS2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _to_play(self)


@configclass
class SagittariusLoadS3EnvCfg_PLAY(SagittariusLoadS3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _to_play(self)


@configclass
class SagittariusLoadS1FixEnvCfg_PLAY(SagittariusLoadS1FixEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _to_play(self)


@configclass
class SagittariusLoadS2FixEnvCfg_PLAY(SagittariusLoadS2FixEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _to_play(self)


@configclass
class SagittariusLoadS3FixEnvCfg_PLAY(SagittariusLoadS3FixEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _to_play(self)


@configclass
class SagittariusLoadS1R83EnvCfg_PLAY(SagittariusLoadS1R83EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _to_play(self)


@configclass
class SagittariusLoadB1EnvCfg_PLAY(SagittariusLoadB1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _to_play(self)


@configclass
class SagittariusLoadB2EnvCfg_PLAY(SagittariusLoadB2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _to_play(self)


@configclass
class SagittariusLoadB1V2EnvCfg_PLAY(SagittariusLoadB1V2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _to_play(self)


@configclass
class SagittariusLoadB2V2EnvCfg_PLAY(SagittariusLoadB2V2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _to_play(self)

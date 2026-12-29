from .alarm_env_cfg import AnymalDAlarmEnvCfg, AnymalDAlarmEnvCfg_PLAY
import gymnasium as gym
from . import agents
gym.register(
    id="Isaac-Velocity-Rough-AnymalD-ALARM-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.alarm_env_cfg:AnymalDAlarmEnvCfg",
        "rsl_rl_alarm_cfg_entry_point": f"{agents.__name__}.rsl_rl_alarm_cfg:AnymalDAlarmPPORunnerCfg",
        "rsl_rl_alarm_lstm_cfg_entry_point": f"{agents.__name__}.rsl_rl_alarm_cfg:AnymalDAlarmPPORunnerLSTMCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-AnymalD-ALARM-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.alarm_env_cfg:AnymalDAlarmEnvCfg_PLAY",
        "rsl_rl_alarm_cfg_entry_point": f"{agents.__name__}.rsl_rl_alarm_cfg:AnymalDAlarmPPORunnerCfg",
    },
)

from .alarm_env import AlarmEnv
from .agents.rsl_rl_np3o_cfg import AnymalDAlarmNP3ORunnerCfg

gym.register(
    id="Isaac-Velocity-Rough-AnymalD-NP3O-v0",
    entry_point="isaaclab_tasks.manager_based.locomotion.velocity.config.anymal_d.alarm_env:AlarmEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.alarm_env_cfg:AnymalDAlarmEnvCfg",
        "rsl_rl_np3o_cfg_entry_point": f"{agents.__name__}.rsl_rl_np3o_cfg:AnymalDAlarmNP3ORunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-AnymalD-NP3O-Play-v0",
    entry_point="isaaclab_tasks.manager_based.locomotion.velocity.config.anymal_d.alarm_env:AlarmEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.alarm_env_cfg:AnymalDAlarmEnvCfg_PLAY",
        "rsl_rl_np3o_cfg_entry_point": f"{agents.__name__}.rsl_rl_np3o_cfg:AnymalDAlarmNP3ORunnerCfg",
    },
)


# ===== Sagittarius 人馬 =====
gym.register(
    id="Isaac-Velocity-Rough-Sagittarius-NP3O-v0",
    entry_point="isaaclab_tasks.manager_based.locomotion.velocity.config.anymal_d.alarm_env:AlarmEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.sagittarius_env_cfg:SagittariusAlarmEnvCfg",
        "rsl_rl_np3o_cfg_entry_point": f"{agents.__name__}.rsl_rl_np3o_cfg:AnymalDAlarmNP3ORunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-Sagittarius-NP3O-Play-v0",
    entry_point="isaaclab_tasks.manager_based.locomotion.velocity.config.anymal_d.alarm_env:AlarmEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.sagittarius_env_cfg:SagittariusAlarmEnvCfg_PLAY",
        "rsl_rl_np3o_cfg_entry_point": f"{agents.__name__}.rsl_rl_np3o_cfg:AnymalDAlarmNP3ORunnerCfg",
    },
)


gym.register(
    id="Isaac-Velocity-Rough-Sagittarius-Lower-NP3O-v0",
    entry_point="isaaclab_tasks.manager_based.locomotion.velocity.config.anymal_d.alarm_env:AlarmEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.sagittarius_env_cfg:SagittariusLowerAlarmEnvCfg",
        "rsl_rl_np3o_cfg_entry_point": f"{agents.__name__}.rsl_rl_np3o_cfg:SagittariusLowerNP3ORunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-Sagittarius-Lower-NP3O-Play-v0",
    entry_point="isaaclab_tasks.manager_based.locomotion.velocity.config.anymal_d.alarm_env:AlarmEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.sagittarius_env_cfg:SagittariusLowerAlarmEnvCfg_PLAY",
        "rsl_rl_np3o_cfg_entry_point": f"{agents.__name__}.rsl_rl_np3o_cfg:SagittariusLowerNP3ORunnerCfg",
    },
)

# ===== Sagittarius 人馬對稱 =====
gym.register(
    id="Isaac-Velocity-Rough-Sagittarius-sym-NP3O-v0",
    entry_point="isaaclab_tasks.manager_based.locomotion.velocity.config.anymal_d.alarm_env:AlarmEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.sagittarius_env_cfg:SagittariusAlarmEnvCfg",
        "rsl_rl_np3o_cfg_entry_point": f"{agents.__name__}.rsl_rl_np3o_cfg:SagittariusNP3ORunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-Sagittarius-sym-NP3O-Play-v0",
    entry_point="isaaclab_tasks.manager_based.locomotion.velocity.config.anymal_d.alarm_env:AlarmEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.sagittarius_env_cfg:SagittariusAlarmEnvCfg_PLAY",
        "rsl_rl_np3o_cfg_entry_point": f"{agents.__name__}.rsl_rl_np3o_cfg:SagittariusNP3ORunnerCfg",
    },
)


# ===== Sagittarius 背上負載：PPO + LOAD 式架構（第一版，TRAINING_SPEC.md）=====
# S1 = 站好 + 姿態；S2 = + 負載速度、機身加速度；S3 = + 撞護欄（規格 7-5 的三個步驟）
# S2 用自己的 agent 設定（估測器學習率上限 1e-3）
for _stage in ("S1", "S2", "S3"):
    _runner = "SagittariusLoadS2PPORunnerCfg" if _stage == "S2" else "SagittariusLoadPPORunnerCfg"
    for _suffix, _cfg in (("", ""), ("-Play", "_PLAY")):
        gym.register(
            id=f"Isaac-Velocity-Rough-Sagittarius-LOAD-{_stage}{_suffix}-v0",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.sagittarius_load_env_cfg:SagittariusLoad{_stage}EnvCfg{_cfg}",
                "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_load_cfg:{_runner}",
            },
        )

# ===== 規格 8-2 的修正版（命令分布、兩個核、交錯分組；S1fix–S3fix 另外開左右對稱）=====
# S2probe = 從 S2 存檔接著練的短測試（不開左右對稱）；S1fix → S2fix → S3fix = 從頭訓練的正式版
for _name, _env_cfg, _runner in (
    ("S2probe", "SagittariusLoadS2FixEnvCfg", "SagittariusLoadProbePPORunnerCfg"),
    ("S1fix", "SagittariusLoadS1FixEnvCfg", "SagittariusLoadS1FixPPORunnerCfg"),
    ("S1r83", "SagittariusLoadS1R83EnvCfg", "SagittariusLoadS1FixPPORunnerCfg"),  # 規格 8-3 的獎勵
    # B1 / B2 用同一個 agent 設定（估測器學習率上限 1e-4），唯一差別是負載獎勵
    ("B1", "SagittariusLoadB1EnvCfg", "SagittariusLoadS1FixPPORunnerCfg"),
    ("B2", "SagittariusLoadB2EnvCfg", "SagittariusLoadS1FixPPORunnerCfg"),
    # v2 = 再加「持續後仰」扣分（兩組都有，LOAD_TEST 第十六批）
    ("B1v2", "SagittariusLoadB1V2EnvCfg", "SagittariusLoadS1FixPPORunnerCfg"),
    ("B2v2", "SagittariusLoadB2V2EnvCfg", "SagittariusLoadS1FixPPORunnerCfg"),
    ("S2fix", "SagittariusLoadS2FixEnvCfg", "SagittariusLoadS2FixPPORunnerCfg"),
    ("S3fix", "SagittariusLoadS3FixEnvCfg", "SagittariusLoadS2FixPPORunnerCfg"),
):
    for _suffix, _cfg in (("", ""), ("-Play", "_PLAY")):
        gym.register(
            id=f"Isaac-Velocity-Rough-Sagittarius-LOAD-{_name}{_suffix}-v0",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.sagittarius_load_env_cfg:{_env_cfg}{_cfg}",
                "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_load_cfg:{_runner}",
            },
        )

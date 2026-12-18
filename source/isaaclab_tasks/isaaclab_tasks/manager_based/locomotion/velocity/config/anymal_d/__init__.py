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

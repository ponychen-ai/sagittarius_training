# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from .go1_alarm_env_cfg import Go1AlarmEnvCfg, Go1AlarmEnvCfg_PLAY
from .go1_alarm_env import Go1AlarmEnv

import gymnasium as gym
from . import agents

from .agents.rsl_rl_np3o_cfg import Go1AlarmNP3ORunnerCfg

gym.register(
    id="Isaac-Velocity-Rough-Go1-NP3O-v0",
    entry_point="isaaclab_tasks.manager_based.locomotion.velocity.config.go1.go1_alarm_env:Go1AlarmEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go1_alarm_env_cfg:Go1AlarmEnvCfg",
        "rsl_rl_np3o_cfg_entry_point": f"{agents.__name__}.rsl_rl_np3o_cfg:Go1AlarmNP3ORunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-Go1-NP3O-Play-v0",
    entry_point="isaaclab_tasks.manager_based.locomotion.velocity.config.go1.go1_alarm_env:Go1AlarmEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go1_alarm_env_cfg:Go1AlarmEnvCfg_PLAY",
        "rsl_rl_np3o_cfg_entry_point": f"{agents.__name__}.rsl_rl_np3o_cfg:Go1AlarmNP3ORunnerCfg",
    },
)
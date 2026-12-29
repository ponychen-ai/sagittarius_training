"""
sagittarius_load_mdp.py — 第一版背上負載訓練的 MDP 元件（照 TRAINING_SPEC.md）

主要元件
- LoadSchedulerCommand（掛在 command manager，名字 "load"）：
  環境分組 G1/G2/G3、三種負載（固定箱、低摩擦箱、圓筒）、質量與摩擦、G3 途中出現、
  沒用到的負載停在地底、負載等級（質量課程）、撞護欄事件、按組記錄的指標。
  放在 command manager 是因為它每一步都會在「reset 之後、算 observation 之前」被呼叫。
- ZeroAwareVelocityCommand（名字 "base_velocity"）：
  各組不同的零命令機率、|v| < 0.1 設成 0、零命令錨點、課程用的「命令距離」與「沿命令方向的前進量」。
- 觀測：慣性參數標籤（顯式估測器的監督目標）、critic 用的負載真值、腳的位置。
- 獎勵（7-2、7-3）、終止 load_out、課程 terrain_levels_cmd / load_mass_curriculum。

座標系：機身座標 = base_link；籃子座標 = 機身座標平移 BASKET_POS_B（沒有旋轉）。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

import isaaclab.envs.mdp as mdp
import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.managers import CommandTerm, CommandTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.utils import configclass
from isaaclab.utils.warp import raycast_mesh

from . import sagittarius_load_math as lm

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# ---------------------------------------------------------------------------- 幾何（來自 URDF / 籃子網格）
BASKET_POS_B = (-0.15458, 0.0, 0.06)  # basket_joint origin（機身座標）
BASKET_INNER_HALF = (0.186, 0.137)  # 籃子內側半寬（basket_Link.STL：外 0.398×0.30，壁厚約 1.3 cm）
BASKET_RAIL_H = 0.032  # 護欄高度（籃底上表面 z=0 → 護欄頂 z=0.032）
BOX_SIZE = (0.20, 0.16, 0.16)  # 箱子（和夾取測試同一個箱子）
CYL_RADIUS, CYL_LENGTH, CYL_AXIS = 0.05, 0.20, 0  # 圓筒橫躺、軸沿機身 x → 會左右滾

GROUP_NAMES = ("G1", "G2", "G3")
G1, G2, G3 = 0, 1, 2  # 無負載 / 一開始就有 / 途中出現
TYPE_NAMES = ("fixed", "slide", "roll")
T_FIXED, T_SLIDE, T_ROLL = 0, 1, 2
JOINT_LOG_STEPS = 24  # 每幾個環境步更新一次「地形等級 × 質量」分布（= 每個 iteration 一次）


GROUP_CYCLE = 20  # 交錯分組：每 20 個環境一輪（20% / 45% / 35% = 4 / 9 / 7）


def assign_groups(ratios: Sequence[float], n: int, layout: str) -> torch.Tensor:
    """每個環境屬於哪一組。
    - "block"：連續區段（S1_v4、S2_v1 用的）。地形欄也是連續區段，所以某組只會碰到固定幾種地形。
    - "interleave"：用 env_id % 20 交錯（規格 8-2 第 4 點），每種地形裡三組的比例都一樣。
    """
    r = torch.tensor(ratios, dtype=torch.float)
    cum = torch.cumsum(r / r.sum(), 0)
    if layout == "block":
        idx, bounds = torch.arange(n), torch.round(cum * n)
    elif layout == "interleave":
        idx, bounds = torch.arange(n) % GROUP_CYCLE, torch.round(cum * GROUP_CYCLE)
    else:
        raise ValueError(f"group_layout 只能是 block / interleave，現在是 {layout}")
    return (idx >= bounds[0]).long() + (idx >= bounds[1]).long()


# ============================================================================ 負載排程
class LoadSchedulerCommand(CommandTerm):
    """背上負載的排程器。command = [負載在籃子裡?]（不給策略看，只是讓其他元件讀狀態）。"""

    cfg: "LoadSchedulerCommandCfg"

    def __init__(self, cfg: "LoadSchedulerCommandCfg", env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.box: RigidObject = env.scene[cfg.box_name]
        self.cyl: RigidObject = env.scene[cfg.cyl_name]
        n, dev = self.num_envs, self.device

        # ---- 固定分組（依環境編號）
        self.group = assign_groups(cfg.group_ratios, n, cfg.group_layout).to(dev)

        # ---- 每個環境的負載狀態
        self.load_type = torch.zeros(n, dtype=torch.long, device=dev)
        self.load_mass = torch.zeros(n, device=dev)
        self.load_mu = torch.zeros(n, device=dev)
        self.present = torch.zeros(n, dtype=torch.bool, device=dev)
        self.ever_present = torch.zeros(n, dtype=torch.bool, device=dev)
        self.appear_step = torch.full((n,), -1, dtype=torch.long, device=dev)  # G3：第幾步出現
        self.level = torch.zeros(n, dtype=torch.long, device=dev)  # 負載質量課程等級
        self.load_steps = torch.zeros(n, dtype=torch.long, device=dev)  # 這個 episode 負載在籃子裡幾步
        self._presence = torch.zeros(n, 1, device=dev)

        # ---- 撞護欄
        self.guard_armed = torch.ones(n, 4, dtype=torch.bool, device=dev)
        self.guard_events_step = torch.zeros(n, device=dev)  # 這一步的事件數
        self.guard_weighted_step = torch.zeros(n, device=dev)  # 這一步的速度加權事件和
        self.ep_guard_hits = torch.zeros(n, device=dev)
        self.ep_guard_weighted = torch.zeros(n, device=dev)
        self.ep_guard_vn_sum = torch.zeros(n, device=dev)  # 撞擊瞬間法向速度的總和（算平均 v_n）
        # 按「地形 × 負載種類」記錄（規格 7-5 第 3 步：加撞護欄獎勵之前先只記錄）
        self.terrain_names, self.env_terrain = self._terrain_of_envs()
        self.rail_ema = torch.full((len(self.terrain_names) * len(TYPE_NAMES), 3), float("nan"), device=dev)

        # ---- 零命令統計（每個 episode）
        self.ep_zero_time = torch.zeros(n, device=dev)
        self.ep_zero_speed_int = torch.zeros(n, device=dev)
        self.ep_zero_max_drift = torch.zeros(n, device=dev)

        # ---- 名目機身（這時 startup 隨機化還沒做，讀到的就是 URDF 的值）
        self.base_id = self.robot.find_bodies(cfg.base_body_name)[0][0]
        self.m_nom = self.robot.data.default_mass[:, self.base_id].to(dev).float()
        self.c_nom = self.robot.root_physx_view.get_coms()[:, self.base_id, :3].to(dev).float()
        self.I_nom = self.robot.data.default_inertia[:, self.base_id].to(dev).float().view(n, 3, 3)
        # 規格 1：名目 = 機身 + 空籃子（籃子是另一個 link，不隨機化；座標平移到機身座標）
        self.basket_id = self.robot.find_bodies(cfg.basket_body_name)[0][0]
        self.m_bk = self.robot.data.default_mass[:, self.basket_id].to(dev).float()
        self.c_bk = self.robot.root_physx_view.get_coms()[:, self.basket_id, :3].to(dev).float()
        self.c_bk = self.c_bk + torch.tensor(BASKET_POS_B, device=dev)
        self.I_bk = self.robot.data.default_inertia[:, self.basket_id].to(dev).float().view(n, 3, 3)
        self.m_nom, self.c_nom, self.I_nom = lm.combine_bodies(
            self.m_nom, self.c_nom, self.I_nom, self.m_bk, self.c_bk, self.I_bk
        )
        self.m_base = self.c_base = self.I_base = None  # 隨機化之後的值，第一次 reset 時快取

        # ---- 摩擦係數的 bucket（PhysX 材質數有上限，不能每次都用新的值）
        k = cfg.friction_buckets
        self.slide_mu_buckets = torch.linspace(*cfg.slide_friction_range, k)
        self.roll_mu_buckets = torch.linspace(*cfg.roll_friction_range, k)

        # ---- 常數
        self.basket_pos_b = torch.tensor(BASKET_POS_B, device=dev)
        self.box_half = torch.tensor(BOX_SIZE, device=dev) / 2
        self.box_I_unit = lm.box_inertia(torch.ones(1, device=dev), BOX_SIZE)[0]
        self.cyl_I_unit = lm.cylinder_inertia(torch.ones(1, device=dev), CYL_RADIUS, CYL_LENGTH, CYL_AXIS)[0]
        self.park_box = torch.tensor(cfg.park_offset, device=dev)
        self.park_cyl = self.park_box + torch.tensor([0.6, 0.0, 0.0], device=dev)

        # ---- 按組的指標（指數移動平均，每結束一個 episode 更新一次）
        self.ema: dict[str, torch.Tensor] = {}
        # 課程監看：最近 4096 個 episode 的前進比例（全部 / 近平地），以及地形等級 × 質量的聯合分布
        self.progress_buf = {"all": torch.empty(0, device=dev), "flat": torch.empty(0, device=dev)}
        self.joint_share: dict[str, float] = {}

    # ------------------------------------------------------------------ 介面
    @property
    def command(self) -> torch.Tensor:
        return self._presence

    def mass_cap(self, env_ids=slice(None)) -> torch.Tensor:
        c = self.cfg
        return torch.clamp(c.mass_base + self.level[env_ids].float() * c.mass_per_level, max=c.mass_max)

    def load_state_b(self):
        """負載在機身座標的 (位置, 相對速度, 旋轉矩陣 物體→機身)，以及在籃子座標的位置。"""
        is_cyl = (self.load_type == T_ROLL)[:, None]
        pos_w = torch.where(is_cyl, self.cyl.data.root_pos_w, self.box.data.root_pos_w)
        quat_w = torch.where(is_cyl, self.cyl.data.root_quat_w, self.box.data.root_quat_w)
        vel_w = torch.where(is_cyl, self.cyl.data.root_lin_vel_w, self.box.data.root_lin_vel_w)
        bq = self.robot.data.root_quat_w
        bp = self.robot.data.root_pos_w
        r_w = pos_w - bp
        pos_b = math_utils.quat_apply_inverse(bq, r_w)
        # 機身在負載位置那一點的速度 = v_b + ω × r
        v_point = self.robot.data.root_lin_vel_w + torch.cross(self.robot.data.root_ang_vel_w, r_w, dim=-1)
        vrel_b = math_utils.quat_apply_inverse(bq, vel_w - v_point)
        R_b = math_utils.matrix_from_quat(math_utils.quat_mul(math_utils.quat_conjugate(bq), quat_w))
        return pos_b, vrel_b, R_b, pos_b - self.basket_pos_b

    def load_inertia_b(self) -> torch.Tensor:
        """負載對自己質心的慣量，轉到機身座標。"""
        _, _, R_b, _ = self.load_state_b()
        I_local = torch.where(
            (self.load_type == T_ROLL)[:, None, None], self.cyl_I_unit, self.box_I_unit
        ) * self.load_mass[:, None, None]
        return R_b @ I_local @ R_b.transpose(1, 2)

    # ------------------------------------------------------------------ reset
    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

        # 機身的隨機化值（startup 事件已經做完）只讀一次
        if self.m_base is None:
            self._cache_base_props()

        # 結束的 episode 先記指標（初次 reset 時 episode 長度是 0，跳過）
        ended = env_ids[self._env.episode_length_buf[env_ids] > 0]
        if len(ended) > 0:
            self._log_episode_end(ended)

        extras = super().reset(env_ids)  # 會呼叫 _resample → _resample_command
        extras.update({k: v.item() for k, v in self.ema.items()})
        for name, buf in self.progress_buf.items():
            if len(buf) > 0:
                q = torch.quantile(buf, torch.tensor([0.25, 0.5, 0.75], device=self.device)).tolist()
                extras.update({f"progress_{name}_p{p}": v for p, v in zip((25, 50, 75), q)})
        extras.update(self.joint_share)
        rail = self.rail_ema.tolist()
        for i, vals in enumerate(rail):
            tag = f"{self.terrain_names[i // len(TYPE_NAMES)]}_{TYPE_NAMES[i % len(TYPE_NAMES)]}"
            for key, v in zip(("rail_hits", "rail_weighted", "rail_vn"), vals):
                if v == v:  # NaN = 還沒有資料
                    extras[f"{key}_{tag}"] = v
        for g, name in enumerate(GROUP_NAMES[1:], start=1):
            sel = self.group == g
            extras[f"load_cap_kg_{name}"] = self.mass_cap()[sel].mean().item() if sel.any() else 0.0
        return extras

    def _resample_command(self, env_ids: Sequence[int]):
        """每個 episode 開始時呼叫一次（resampling_time_range 設很大，所以只有 reset 會觸發）。"""
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        n = len(env_ids)
        c = self.cfg
        # 負載種類（各組內均勻抽）
        probs = torch.tensor(c.type_probs, device=self.device)
        self.load_type[env_ids] = torch.multinomial(probs / probs.sum(), n, replacement=True)
        self.present[env_ids] = False
        self.ever_present[env_ids] = False
        self.load_steps[env_ids] = 0
        self.appear_step[env_ids] = -1
        self.guard_armed[env_ids] = True
        self.ep_guard_hits[env_ids] = 0.0
        self.ep_guard_weighted[env_ids] = 0.0
        self.ep_guard_vn_sum[env_ids] = 0.0
        self.ep_zero_time[env_ids] = 0.0
        self.ep_zero_speed_int[env_ids] = 0.0
        self.ep_zero_max_drift[env_ids] = 0.0

        # 兩個負載都先停車
        self._park(env_ids, box=True, cyl=True)

        grp = self.group[env_ids]
        g2 = env_ids[grp == G2]
        g3 = env_ids[grp == G3]
        if len(g2) > 0:
            self._spawn_load(g2)
        if len(g3) > 0:
            t = torch.empty(len(g3), device=self.device).uniform_(*c.appear_time_range)
            self.appear_step[g3] = (t / self._env.step_dt).long()

    # ------------------------------------------------------------------ 每一步
    def _update_command(self):
        # G3：時間到就把負載瞬移進籃子
        due = (self.appear_step >= 0) & (self._env.episode_length_buf >= self.appear_step) & ~self.present
        due_ids = due.nonzero(as_tuple=False).flatten()
        if len(due_ids) > 0:
            self._spawn_load(due_ids)
            self.appear_step[due_ids] = -1

        # 沒用到的負載每一步拉回地底（避免一直往下掉）
        box_parked = ~self.present | (self.load_type == T_ROLL)
        cyl_parked = ~self.present | (self.load_type != T_ROLL)
        self._park(box_parked.nonzero(as_tuple=False).flatten(), box=True, cyl=False)
        self._park(cyl_parked.nonzero(as_tuple=False).flatten(), box=False, cyl=True)

        self._presence[:, 0] = self.present.float()
        self.load_steps += self.present
        if self._env.common_step_counter % JOINT_LOG_STEPS == 0:
            self._update_joint_hist()
        self._update_guardrail()
        self._update_zero_cmd_stats()

    def _update_metrics(self):
        pass

    # ------------------------------------------------------------------ 內部
    def _terrain_of_envs(self) -> tuple[list[str], torch.Tensor]:
        """每個環境站在哪一種地形（課程地形的每一欄固定一種，分法和 TerrainGenerator 相同）。"""
        terrain = self._env.scene.terrain
        gen = getattr(terrain.cfg, "terrain_generator", None)
        if gen is not None and len(gen.sub_terrains) == 1:  # 只有一種地形（樓梯測試）
            return list(gen.sub_terrains), torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        if gen is None or not gen.curriculum or not hasattr(terrain, "terrain_types"):
            return ["all"], torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        p = torch.tensor([c.proportion for c in gen.sub_terrains.values()], dtype=torch.double)
        cum = torch.cumsum(p / p.sum(), 0)
        cols = torch.arange(gen.num_cols, dtype=torch.double) / gen.num_cols + 0.001
        col_to_sub = (cols[:, None] < cum[None, :]).long().argmax(dim=1).to(self.device)
        return list(gen.sub_terrains.keys()), col_to_sub[terrain.terrain_types.long()]

    def log_progress(self, ids: torch.Tensor, ratio: torch.Tensor):
        """記錄沒終止的 episode 的「前進量 / 命令距離」，用來決定升級門檻。
        地形裡沒有純平地，所以「flat」= 斜坡類、等級 ≤ 1（坡度 ≤ 0.08，約 4.6° 以下）。"""
        slope = torch.tensor(["slope" in n for n in self.terrain_names], device=self.device)
        flat = slope[self.env_terrain[ids]] & (self._env.scene.terrain.terrain_levels[ids] <= 1)
        for name, vals in (("all", ratio), ("flat", ratio[flat])):
            self.progress_buf[name] = torch.cat([self.progress_buf[name], vals])[-4096:]

    def log_eligible(self, eligible: torch.Tensor):
        """有資格更新負載等級的 episode 比例（分母 = 負載組結束的 episode）。"""
        if len(eligible) == 0:
            return
        a, m, key = self.cfg.metric_ema, eligible.float().mean(), "level_eligible_frac"
        self.ema[key] = m if key not in self.ema else (1 - a) * self.ema[key] + a * m

    def _update_joint_hist(self):
        """地形等級 × 抽到的質量（目前在籃子裡的負載）：2D 直方圖給 runner 畫圖，9 格比例記成純量。"""
        levels = getattr(self._env.scene.terrain, "terrain_levels", None)
        if levels is None or not self.present.any():
            return
        rows, cols = self._env.scene.terrain.max_terrain_level, math.ceil(self.cfg.mass_max)
        lv = levels[self.present].long()
        mb = self.load_mass[self.present].long().clamp(0, cols - 1)
        hist = torch.bincount(lv * cols + mb, minlength=rows * cols).view(rows, cols).float()
        self._env.extras["heatmaps"] = {"Curriculum/terrain_x_mass": (hist, "load mass (kg)", "terrain level")}
        share = hist / hist.sum()
        for t_name, r0, r1 in (("T0-2", 0, 3), ("T3-5", 3, 6), ("T6-9", 6, rows)):
            for m_name, c0, c1 in (("M0-3", 0, 3), ("M3-6", 3, 6), ("M6-10", 6, cols)):
                self.joint_share[f"joint_{t_name}_{m_name}"] = share[r0:r1, c0:c1].sum().item()

    def _log_rail(self, ids: torch.Tensor):
        """[每回合撞擊次數, 每回合速度加權和, 每次撞擊的平均 v_n]，按地形 × 負載種類做移動平均。"""
        ids = ids[self.ever_present[ids]]
        k = self.rail_ema.shape[0]
        cell = self.env_terrain[ids] * len(TYPE_NAMES) + self.load_type[ids]
        hits = self.ep_guard_hits[ids]
        data = torch.stack([torch.ones_like(hits), hits, self.ep_guard_weighted[ids], self.ep_guard_vn_sum[ids]], -1)
        tot = torch.zeros(k, 4, device=self.device).index_add_(0, cell, data)
        new = torch.stack([tot[:, 1] / tot[:, 0], tot[:, 2] / tot[:, 0], tot[:, 3] / tot[:, 1]], -1)  # 沒資料 → NaN
        a = self.cfg.metric_ema
        mixed = torch.where(self.rail_ema.isnan(), new, (1 - a) * self.rail_ema + a * new)
        self.rail_ema = torch.where(new.isnan(), self.rail_ema, mixed)

    def _cache_base_props(self):
        n = self.num_envs
        self.m_base = self.robot.root_physx_view.get_masses()[:, self.base_id].to(self.device).float()
        self.c_base = self.robot.root_physx_view.get_coms()[:, self.base_id, :3].to(self.device).float()
        self.I_base = self.robot.root_physx_view.get_inertias()[:, self.base_id].to(self.device).float().view(n, 3, 3)
        # 隨機化後的機身 + 空籃子
        self.m_base, self.c_base, self.I_base = lm.combine_bodies(
            self.m_base, self.c_base, self.I_base, self.m_bk, self.c_bk, self.I_bk
        )

    def _spawn_load(self, env_ids: torch.Tensor):
        """在籃子裡放一個負載：抽質量與摩擦、位置隨機、底面在籃底上方 drop_height、速度歸零。"""
        c = self.cfg
        n = len(env_ids)
        # 質量：0 ～ 目前等級的上限（下限 mass_min，PhysX 不能是 0）
        cap = self.mass_cap(env_ids)
        mass = torch.empty(n, device=self.device).uniform_(*c.mass_fraction) * cap
        self.load_mass[env_ids] = torch.clamp(mass, min=c.mass_min)
        ltype = self.load_type[env_ids]
        is_cyl = ltype == T_ROLL

        # 籃子座標下的放置位置（在可放範圍內均勻抽）
        hx, hy = BASKET_INNER_HALF
        half_xy = torch.where(
            is_cyl[:, None],
            torch.tensor([CYL_LENGTH / 2, CYL_RADIUS], device=self.device),
            self.box_half[:2],
        )
        free = torch.clamp(torch.tensor([hx, hy], device=self.device) - half_xy - c.pos_margin, min=0.0)
        xy = (torch.rand(n, 2, device=self.device) * 2 - 1) * free * c.pos_fraction
        half_z = torch.where(is_cyl, torch.full_like(mass, CYL_RADIUS), torch.full_like(mass, self.box_half[2].item()))
        pos_k = torch.cat([xy, (half_z + c.drop_height)[:, None]], dim=-1)

        # 轉到世界座標（用目前機身姿態）
        bq = self.robot.data.root_quat_w[env_ids]
        bp = self.robot.data.root_pos_w[env_ids]
        pos_w = bp + math_utils.quat_apply(bq, pos_k + self.basket_pos_b)
        state = torch.zeros(n, 13, device=self.device)
        state[:, :3] = pos_w
        state[:, 3:7] = bq  # 和籃子同方向
        box_ids, cyl_ids = env_ids[~is_cyl], env_ids[is_cyl]
        if len(box_ids) > 0:
            self.box.write_root_state_to_sim(state[~is_cyl], box_ids)
        if len(cyl_ids) > 0:
            self.cyl.write_root_state_to_sim(state[is_cyl], cyl_ids)

        # 質量（慣量等比例縮放）與摩擦
        self._set_mass(self.box, box_ids)
        self._set_mass(self.cyl, cyl_ids)
        self._set_friction(env_ids, ltype)

        self.present[env_ids] = True
        self.ever_present[env_ids] = True
        self.guard_armed[env_ids] = True

    def _set_mass(self, obj: RigidObject, env_ids: torch.Tensor):
        if len(env_ids) == 0:
            return
        ids_cpu = env_ids.cpu()
        masses = obj.root_physx_view.get_masses()
        new_m = self.load_mass[env_ids].cpu()
        masses[ids_cpu] = new_m.view(-1, *masses.shape[1:])
        obj.root_physx_view.set_masses(masses, ids_cpu)
        inertias = obj.root_physx_view.get_inertias()
        ratio = new_m / obj.data.default_mass[ids_cpu].view(-1)
        inertias[ids_cpu] = obj.data.default_inertia[ids_cpu] * ratio.view(-1, *([1] * (inertias.dim() - 1)))
        obj.root_physx_view.set_inertias(inertias, ids_cpu)

    def _set_friction(self, env_ids: torch.Tensor, ltype: torch.Tensor):
        c = self.cfg
        n = len(env_ids)
        k = c.friction_buckets
        idx = torch.randint(0, k, (n,))
        lt = ltype.cpu()
        mu = torch.full((n,), c.fixed_friction)
        mu = torch.where(lt == T_SLIDE, self.slide_mu_buckets[idx], mu)
        mu = torch.where(lt == T_ROLL, self.roll_mu_buckets[idx], mu)
        self.load_mu[env_ids] = mu.to(self.device)
        for obj, sel in ((self.box, lt != T_ROLL), (self.cyl, lt == T_ROLL)):
            if not sel.any():
                continue
            ids_cpu = env_ids.cpu()[sel]
            mats = obj.root_physx_view.get_material_properties()
            mats[ids_cpu, :, 0] = mu[sel][:, None] * c.friction_scale  # static
            mats[ids_cpu, :, 1] = mu[sel][:, None] * c.friction_scale  # dynamic
            mats[ids_cpu, :, 2] = 0.0  # restitution
            obj.root_physx_view.set_material_properties(mats, ids_cpu)

    def _park(self, env_ids: torch.Tensor, box: bool, cyl: bool):
        if len(env_ids) == 0:
            return
        origins = self._env.scene.env_origins[env_ids]
        state = torch.zeros(len(env_ids), 13, device=self.device)
        state[:, 3] = 1.0
        if box:
            state[:, :3] = origins + self.park_box
            self.box.write_root_state_to_sim(state, env_ids)
        if cyl:
            state[:, :3] = origins + self.park_cyl
            self.cyl.write_root_state_to_sim(state.clone(), env_ids)

    def _update_guardrail(self):
        c = self.cfg
        _, vrel_b, R_b, pos_k = self.load_state_b()
        is_cyl = (self.load_type == T_ROLL)[:, None]
        ext = torch.where(
            is_cyl,
            lm.cylinder_half_extents_in_frame(R_b, CYL_RADIUS, CYL_LENGTH / 2, CYL_AXIS),
            lm.box_half_extents_in_frame(R_b, self.box_half),
        )
        gaps = lm.wall_gaps(pos_k, ext, BASKET_INNER_HALF)
        events, v_n, self.guard_armed = lm.guardrail_events(
            gaps, vrel_b[:, :2], self.guard_armed, c.contact_gap, c.release_gap
        )
        # 只算「在籃子裡、而且還在護欄高度以內」的負載
        valid = (self.present & (pos_k[:, 2] < BASKET_RAIL_H + 0.2))[:, None]
        events = events & valid
        weight = torch.clamp(v_n / c.guard_speed_norm, 0.0, 1.0) * (v_n >= c.guard_min_speed)
        self.guard_events_step = events.float().sum(-1)
        self.guard_weighted_step = (events.float() * weight).sum(-1)
        self.ep_guard_hits += self.guard_events_step
        self.ep_guard_weighted += self.guard_weighted_step
        self.ep_guard_vn_sum += (events.float() * v_n.clamp(min=0.0)).sum(-1)

    def _update_zero_cmd_stats(self):
        vel_term = self._env.command_manager.get_term(self.cfg.velocity_command_name)
        zero = vel_term.is_zero
        dt = self._env.step_dt
        speed = torch.norm(self.robot.data.root_lin_vel_b[:, :2], dim=-1)
        drift = torch.norm(self.robot.data.root_pos_w[:, :2] - vel_term.anchor_xy, dim=-1)
        self.ep_zero_time += zero.float() * dt
        self.ep_zero_speed_int += zero.float() * speed * dt
        self.ep_zero_max_drift = torch.where(zero, torch.maximum(self.ep_zero_max_drift, drift), self.ep_zero_max_drift)

    def _log_episode_end(self, ids: torch.Tensor):
        self._log_rail(ids)
        tm = self._env.termination_manager
        terminated = tm.terminated[ids]
        load_out = tm.get_term("load_out")[ids] if "load_out" in tm.active_terms else torch.zeros_like(terminated)
        fall = terminated & ~load_out
        zt = self.ep_zero_time[ids]
        zero_speed = torch.where(zt > 0, self.ep_zero_speed_int[ids] / zt.clamp(min=1e-6), torch.zeros_like(zt))
        stats = {
            "fall_rate": fall.float(),
            "load_out_rate": load_out.float(),
            "guard_hits": self.ep_guard_hits[ids],
            "guard_weighted": self.ep_guard_weighted[ids],
        }
        zstats = {"zero_cmd_speed": zero_speed, "zero_cmd_max_drift": self.ep_zero_max_drift[ids]}
        a = self.cfg.metric_ema
        grp = self.group[ids]
        for g, gname in enumerate(GROUP_NAMES):
            sel = grp == g
            if not sel.any():
                continue
            items = list(stats.items()) + [(k, v) for k, v in zstats.items()]
            for key, val in items:
                if key in zstats:
                    s = sel & (zt > 0)
                    if not s.any():
                        continue
                    m = val[s].mean()
                else:
                    m = val[sel].mean()
                name = f"{key}_{gname}"
                self.ema[name] = m if name not in self.ema else (1 - a) * self.ema[name] + a * m


@configclass
class LoadSchedulerCommandCfg(CommandTermCfg):
    class_type: type = LoadSchedulerCommand
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)  # 只在 reset 時抽

    asset_name: str = "robot"
    box_name: str = "load_box"
    cyl_name: str = "load_cyl"
    base_body_name: str = "base_link"
    basket_body_name: str = "basket_Link"
    velocity_command_name: str = "base_velocity"

    group_ratios: tuple[float, float, float] = (0.20, 0.45, 0.35)  # G1 / G2 / G3（規格 3）
    group_layout: str = "block"  # "block" 或 "interleave"（見 assign_groups）
    type_probs: tuple[float, float, float] = (1.0, 1.0, 1.0)  # 固定箱 / 低摩擦箱 / 圓筒（組內均勻）
    fixed_friction: float = 1.0  # 「固定箱子」：μ=1 > tan30°，上樓梯也不會滑（Isaac Lab 不能在執行中 weld）
    slide_friction_range: tuple[float, float] = (0.05, 0.5)  # 低摩擦箱（規格 4）
    roll_friction_range: tuple[float, float] = (0.2, 0.5)  # 圓筒（規格沒寫；baseline 測試用 0.2）
    friction_buckets: int = 32
    # 引擎取「負載和籃子的平均」（LOAD_TEST 第十三批 6）。籃子 μ = 0、這裡設 2 → 實際剛好是 μ；
    # 1 = 舊行為（籃子 μ = 1，實際變成 (μ+1)/2），留給舊任務重現舊數字
    friction_scale: float = 1.0

    mass_min: float = 0.2  # PhysX 質量不能是 0
    mass_base: float = 3.0  # 負載課程：上限 = 3 + 等級 × 0.5，最高 10 kg（規格 6）
    mass_per_level: float = 0.5
    mass_max: float = 10.0
    mass_fraction: tuple[float, float] = (0.0, 1.0)  # 在上限的幾成之間均勻抽（評估時設 (1, 1) = 固定質量）

    appear_time_range: tuple[float, float] = (1.0, 12.0)  # G3：reset 後幾秒出現（episode 20 s）
    drop_height: float = 0.02  # 出現在籃底上方 2 cm（規格 4）
    pos_margin: float = 0.005
    pos_fraction: float = 1.0  # 1 = 籃子裡可放的範圍全部都用
    park_offset: tuple[float, float, float] = (0.0, 0.0, -3.0)  # 停車位置（相對環境原點，地底）

    contact_gap: float = 0.001  # 撞護欄：距離 < 1 mm 算接觸
    release_gap: float = 0.003  # 離開 3 mm 以上才算下一次（LOAD_TEST 的定義）
    guard_min_speed: float = 0.05  # 速度加權版：v_n < 0.05 m/s 不算
    guard_speed_norm: float = 0.3  # 速度加權版：clip(v_n / 0.3, 0, 1)

    metric_ema: float = 0.02


# ============================================================================ 速度命令（零命令 + 錨點 + 命令距離）
DIR_NAMES = ("fwd", "diag", "side", "back")  # 命令和身體正前方的夾角：< 15°、15–60°、60–120°、> 120°
DIR_EDGES_DEG = (15.0, 60.0, 120.0)
UPSTAIRS_TERRAIN, UPSTAIRS_MIN_LEVEL = "pyramid_stairs_inv", 6  # 「高樓梯」= 上樓地形、等級 ≥ 6（階高約 16–23 cm）


class ZeroAwareVelocityCommand(UniformVelocityCommand):
    cfg: "ZeroAwareVelocityCommandCfg"

    def __init__(self, cfg: "ZeroAwareVelocityCommandCfg", env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.is_zero = torch.zeros(n, dtype=torch.bool, device=dev)
        self.anchor_xy = torch.zeros(n, 2, device=dev)
        self._need_anchor = torch.ones(n, dtype=torch.bool, device=dev)
        # 課程用（規格 6 的 DistanceTracker）：命令距離 Σ‖c_xy‖dt、沿命令方向的前進量 Σmax(0, v·ĉ)dt
        self.cmd_dist = torch.zeros(n, device=dev)
        self.progress = torch.zeros(n, device=dev)
        # 按命令方向分開記的 [命令距離, 前進量]（規格 8-2 第 5 點），只記錄、不影響課程
        self.dir_edges = torch.deg2rad(torch.tensor(DIR_EDGES_DEG, device=dev))
        self.dir_sums = torch.zeros(n, len(DIR_NAMES), 2, device=dev)
        self.on_high_stairs = torch.zeros(n, dtype=torch.bool, device=dev)  # 這個 episode 是不是在高樓梯上
        self.dir_ema = {k: torch.zeros(len(DIR_NAMES), 2, device=dev) for k in ("all", "stairs")}

    def _log_directions(self, ids) -> dict[str, float]:
        """把結束的 episode 併進移動平均，回傳各方向的「前進量 / 命令距離」。"""
        a, sums, high, out = self.cfg.dir_metric_ema, self.dir_sums[ids], self.on_high_stairs[ids], {}
        for key, part in (("all", sums), ("stairs", sums[high])):
            if len(part) > 0:
                self.dir_ema[key] = (1 - a) * self.dir_ema[key] + a * part.sum(0)
            for name, (dist, prog) in zip(DIR_NAMES, self.dir_ema[key].tolist()):
                if dist > 0:
                    out[f"progress_{name}_{key}"] = prog / dist
        self.dir_sums[ids] = 0.0
        # 課程已經先更新過，這裡讀到的就是下一個 episode 的地形等級
        load_term = self._env.command_manager.get_term(self.cfg.load_command_name)
        levels = getattr(self._env.scene.terrain, "terrain_levels", None)
        if levels is not None and UPSTAIRS_TERRAIN in load_term.terrain_names:
            up = load_term.env_terrain[ids] == load_term.terrain_names.index(UPSTAIRS_TERRAIN)
            self.on_high_stairs[ids] = up & (levels[ids] >= UPSTAIRS_MIN_LEVEL)
        return out

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        extras = super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        extras.update(self._log_directions(ids))
        self.cmd_dist[ids] = 0.0
        self.progress[ids] = 0.0
        self._need_anchor[ids] = True
        self.is_zero[ids] = False
        return extras

    def _update_metrics(self):
        super()._update_metrics()
        # 在重抽命令「之前」累積，所以用的是這一步真正執行的命令；剛 reset 的環境跳過
        yaw_q = math_utils.yaw_quat(self.robot.data.root_quat_w)
        cmd_b = torch.cat([self.vel_command_b[:, :2], torch.zeros_like(self.vel_command_b[:, :1])], dim=-1)
        cmd_w = math_utils.quat_apply(yaw_q, cmd_b)[:, :2]
        speed = torch.norm(cmd_w, dim=-1)
        along = (self.robot.data.root_lin_vel_w[:, :2] * cmd_w).sum(-1) / speed.clamp(min=1e-6)
        dt = self._env.step_dt * (self._env.episode_length_buf > 0)
        self.cmd_dist += speed * dt
        step = torch.stack([speed * dt, along.clamp(min=0.0) * (speed > 0) * dt], dim=-1)
        self.progress += step[:, 1]
        angle = torch.atan2(self.vel_command_b[:, 1], self.vel_command_b[:, 0]).abs()
        self.dir_sums[torch.arange(self.num_envs, device=self.device), torch.bucketize(angle, self.dir_edges)] += step

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        # 一部分改成「純往前」：vy = 0，vx 在 [零命令門檻, vx 上限] 均勻抽；轉向維持原設定
        if self.cfg.forward_only_prob > 0.0:
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
            fwd = env_ids[torch.rand(len(env_ids), device=self.device) < self.cfg.forward_only_prob]
            vx = torch.empty(len(fwd), device=self.device)
            self.vel_command_b[fwd, 0] = vx.uniform_(self.cfg.zero_threshold, self.cfg.ranges.lin_vel_x[1])
            self.vel_command_b[fwd, 1] = 0.0
        # 各組不同的零命令機率（取代 rel_standing_envs）
        load_term = self._env.command_manager.get_term(self.cfg.load_command_name)
        probs = torch.tensor(self.cfg.standing_prob_per_group, device=self.device)[load_term.group[env_ids]]
        r = torch.rand(len(env_ids), device=self.device)
        self.is_standing_env[env_ids] = r < probs

    def _update_command(self):
        super()._update_command()
        cmd = self.vel_command_b
        # |v| < 0.1 m/s 一律設成 0（零就是真的零）
        small_lin = torch.norm(cmd[:, :2], dim=-1) < self.cfg.zero_threshold
        cmd[small_lin, :2] = 0.0
        cmd[cmd[:, 2].abs() < self.cfg.zero_threshold, 2] = 0.0
        zero_now = torch.all(cmd == 0.0, dim=-1)

        root_xy = self.robot.data.root_pos_w[:, :2]
        # 命令剛變成 0（或 reset 後第一步就是 0）→ 記錄錨點
        new_anchor = zero_now & (~self.is_zero | self._need_anchor)
        self.anchor_xy[new_anchor] = root_xy[new_anchor]
        self._need_anchor[:] = False
        self.is_zero = zero_now


@configclass
class ZeroAwareVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = ZeroAwareVelocityCommand
    load_command_name: str = "load"
    standing_prob_per_group: tuple[float, float, float] = (0.125, 0.175, 0.50)  # G1 10–15%、G2 15–20%、G3 50%
    zero_threshold: float = 0.1
    forward_only_prob: float = 0.0  # 每次重抽時，改抽「純往前」命令的機率（規格 8-2 第 1 點）
    dir_metric_ema: float = 0.02


# ============================================================================ 觀測
def _load_term(env: ManagerBasedRLEnv, name: str = "load") -> LoadSchedulerCommand:
    return env.command_manager.get_term(name)


def load_inertia_label(env: ManagerBasedRLEnv, label_type: str = "log_cholesky", command_name: str = "load"):
    """顯式估測器的監督目標：（機身 + 籃子 + 負載）相對名目（機身 + 空籃子）的 10 維慣性參數差（機身座標）。"""
    t = _load_term(env, command_name)
    if t.m_base is None:  # 管理器初始化時探測維度用
        return torch.zeros(env.num_envs, 10, device=env.device)
    pos_b, _, _, _ = t.load_state_b()
    m_load = t.load_mass * t.present.float()
    I_load = t.load_inertia_b() * t.present.float()[:, None, None]
    return lm.inertia_label(label_type, t.m_base, t.c_base, t.I_base, m_load, pos_b, I_load, t.m_nom, t.c_nom, t.I_nom)


def load_privileged(env: ManagerBasedRLEnv, command_name: str = "load"):
    """critic 用的負載真值：[在籃子裡, 質量, 籃子座標位置(3), 相對速度(3), μ, 種類 one-hot(3)] = 12 維。"""
    t = _load_term(env, command_name)
    pres = t.present.float()[:, None]
    _, vrel_b, _, pos_k = t.load_state_b()
    onehot = torch.nn.functional.one_hot(t.load_type, 3).float()
    return torch.cat(
        [pres, t.load_mass[:, None] * pres, pos_k * pres, vrel_b * pres, t.load_mu[:, None] * pres, onehot * pres],
        dim=-1,
    )


def feet_pos_b(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg):
    """腳在機身座標的位置（critic 用，代替「腳高」）。"""
    asset: Articulation = env.scene[asset_cfg.name]
    p = asset.data.body_pos_w[:, asset_cfg.body_ids] - asset.data.root_pos_w[:, None]
    q = asset.data.root_quat_w[:, None].expand(-1, p.shape[1], -1)
    return math_utils.quat_apply_inverse(q.reshape(-1, 4), p.reshape(-1, 3)).view(env.num_envs, -1)


# ============================================================================ 獎勵（8-2 第 2 點：粗 + 細兩個核）
def track_lin_vel_xy_dual(env: ManagerBasedRLEnv, command_name: str, std_coarse: float = 0.5, std_fine: float = 0.25):
    """0.5·exp(−e²/粗²) + 0.5·exp(−e²/細²)：粗核讓早期學得動，細核讓「慢慢走」和「站著」分得出來。"""
    return 0.5 * (mdp.track_lin_vel_xy_exp(env, std_coarse, command_name)
                  + mdp.track_lin_vel_xy_exp(env, std_fine, command_name))


def track_ang_vel_z_dual(env: ManagerBasedRLEnv, command_name: str, std_coarse: float = 0.5, std_fine: float = 0.25):
    """同上，轉向角速度。"""
    return 0.5 * (mdp.track_ang_vel_z_exp(env, std_coarse, command_name)
                  + mdp.track_ang_vel_z_exp(env, std_fine, command_name))


# ============================================================================ 獎勵（8-3：讓爬樓梯划算）
FOOT_RADIUS = 0.0415  # 腳球半徑（URDF）：腳底高 = 腳球中心 − 半徑，踩在地上時 = 0


def on_stairs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """這個環境的地形是不是樓梯（上、下都算）。"""
    t = _load_term(env)
    return torch.tensor(["stairs" in n for n in t.terrain_names], device=env.device)[t.env_terrain]


def track_lin_vel_xy_terrain(env: ManagerBasedRLEnv, command_name: str):
    """樓梯只用粗核（滿分仍是 1），其他地形用粗 + 細兩個核。"""
    return torch.where(on_stairs(env), mdp.track_lin_vel_xy_exp(env, 0.5, command_name),
                       track_lin_vel_xy_dual(env, command_name))


def track_ang_vel_z_terrain(env: ManagerBasedRLEnv, command_name: str):
    """同上，轉向角速度。"""
    return torch.where(on_stairs(env), mdp.track_ang_vel_z_exp(env, 0.5, command_name),
                       track_ang_vel_z_dual(env, command_name))


def terrain_pitch(env: ManagerBasedRLEnv, half_x: float = 0.5, half_y: float = 0.3,
                  sensor_name: str = "height_scanner") -> torch.Tensor:
    """機身附近地形的坡度角 θ_t（rad，前方較高 = 正）。
    高度點在 yaw 對齊的座標裡是固定格子，擬合 z = a + b·x + c·y，θ_t = atan(b)。"""
    sensor: RayCaster = env.scene.sensors[sensor_name]
    xy = sensor.ray_starts[0, :, :2]
    near = (xy[:, 0].abs() <= half_x + 1e-3) & (xy[:, 1].abs() <= half_y + 1e-3)
    A = torch.cat([torch.ones_like(xy[near, :1]), xy[near]], dim=-1)
    z = sensor.data.ray_hits_w[:, near, 2]
    z = torch.where(z.isfinite(), z, (sensor.data.pos_w[:, 2:3] - 0.6))  # 沒打到地形的點
    return torch.atan(z @ torch.linalg.pinv(A)[1])


def base_pitch(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """機身 pitch（rad，抬頭 = 正，和 θ_t 同方向）。"""
    return torch.asin((-env.scene[asset_cfg.name].data.projected_gravity_b[:, 0]).clamp(-1.0, 1.0))


def roll_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """左右傾斜 g_y²。"""
    return env.scene[asset_cfg.name].data.projected_gravity_b[:, 1] ** 2


def pitch_rel_terrain_l2(env: ManagerBasedRLEnv):
    """sin²(θ_base − θ_t)：機身和地形坡度平行就不扣分。"""
    return torch.sin(base_pitch(env) - terrain_pitch(env)) ** 2


def feet_height(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, sensor_name: str = "height_scanner"):
    """每隻腳的腳底離正下方地面多高（直接對地形網格打射線；10 cm 的高度點格子在台階邊緣太粗）。"""
    p = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids]
    start = p.reshape(-1, 3).clone()
    start[:, 2] += 20.0
    down = torch.zeros_like(start)
    down[:, 2] = -1.0
    mesh = RayCaster.meshes[env.scene.sensors[sensor_name].cfg.mesh_prim_paths[0]]
    ground = raycast_mesh(start, down, mesh)[0][:, 2].view(p.shape[:2])
    h = p[..., 2] - FOOT_RADIUS - ground
    return torch.where(h.isfinite(), h, torch.zeros_like(h))


def forward_ratio(env: ManagerBasedRLEnv, command_name: str = "base_velocity",
                  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """前進比例 = clip(v·命令 / |命令|², 0, 1)，機身座標的水平速度。站著 = 0、照命令速度走 = 1；只有轉向命令時 = 0。"""
    cmd = env.command_manager.get_command(command_name)[:, :2]
    v = env.scene[asset_cfg.name].data.root_lin_vel_b[:, :2]
    return ((v * cmd).sum(-1) / (cmd * cmd).sum(-1).clamp(min=1e-6)).clamp(0.0, 1.0)


def foot_clearance_exp(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, command_name: str = "base_velocity",
                       target: float = 0.08, scale: float = 0.05):
    """前進比例 × exp(−Σ_腳 (h − 0.08)²·tanh(2|v_xy|) / 0.05)，命令 ≠ 0 才算。
    沒乘前進比例時，腳不動 → 誤差 = 0 → 站著拿滿分（LOAD_TEST 第九批）。"""
    v = env.scene[asset_cfg.name].data.body_lin_vel_w[:, asset_cfg.body_ids, :2].norm(dim=-1)
    err = (feet_height(env, asset_cfg) - target) ** 2 * torch.tanh(2.0 * v)
    return (1.0 - _zero(env, command_name)) * forward_ratio(env, command_name) * torch.exp(-err.sum(-1) / scale)


# ============================================================================ 獎勵（7-2 零命令站好：只在命令 = 0 時啟動）
def _zero(env, command_name):
    return env.command_manager.get_term(command_name).is_zero.float()


def stand_still_vel_exp(env: ManagerBasedRLEnv, command_name: str = "base_velocity", sigma_v: float = 0.05,
                        sigma_w: float = 0.1, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """exp(−(‖v_xy‖²/σv² + ω_z²/σw²))，σv = 5 cm/s、σw = 0.1 rad/s。"""
    asset: Articulation = env.scene[asset_cfg.name]
    v = asset.data.root_lin_vel_b[:, :2]
    w = asset.data.root_ang_vel_b[:, 2]
    return _zero(env, command_name) * torch.exp(-((v * v).sum(-1) / sigma_v**2 + w * w / sigma_w**2))


def stand_still_anchor(env: ManagerBasedRLEnv, command_name: str = "base_velocity", max_dist: float = 0.5,
                       asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """min(‖p_xy − p_anchor,xy‖, 0.5)：線性、只算水平（權重給負的）。"""
    asset: Articulation = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    d = torch.norm(asset.data.root_pos_w[:, :2] - term.anchor_xy, dim=-1)
    return term.is_zero.float() * torch.clamp(d, max=max_dist)


def stand_still_feet_air(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, command_name: str = "base_velocity",
                         threshold: float = 1.0):
    """沒踩地的腳數（權重給負的）。"""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    f = torch.norm(sensor.data.net_forces_w[:, sensor_cfg.body_ids], dim=-1)
    return _zero(env, command_name) * (f < threshold).float().sum(-1)


def stand_posture_exp(env: ManagerBasedRLEnv, command_name: str = "base_velocity", sigma_deg: float = 3.0,
                      asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """exp(−‖g_xy‖² / sin²3°)。"""
    asset: Articulation = env.scene[asset_cfg.name]
    g = asset.data.projected_gravity_b[:, :2]
    s = math.sin(math.radians(sigma_deg))
    return _zero(env, command_name) * torch.exp(-(g * g).sum(-1) / (s * s))


# ============================================================================ 獎勵（7-3 背上負載：只在負載在籃子裡時啟動）
def load_rel_vel_l2(env: ManagerBasedRLEnv, command_name: str = "load"):
    """‖v_rel,xy‖²：負載相對機身（機身座標），權重給負的。"""
    t = _load_term(env, command_name)
    _, vrel_b, _, _ = t.load_state_b()
    return t.present.float() * (vrel_b[:, :2] ** 2).sum(-1)


def base_acc_xy_l2(env: ManagerBasedRLEnv, command_name: str = "load",
                   asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """‖a_xy‖²：機身水平加速度（機身座標），只在負載在籃子裡時，權重給負的。"""
    t = _load_term(env, command_name)
    asset: Articulation = env.scene[asset_cfg.name]
    a_b = math_utils.quat_apply_inverse(asset.data.root_quat_w, asset.data.body_lin_acc_w[:, 0])
    return t.present.float() * (a_b[:, :2] ** 2).sum(-1)


def _stairs_scale(env: ManagerBasedRLEnv, scale: float) -> torch.Tensor:
    """樓梯地形乘 scale，其他地形乘 1。"""
    return torch.where(on_stairs(env), scale, 1.0)


def load_rel_vel_terrain(env: ManagerBasedRLEnv, stairs_scale: float):
    """load_rel_vel_l2，樓梯上減輕。"""
    return load_rel_vel_l2(env) * _stairs_scale(env, stairs_scale)


def base_acc_xy_terrain(env: ManagerBasedRLEnv, stairs_scale: float):
    """base_acc_xy_l2，樓梯上減輕。"""
    return base_acc_xy_l2(env) * _stairs_scale(env, stairs_scale)


def forward_lean_l2(env: ManagerBasedRLEnv, max_deg: float = 25.0):
    """max(0, sin(前傾角) − sin(max_deg))²：只罰前傾太多，後仰（上樓）不罰。權重給負的。"""
    return (torch.sin(-base_pitch(env)) - math.sin(math.radians(max_deg))).clamp(min=0.0) ** 2


class steady_lean_l2(ManagerTermBase):
    """sin²(過去約 tau 秒平均的「機身 pitch − 地形坡度」)，樓梯不算。權重給負的。
    只罰一直歪著，走路時的正常晃動會被平均掉（LOAD_TEST 第十六批）。"""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.avg = torch.zeros(env.num_envs, device=env.device)
        self.fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)  # 剛 reset → 從當下的值開始平均

    def reset(self, env_ids: Sequence[int] | None = None):
        self.fresh[slice(None) if env_ids is None else env_ids] = True

    def __call__(self, env: ManagerBasedRLEnv, tau: float = 1.0) -> torch.Tensor:
        d = base_pitch(env) - terrain_pitch(env)
        self.avg = torch.where(self.fresh, d, self.avg + (d - self.avg) * env.step_dt / tau)
        self.fresh[:] = False
        return torch.sin(self.avg) ** 2 * (~on_stairs(env)).float()


def guardrail_hit(env: ManagerBasedRLEnv, command_name: str = "load", velocity_weighted: bool = True):
    """這一步新的撞護欄事件。velocity_weighted=True（規格 7-3）：每次記
    clip(v_n/0.3, 0, 1)、v_n < 0.05 不算；False：每次記 1。權重給負的。"""
    t = _load_term(env, command_name)
    return t.guard_weighted_step if velocity_weighted else t.guard_events_step


# ============================================================================ 終止
def load_out(env: ManagerBasedRLEnv, command_name: str = "load", margin_xy: float = 0.03, below: float = 0.05):
    """負載掉出籃子：籃子座標 |x|、|y| 超出內側 + margin，或低於籃底 below 以上。"""
    t = _load_term(env, command_name)
    _, _, _, pos_k = t.load_state_b()
    hx, hy = BASKET_INNER_HALF
    out = (pos_k[:, 0].abs() > hx + margin_xy) | (pos_k[:, 1].abs() > hy + margin_xy) | (pos_k[:, 2] < -below)
    return t.present & out


# ============================================================================ 課程（在 reset 事件之前呼叫）
MIN_CMD_DIST = 0.5  # 命令總距離不到這個值的 episode，不算「成功」（兩個課程共用）
UP_RATIO = 0.8  # 升級門檻（兩個課程共用）；規格 6：看 300–800 輪近平地的中位數再調，預計 0.7–0.8
DOWN_RATIO = 0.4


def _cmd_progress(env: ManagerBasedRLEnv, ids: torch.Tensor, command_name: str, min_cmd_dist: float):
    """(命令總距離夠長?, 沿命令方向的前進量 / 命令距離)，兩個課程共用同一個成功定義。"""
    term = env.command_manager.get_term(command_name)
    cmd_dist = term.cmd_dist[ids]
    return cmd_dist >= min_cmd_dist, term.progress[ids] / cmd_dist.clamp(min=1e-6)


def terrain_levels_cmd(env: ManagerBasedRLEnv, env_ids: Sequence[int], command_name: str = "base_velocity",
                       min_cmd_dist: float = MIN_CMD_DIST, up_ratio: float = UP_RATIO,
                       down_ratio: float = DOWN_RATIO):
    """前進量 / 命令距離：≥ 80% 升級；< 40% 或 terminated 降級；命令距離 < 0.5 m 不看比例。"""
    terrain = env.scene.terrain
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    valid, ratio = _cmd_progress(env, ids, command_name, min_cmd_dist)
    terminated = env.termination_manager.terminated[ids]
    _load_term(env).log_progress(ids[valid & ~terminated], ratio[valid & ~terminated])
    move_up = valid & (ratio >= up_ratio) & ~terminated
    move_down = terminated | (valid & (ratio < down_ratio))
    terrain.update_env_origins(ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


def load_mass_curriculum(env: ManagerBasedRLEnv, env_ids: Sequence[int], command_name: str = "load",
                         velocity_command_name: str = "base_velocity", min_cmd_dist: float = MIN_CMD_DIST,
                         up_ratio: float = UP_RATIO, min_mass_frac: float = 0.7, min_load_time: float = 5.0):
    """每環境一個等級（G1 不參與）。只看「測到上限」的 episode：
    抽到的質量 ≥ 目前上限的 70%，而且負載在籃子裡至少 5 秒；其他 episode 等級不動。
    - terminated（跌倒、負載掉出）→ −1
    - 撐到 time-out、命令總距離 ≥ 0.5 m、前進量達升級門檻 → +1（和地形課程同一個成功定義）
    """
    t = _load_term(env, command_name)
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    tm = env.termination_manager
    valid, ratio = _cmd_progress(env, ids, velocity_command_name, min_cmd_dist)
    in_load_group = t.group[ids] != G1
    eligible = (
        in_load_group
        & t.present[ids]
        & (t.load_mass[ids] >= min_mass_frac * t.mass_cap(ids))
        & (t.load_steps[ids] * env.step_dt >= min_load_time)
    )
    t.log_eligible(eligible[in_load_group & (env.episode_length_buf[ids] > 0)])
    down = eligible & tm.terminated[ids]
    up = eligible & tm.time_outs[ids] & ~tm.terminated[ids] & valid & (ratio >= up_ratio)
    num_levels = int(round((t.cfg.mass_max - t.cfg.mass_base) / t.cfg.mass_per_level))
    t.level[ids] = torch.clamp(t.level[ids] + up.long() - down.long(), 0, num_levels)
    sel = t.group != G1
    return torch.mean(t.mass_cap()[sel]) if sel.any() else torch.tensor(0.0)


def curriculum_state(env: ManagerBasedRLEnv) -> dict:
    """兩個課程的等級（跟著模型存檔一起存，續訓才能接上）。"""
    state = {"terrain_levels": env.scene.terrain.terrain_levels.cpu(), "load_level": _load_term(env).level.cpu()}
    if hasattr(env, "_ever_max_level"):
        state["ever_max_level"] = env._ever_max_level.cpu()
    return state


def restore_curriculum(env: ManagerBasedRLEnv, state: dict | None) -> bool:
    """把等級寫回環境；呼叫完要再 env.reset()，機器人才會移到對應的地形。"""
    if not state or "terrain_levels" not in state:
        print("[課程] 存檔裡沒有課程等級（舊存檔），從頭爬", flush=True)
        return False
    if len(state["terrain_levels"]) != env.num_envs:
        print(f"[課程] 環境數不同（存檔 {len(state['terrain_levels'])}、現在 {env.num_envs}），無法接上，從頭爬", flush=True)
        return False
    terrain, load = env.scene.terrain, _load_term(env)
    terrain.terrain_levels[:] = state["terrain_levels"].to(env.device)
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    load.level[:] = state["load_level"].to(env.device)
    if "ever_max_level" in state:
        env._ever_max_level = state["ever_max_level"].to(env.device)
    print(f"[課程] 已接上：地形等級平均 {terrain.terrain_levels.float().mean():.3f}、"
          f"負載等級平均 {load.level.float().mean():.3f}", flush=True)
    return True

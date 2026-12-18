"""
play_alarm.py — 載入 ALARM / NP3O 訓練好的模型，在模擬裡跑給你看

為什麼不能直接用官方 play.py：
    你的 actor 輸入是 81 維 = policy obs(45) + explicit(4) + implicit(32)，
    後面 36 維要先經過 encoder 算出來。官方 play.py 只會餵 45 維，會對不上。

放置位置：
    IsaacLab/scripts/reinforcement_learning/rsl_rl/play_alarm.py

用法：
    # 預設：自動找 logs/rsl_rl/sagittarius_np3o 裡最新一次訓練的最後一個模型，學生模式
    ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play_alarm.py

    # 指定模型、老師模式、固定往前走 0.8 m/s
    ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play_alarm.py \
        --checkpoint logs/rsl_rl/sagittarius_np3o/2026-11-19_04-19-58/model_9999.pt \
        --mode teacher --cmd 0.8 0 0

    # 推推看：每隻機器人每 3~6 秒被推一次（人馬版可以加推上半身）
    ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play_alarm.py --push --cmd 0.5 0 0
    ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play_alarm.py --push --push_body base_link Torso_Link \
        --push_force 150 300

    # 錄影（存在模型同一個資料夾的 videos/ 裡）
    ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play_alarm.py --video --headless
"""
import argparse
import glob
import math
import time
import os
import re

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Play an ALARM/NP3O policy.")
parser.add_argument("--task", type=str, default="Isaac-Velocity-Rough-Sagittarius-NP3O-Play-v0")
parser.add_argument("--agent", type=str, default="rsl_rl_np3o_cfg_entry_point")
parser.add_argument("--experiment", type=str, default="sagittarius_np3o", help="logs/rsl_rl/ 底下的資料夾名")
parser.add_argument("--checkpoint", type=str, default=None, help="模型 .pt 路徑；不給就用最新的")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--mode", choices=["student", "teacher"], default="student",
                    help="student = 部署時的真實情況（只用本體感知）；teacher = 用特權資訊（上限參考）")
parser.add_argument("--cmd", type=float, nargs=3, default=None, metavar=("VX", "VY", "WZ"),
                    help="固定速度指令 (m/s, m/s, rad/s)；不給就用環境的隨機指令")
parser.add_argument("--no_follow", action="store_true", help="相機不要跟著第 0 隻機器人")
parser.add_argument("--side", action="store_true", help="相機從側面低角度看（看步態用）")
parser.add_argument("--arrow_scale", type=float, default=0.2)
parser.add_argument("--no_arrow", action="store_true")
parser.add_argument("--real_time", action="store_true", help="照真實時間速度播放（不然會跑得比真實快）")
parser.add_argument("--push", action="store_true", help="開隨機推力，看被推的時候走得怎樣")
parser.add_argument("--push_body", type=str, nargs="+", default=["base_link"],
                    help="推哪些 body（人馬版可以給 base_link Torso_Link；下半身版沒有 Torso_Link）")
parser.add_argument("--push_force", type=float, nargs=2, default=[80.0, 250.0], metavar=("MIN", "MAX"),
                    help="推力大小 (N)，和訓練一樣是 80~250")
parser.add_argument("--push_interval", type=float, nargs=2, default=[3.0, 6.0], metavar=("MIN", "MAX"),
                    help="每隔幾秒推一次")
parser.add_argument("--push_duration", type=float, nargs=2, default=[0.1, 0.3], metavar=("MIN", "MAX"),
                    help="每次推多久 (秒)")
parser.add_argument("--video", action="store_true")
parser.add_argument("--video_length", type=int, default=500, help="錄幾個 step（50 Hz → 500 = 10 秒）")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.video:
    args.enable_cameras = True

app = AppLauncher(args).app

# ---------- 以下要在 app 啟動後才能 import ----------
import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401  (註冊所有任務)
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner


def find_latest_checkpoint(experiment: str) -> str:
    """找 logs/rsl_rl/<experiment>/ 裡最新的一次訓練、編號最大的 model_*.pt"""
    root = os.path.join("logs", "rsl_rl", experiment)
    runs = sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d))
    if not runs:
        raise FileNotFoundError(f"在 {root} 找不到任何訓練紀錄")
    models = glob.glob(os.path.join(runs[-1], "model_*.pt"))
    if not models:
        raise FileNotFoundError(f"在 {runs[-1]} 找不到 model_*.pt")
    return max(models, key=lambda p: int(re.findall(r"model_(\d+)\.pt", p)[0]))


def find_push_class(env_cfg):
    """找訓練時用的 RandomBodyPush（每個人放的位置可能不一樣，所以用找的，不寫死 import 路徑）"""
    import importlib
    import sys
    # 1) 訓練用的設定（task 名稱拿掉 -Play）裡有 random_push → 直接拿它的 func
    train_task = args.task.replace("-Play", "")
    try:
        tcfg = load_cfg_from_registry(train_task, "env_cfg_entry_point")
        term = getattr(tcfg.events, "random_push", None)
        if term is not None:
            return term.func
    except Exception as e:
        print(f"[play] 讀訓練設定 {train_task} 失敗（{e}），改用別的方法找 RandomBodyPush")
    # 2) env 設定檔的模組裡有 RandomBodyPush（定義在裡面，或從別的檔案 import 進來）
    mod_name = type(env_cfg).__module__
    mod = sys.modules.get(mod_name) or importlib.import_module(mod_name)
    if hasattr(mod, "RandomBodyPush"):
        return mod.RandomBodyPush
    # 3) 和 env 設定檔同一個資料夾的 disturbance.py
    try:
        pkg = mod_name.rsplit(".", 1)[0]
        return importlib.import_module(pkg + ".disturbance").RandomBodyPush
    except (ImportError, AttributeError):
        pass
    raise RuntimeError(
        f"找不到 RandomBodyPush：{train_task} 的設定裡沒有 random_push，{mod_name} 裡也沒有這個類別。\n"
        f"請把 disturbance.py 放到和 sagittarius_env_cfg.py 同一個資料夾。")


def main():
    # 1. 讀設定
    env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    agent_cfg = load_cfg_from_registry(args.task, args.agent)
    try:  # 跟 train.py 一樣處理新舊版 rsl_rl 的設定差異（沒有這個函式就略過）
        import importlib.metadata as md
        from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, md.version("rsl-rl-lib"))
    except ImportError:
        pass

    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device
    agent_cfg.device = args.device

    # 固定速度指令
    if args.cmd is not None:
        vx, vy, wz = args.cmd
        c = env_cfg.commands.base_velocity
        c.heading_command = False
        c.rel_standing_envs = 0.0
        c.resampling_time_range = (1.0e6, 1.0e6)
        c.ranges.lin_vel_x = (vx, vx)
        c.ranges.lin_vel_y = (vy, vy)
        c.ranges.ang_vel_z = (wz, wz)

    # 相機跟著第 0 隻
    # 速度箭頭（綠=指令、藍=實際）
    vc = env_cfg.commands.base_velocity
    if args.no_arrow:
        vc.debug_vis = False
    else:
        k = args.arrow_scale
        vc.goal_vel_visualizer_cfg.markers["arrow"].scale = (k, k, k)
        vc.current_vel_visualizer_cfg.markers["arrow"].scale = (k, k, k)

    if not args.no_follow:
        env_cfg.viewer.origin_type = "asset_root"
        env_cfg.viewer.asset_name = "robot"
        env_cfg.viewer.env_index = 0
        if args.side:
            env_cfg.viewer.eye = (0.3, 2.2, 0.35)     # 機器人左側、膝蓋高度
            env_cfg.viewer.lookat = (0.3, 0.0, 0.25)
        else:
            env_cfg.viewer.eye = (2.5, 2.5, 1.5)
            env_cfg.viewer.lookat = (0.0, 0.0, 0.3)

    # 隨機推力（PLAY 設定裡是關的，這裡重新打開；每一隻都會被推、從第 0 步就開始）
    if args.push:
        from isaaclab.managers import EventTermCfg, SceneEntityCfg
        env_cfg.events.random_push = EventTermCfg(
            func=find_push_class(env_cfg),
            mode="interval",
            interval_range_s=(0.0, 0.0),
            is_global_time=True,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "body_names": args.push_body,
                "env_fraction": 1.0,
                "interval_s": tuple(args.push_interval),
                "duration_s": tuple(args.push_duration),
                "force_range": tuple(args.push_force),
                "body_scale": [1.0 if b == "base_link" else 0.6 for b in args.push_body],  # 推上半身打 6 折（和訓練一樣）
                "start_step": 0,
            },
        )
        print(f"[play] 推力開啟：推 {args.push_body}，{args.push_force[0]:.0f}~{args.push_force[1]:.0f} N，"
              f"每 {args.push_interval[0]:.0f}~{args.push_interval[1]:.0f} 秒一次")

    ckpt = os.path.abspath(args.checkpoint) if args.checkpoint else os.path.abspath(
        find_latest_checkpoint(args.experiment))
    print(f"[play] checkpoint: {ckpt}")

    # 2. 建環境
    env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array" if args.video else None)
    if args.video:
        video_dir = os.path.join(os.path.dirname(ckpt), "videos", "play")
        env = gym.wrappers.RecordVideo(env, video_folder=video_dir, step_trigger=lambda s: s == 0,
                                       video_length=args.video_length, disable_logger=True)
        print(f"[play] 影片會存在: {video_dir}")
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # 3. 建 runner 並載入模型
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(ckpt)
    alg = runner.alg
    alg.eval_mode()
    actor = alg.get_policy()
    bundle = alg.encoder_bundle
    bundle.eval()
    print(f"[play] 訓練結束時 beta = {alg.beta:.3f}（1.0 = 完全交給學生）  mode = {args.mode}")

    # 4. 跑
    device = agent_cfg.device
    obs = env.get_observations().to(device)
    dones = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
    step = 0
    falls = 0
    dt = env.unwrapped.step_dt

    # ---- 步態統計用 ----
    scene = env.unwrapped.scene
    robot = scene["robot"]
    sensor = scene["contact_forces"]
    haa_ids, haa_names = robot.find_joints(".*_HAA_joint")
    out_sign = torch.tensor([1.0 if n.startswith(("FL", "RL")) else -1.0 for n in haa_names], device=device)
    foot_ids, foot_names = robot.find_bodies(".*_foot_Link")
    foot_sids, _ = sensor.find_bodies(".*_foot_Link")
    is_front = torch.tensor([n.startswith("F") for n in foot_names], device=device)

    def reset_stats():
        return {"n": 0, "haa": torch.zeros(len(haa_ids), device=device), "h": 0.0,
                "clear": torch.zeros(len(foot_ids), device=device),
                "slip": torch.zeros(len(foot_ids), device=device), "slip_n": torch.zeros(len(foot_ids), device=device),
                "stance": torch.zeros(len(foot_ids), device=device)}
    st = reset_stats()

    # ---- 推力統計 ----
    push_term = env.unwrapped.event_manager.get_term_cfg("random_push").func if args.push else None
    push_age = torch.full((env.num_envs,), 1e6, device=device)   # 距離上次被推幾秒
    was_pushed = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
    n_push, n_fall_after_push = 0, 0
    while app.is_running():
        t0 = time.time()
        with torch.inference_mode():
            policy_obs = obs["policy"]
            if args.mode == "student":
                bundle.student.reset(dones)                      # 回合結束的那隻清掉 LSTM 記憶
                e, i = bundle.student(obs["history"])            # 只靠過去 20 幀本體感知去猜
            else:
                priv = obs["privileged"]
                i = bundle.teacher(priv)
                e = torch.cat([priv[:, 0:3], priv[:, -1:]], dim=-1)  # base_lin_vel + base_pos_z
            actor_obs = obs.clone()
            actor_obs["policy"] = torch.cat([policy_obs, e, i], dim=-1)
            actions = actor(actor_obs)                           # 預設就是確定性輸出（不加探索雜訊）

            obs, _, dones, extras = env.step(actions)
            obs = obs.to(device)
            dones = dones.to(device).bool()

        # ---- 累積步態統計（全部環境平均）----
        q = robot.data.joint_pos[:, haa_ids] * out_sign                    # 往外為正
        foot_p = robot.data.body_pos_w[:, foot_ids]                        # [N, 4, 3]
        foot_v = robot.data.body_lin_vel_w[:, foot_ids, :2].norm(dim=-1)   # [N, 4]
        ground = foot_p[..., 2].min(dim=1, keepdim=True).values            # 最低的腳 ≈ 地面
        contact = sensor.data.net_forces_w[:, foot_sids].norm(dim=-1) > 5.0
        st["n"] += 1
        st["haa"] += torch.rad2deg(q).mean(0)
        st["h"] += float((robot.data.root_pos_w[:, 2:3] - ground).mean())
        st["clear"] = torch.maximum(st["clear"], (foot_p[..., 2] - ground).mean(0))
        st["slip"] += (foot_v * contact).sum(0)
        st["slip_n"] += contact.float().sum(0)
        st["stance"] += contact.float().mean(0)

        # 每 2 秒印一次狀態
        step += 1
        timeouts = extras.get("time_outs", torch.zeros_like(dones)).to(device).bool()
        falls += int((dones & ~timeouts).sum())
        if push_term is not None:
            f = push_term.forces                                    # [N, 被推的 body 數, 3]
            pushed_now = f.norm(dim=-1).amax(dim=-1) > 0
            new_push = pushed_now & ~was_pushed
            push_age += dt
            push_age[new_push] = 0.0
            n_push += int(new_push.sum())
            n_fall_after_push += int((dones & ~timeouts & (push_age < 2.0)).sum())
            push_age[dones] = 1e6
            was_pushed = pushed_now & ~dones
            if bool(new_push[0]):                                   # 相機跟的第 0 隻被推 → 印出來
                b = int(f[0].norm(dim=-1).argmax())
                fx, fy, fz = f[0, b].tolist()
                ang = math.degrees(math.atan2(fy, fx))
                print(f"[push] t={step * dt:6.1f}s  第 0 隻被推：{push_term.body_names[b]}  "
                      f"{math.sqrt(fx * fx + fy * fy + fz * fz):5.0f} N  水平方向 {ang:+5.0f}°（世界座標，0° = +x）")
        if step % 100 == 0:
            robot = env.unwrapped.scene["robot"]
            v = robot.data.root_lin_vel_b[:, :2].mean(0).tolist()
            cmd = env.unwrapped.command_manager.get_command("base_velocity")[:, :2].mean(0).tolist()
            print(f"[play] t={step * env.unwrapped.step_dt:6.1f}s  "
                  f"平均速度 vx={v[0]:+.2f} vy={v[1]:+.2f}  (指令 {cmd[0]:+.2f}, {cmd[1]:+.2f})  "
                  f"累計摔倒 {falls} 次")
            if push_term is not None:
                rate = n_fall_after_push / max(n_push, 1) * 100
                print(f"        推力：累計推了 {n_push} 次，被推後 2 秒內摔倒 {n_fall_after_push} 次（{rate:.1f}%）")
            n = st["n"]
            haa = (st["haa"] / n).tolist()
            slip = (st["slip"] / st["slip_n"].clamp(min=1)).tolist()
            stance = (st["stance"] / n * 100).tolist()
            clear = (st["clear"] * 100).tolist()
            print(f"        HAA 往外角度(deg) " + "  ".join(f"{a[:2]} {b:+5.1f}" for a, b in zip(haa_names, haa))
                  + f"   |  base 離地 {st['h'] / n:.3f} m")
            print(f"        腳最高抬(cm)      " + "  ".join(f"{a[:2]} {b:5.1f}" for a, b in zip(foot_names, clear)))
            print(f"        著地滑動(m/s)     " + "  ".join(f"{a[:2]} {b:5.2f}" for a, b in zip(foot_names, slip)))
            print(f"        著地比例(%)       " + "  ".join(f"{a[:2]} {b:5.0f}" for a, b in zip(foot_names, stance)))
            st = reset_stats()

        if args.video and step >= args.video_length:
            break
        if args.real_time:
            sleep = dt - (time.time() - t0)
            if sleep > 0:
                time.sleep(sleep)

    env.close()


if __name__ == "__main__":
    main()
    app.close()
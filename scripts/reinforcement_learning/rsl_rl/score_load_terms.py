"""開訓前的離線算分（2/2）：讀 eval_load_terms.py 存的 terms_{flat,up,down}.npz，試不同權重，不需要 Isaac Sim。

用法：python scripts/reinforcement_learning/rsl_rl/score_load_terms.py <資料夾> [--lean 0 -1 -3 -5 -10] [--rel -1 -3 -5]

走：平地 = 第 3 秒以後；樓梯 = 走完全程的環境、地形坡度 > 10° 的那幾步。站 = 同一個命令但站著不動，第 3 秒以後。
候選懲罰（權重都是負的，單位：每秒幾分；速度追蹤滿分 = 1.0 / 秒）
  前傾 lean：max(0, sin(前傾角) − sin 25°)²；負載滑動 rel：‖v_rel,xy‖²；機身加速度 acc：‖a_xy‖²（後兩項樓梯減半）
"""
import argparse
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--lean", type=float, nargs="+", default=[0, -1, -3, -5, -10])
ap.add_argument("--rel", type=float, nargs="+", default=[-1, -3, -5])
ap.add_argument("--acc", type=float, default=-0.01)
ap.add_argument("--b2_lean", type=float, help="算 B2 時用的前傾權重（預設 = --lean 的最後一個）")
a = ap.parse_args()
b2_lean = a.lean[-1] if a.b2_lean is None else a.b2_lean
KIND = {0: "固定", 1: "滑箱", 2: "圓筒"}
rng = np.random.default_rng(0)


def boot(val, mask):
    """每個環境先加總再合併平均；誤差 = 對環境重抽樣的標準差"""
    s, c = (val * mask).sum(0), mask.sum(0)
    s, c = s[c > 0], c[c > 0]
    if len(c) == 0:
        return np.nan, np.nan
    p = rng.integers(0, len(c), (500, len(c)))
    return s.sum() / c.sum(), (s[p].sum(1) / c[p].sum(1)).std()


for terrain in ("flat", "up", "down"):
    f = os.path.join(a.folder, f"terms_{terrain}.npz")
    if not os.path.exists(f):
        continue
    d = dict(np.load(f))
    n, names, half = int(d["n"]), list(d["terms"]), 1.0 if terrain == "flat" else 0.5
    t = np.arange(len(d["pos"]))[:, None] * float(d["dt"])
    lean = np.maximum(0, np.sin(-d["pitch"]) - np.sin(np.radians(25))) ** 2
    total, track = d["rew"].sum(-1), d["rew"][..., names.index("track_lin_vel_xy_exp")]
    print(f"\n===== {terrain}（lean 權重 {a.lean}；rel 權重 {a.rel}{'，樓梯已減半' if half < 1 else ''}）")
    conds = d["conds"]
    for c in range(0, len(conds), 2):
        v, k, kg, mu, _ = conds[c]
        w, s = slice(c * n, (c + 1) * n), slice((c + 1) * n, (c + 2) * n)
        live = d["live"][:, w]
        m = live & (t >= 3.0) if terrain == "flat" else live & d["done"][w] & (np.abs(d["slope"][:, w]) > np.radians(10))
        ms = d["live"][:, s] & (t >= 3.0)
        head = f"{v:.1f} m/s {KIND[int(k)]} {kg:.0f} kg μ{mu:.2f}" if kg else f"{v:.1f} m/s 空籃子"
        if m.sum() < 25:
            print(f"{head}：走完 {int(d['done'][w].sum())}/{n}，資料不夠")
            continue
        (W, eW), (S, eS), (T, _) = boot(total[:, w], m), boot(total[:, s], ms), boot(track[:, w], m)
        L, R, A = (boot(x[:, w], m)[0] for x in (lean, d["rel_v2"], d["acc2"]))
        LS, RS, AS = (boot(x[:, s], ms)[0] for x in (lean, d["rel_v2"], d["acc2"]))
        ok = f"走完 {int(d['done'][w].sum())}/{n} 跌 {int(d['fell'][w].sum())}" if terrain != "flat" else f"跌 {int(d['fell'][w].sum())}/{n}"
        print(f"{head}（{ok}；速度 {boot(d['vx'][:, w], m)[0]:.2f}；站跌 {int(d['fell'][s].sum())}）："
              f"走 {W:+.2f} 站 {S:+.2f} 差 {W - S:+.2f}±{np.hypot(eW, eS):.2f}｜追蹤 {T:.2f}")
        print("     前傾扣分 " + " ".join(f"[{x:g}] {x * L:+.3f}" for x in a.lean if x)
              + "｜滑動扣分 " + " ".join(f"[{x:g}] {half * x * R:+.4f}={-100 * half * x * R / T:.1f}%" for x in a.rel)
              + f"｜加速度 {half * a.acc * A:+.3f}={-100 * half * a.acc * A / T:.1f}%"
              + f"｜v_rel RMS {100 * np.sqrt(R):.1f} cm/s｜撞/s {boot(d['hit'][:, w], m)[0] / float(d['dt']):.2f}")
        B1 = [W + x * L - S - x * LS for x in a.lean]
        print("     走−站 B1 " + " ".join(f"[{x:g}] {b:+.2f}" for x, b in zip(a.lean, B1))
              + f"｜B2 再加 rel、acc（lean 用 {b2_lean:g}）" + " ".join(
                  f"[{x:g}] {W + b2_lean * L - S - b2_lean * LS + half * (x * (R - RS) + a.acc * (A - AS)):+.2f}" for x in a.rel))
        if terrain == "down":
            p = np.degrees(-d["pitch"][:, w][m])
            print(f"     前傾角 中位數 {np.median(p):.1f}° 95% {np.percentile(p, 95):.1f}° 最大 {p.max():.1f}°；"
                  f"坡度 {np.degrees(-d['slope'][:, w][m]).mean():.1f}°")

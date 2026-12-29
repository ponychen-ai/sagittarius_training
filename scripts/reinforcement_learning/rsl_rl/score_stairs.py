"""用 eval_stairs.py --trace 存的軌跡離線算「爬樓梯 vs 站著不動」每秒幾分，並畫地形坡度和機身 pitch。

用法（repo 根目錄，不需要 Isaac Sim）：
  python scripts/reinforcement_learning/rsl_rl/score_stairs.py <stairs_trace.npz> [更多 npz] [--plot out.png]

爬 = 最後有上到 6 階的環境，從上第一階到成功為止；站 = 第 10 秒以後還在第一階前、而且速度 < 0.05 m/s。
同方向沒有「站」的資料時，用同速度正面的「站」來比。誤差 = 對環境重抽樣（bootstrap）的標準差。
"""
import argparse

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("traces", nargs="+")
parser.add_argument("--plot")
args = parser.parse_args()
FIRST_STEP_X = 1.2
rng = np.random.default_rng(0)


def load(path):
    d = dict(np.load(path))
    n = d["pos"].shape[1] // len(d["conds"])
    t = np.arange(len(d["pos"]))[:, None] * float(d["dt"])
    x, z = d["pos"][..., 0], d["pos"][..., 2]
    live, h = d["live"], float(d["step_height"])
    top = ((z - 0.5 >= 6 * h)).any(0)
    still = np.linalg.norm(d["vel"][..., :2], axis=-1) < 0.05
    d["climb"] = live & top & (z > 0.8)
    d["stuck"] = live & (t >= 10.0) & (x < FIRST_STEP_X) & still
    d["cond_id"] = np.repeat(np.arange(len(d["conds"])), n)
    return d


def variants(d):
    """不同計分的每步得分。現在的計分 = 環境實際給的分；另外兩種只改 foot_clearance。"""
    rew, name = d["rew"], list(d["terms"])
    fc = rew[..., name.index("foot_clearance")]
    base = rew.sum(-1) - fc
    err = ((d["foot_h"] - 0.08) ** 2 * np.tanh(2 * d["foot_v"])).sum(-1)
    plain = 0.5 * np.exp(-err / 0.05)  # 8-3 原文，由記下來的腳高和腳速重算
    cmd = d["cmd"][..., :2]
    ratio = np.clip((d["vel"][..., :2] * cmd).sum(-1) / np.maximum((cmd**2).sum(-1), 1e-6), 0, 1)
    gap = np.abs(fc - plain * ratio)[d["climb"] | d["stuck"]]
    print(f"      抬腳項：環境給的分 vs 離線重算，最大差 {gap.max():.4f}（應接近 0）")
    return {"現在的計分": base + fc, "8-3 原文": base + plain, "不加抬腳": base}


def stat(val, mask, envs):
    """每個環境先加總，再合起來平均；回傳 (平均, 標準差, 秒數, 環境數)。"""
    s, c = (val * mask)[:, envs].sum(0), mask[:, envs].sum(0)
    ok = c > 0
    s, c = s[ok], c[ok]
    if c.sum() < 25:
        return None
    pick = rng.integers(0, len(c), (500, len(c)))
    return s.sum() / c.sum(), (s[pick].sum(1) / c[pick].sum(1)).std(), c.sum() * 0.02, len(c)


for path in args.traces:
    d = load(path)
    conds, cid, names = d["conds"], d["cond_id"], list(d["terms"])
    print(f"\n===== {path}")
    for v, a in conds:
        e = np.flatnonzero((conds[cid] == (v, a)).all(1))
        e0 = np.flatnonzero((conds[cid] == (v, 0)).all(1))
        out = []
        for label, val in variants(d).items():
            c = stat(val, d["climb"], e)
            s = stat(val, d["stuck"], e)
            src = "" if s else "（用正面的站）"
            s = s or stat(val, d["stuck"], e0)
            if c is None or s is None:
                break
            out.append(f"{label} 爬 {c[0]:+.2f} 站 {s[0]:+.2f} 差 {c[0] - s[0]:+.2f}±{np.hypot(c[1], s[1]):.2f}")
        if not out:
            print(f"{v:.1f} m/s {a:+4.0f}°：沒有爬上去的資料")
            continue
        prog = (d["vel"][..., :2] * d["cmd"][..., :2]).sum(-1) / np.linalg.norm(d["cmd"][..., :2], axis=-1)
        w = stat(prog, d["climb"], e)
        print(f"{v:.1f} m/s {a:+4.0f}°（爬 {c[2]:.0f} 秒/{c[3]} 台，實際速度 {w[0]:.2f}{src}）：" + " | ".join(out))
        for tag, m, env in (("爬", d["climb"], e), ("站", d["stuck"], e if not src else e0)):
            r = (d["rew"] * m[..., None])[:, env].sum((0, 1)) / m[:, env].sum()
            print(f"      {tag} " + " ".join(f"{k}={x:+.3f}" for k, x in zip(names, r) if abs(x) > 0.004))
        m = d["climb"][:, e]
        p, s = np.rad2deg(d["pitch"][:, e][m]), np.rad2deg(d["slope"][:, e][m])
        print(f"      爬時 地形坡度 {s.mean():+.1f}°（5–95%：{np.percentile(s, 5):+.0f}～{np.percentile(s, 95):+.0f}）"
              f" 機身 pitch {p.mean():+.1f}° 差的絕對值 {np.abs(p - s).mean():.1f}°")

if args.plot:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = load(args.traces[0])
    pick = [(1.0, 0), (1.0, 30), (0.5, 30), (0.5, 90)]
    fig, axs = plt.subplots(len(pick), 1, figsize=(9, 11), constrained_layout=True)
    for ax, (v, a) in zip(axs, pick):
        e = [i for i in np.flatnonzero((d["conds"][d["cond_id"]] == (v, a)).all(1)) if d["climb"][:, i].any()]
        if not e:
            continue
        i = e[0]
        m = d["live"][:, i]
        t = np.flatnonzero(m) * float(d["dt"])
        ax.plot(t, np.rad2deg(d["slope"][m, i]), label="terrain pitch (plane fit)")
        ax.plot(t, np.rad2deg(d["pitch"][m, i]), label="base pitch")
        ax.plot(t, 20 * (d["pos"][m, i, 2] - 0.6), "k:", lw=1, label="base height gain x20 (m)")
        ax.set(title=f"S1 climbing 20 cm stairs, {v} m/s, command direction {a:+d} deg", ylabel="deg (nose up +)")
        ax.grid(alpha=0.3)
    axs[0].legend()
    axs[-1].set_xlabel("time (s)")
    fig.savefig(args.plot, dpi=110)

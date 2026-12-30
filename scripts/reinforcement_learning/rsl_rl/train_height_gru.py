"""離線訓練 CNN + GRU：深度圖 + 本體感測 → 187 個高度點，比較不同的訓練序列長度。

用法：python train_height_gru.py --train a.npz b.npz --val c.npz --out <資料夾> --lens 24 50 100 150
每種長度看到的總步數相同（batch × 長度固定）；每段序列從零記憶開始。
--target zter：改成直接輸出 teacher 的地形隱向量 z_Ter（32 維），標準答案 = 正確高度通過 teacher 凍結的地形 MLP（--teacher <model.pt>）；其他設定不變。
--target action：連 actor 一起訓練。loss 只有「學生動作 vs teacher（正確高度）動作」；兩個動力學分支凍結。
  --actor copy = 複製 teacher 的 actor 再微調；new = 全新 actor（隨機初始化）；fix = teacher 的 actor 不動，只訓練 CNN + GRU（對照）。
  --actor_init <actor.pt>：接著上一輪的 actor 訓練。actor 另存成 actor_*.pt（鍵值和 teacher 的 mlp.* 相同）。
--init <net.pt>：從現有權重接著訓練（邊走邊學的每一輪），正規化統計量不變；--name 指定存檔名。
驗證：記憶從 episode 開頭一路帶下去（和實機一樣連續跑），只算每個 episode 第 1 秒之後。深度加雜訊（1% 高斯 + 2% 掉點）。
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
from torch import nn

DEV = "cuda:0"
KIND = ["混合", "混合", "前進", "後退", "側移", "原地轉"]


class Net(nn.Module):
    def __init__(self, hid=256, out=187):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv2d(2, 16, 5, 2, 2), nn.ELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ELU(), nn.Conv2d(32, 32, 3, 2, 1),
                                 nn.ELU(), nn.Flatten(), nn.Linear(32 * 5 * 8, 128), nn.LayerNorm(128), nn.ELU())  # LayerNorm：沒有它深度特徵會暴增、塞爆 GRU，訓練中途崩掉
        self.gru = nn.GRU(128 + 45, hid)
        self.head = nn.Sequential(nn.Linear(hid + 45, 256), nn.ELU(), nn.Linear(256, out))
        self.register_buffer("mu", torch.zeros(45)), self.register_buffer("sd", torch.ones(45))

    def feat(self, d):                                          # d：uint8 (…,36,64)；加雜訊；第 2 個通道 = 這一格有沒有值
        s = d.shape[:-2]
        x = d.reshape(-1, 1, 36, 64).float() / 255
        ok = (x > 0) & (torch.rand_like(x) > 0.02)
        x = (x * (1 + 0.01 * torch.randn_like(x))) * ok
        return self.cnn(torch.cat([x, ok.float()], 1)).view(*s, -1)

    def forward(self, f, o, h=None):
        o = (o - self.mu) / self.sd
        y, h = self.gru(torch.cat([f, o], -1), h)
        return self.head(torch.cat([y, o], -1)), h


class Terrain(nn.Module):
    """teacher 凍結的地形 MLP：187 個高度 → z_Ter（和 LoadActorModel 相同：正規化 → MLP + ELU）"""
    def __init__(self, ckpt):
        super().__init__()
        p = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
        ids = sorted(int(k.split(".")[1]) for k in p if k.startswith("terrain_encoder.") and k.endswith(".weight"))
        self.mu, self.sd = p["terrain_normalizer._mean"].to(DEV), p["terrain_normalizer._std"].to(DEV) + 1e-2
        self.w = [(p[f"terrain_encoder.{i}.weight"].to(DEV), p[f"terrain_encoder.{i}.bias"].to(DEV)) for i in ids]
        self.dim = len(self.w[-1][1])

    def forward(self, h):
        x = (h - self.mu) / self.sd
        for i, (w, b) in enumerate(self.w):
            x = nn.functional.linear(x, w, b)
            x = nn.functional.elu(x) if i < len(self.w) - 1 else x
        return x


class Teach(Terrain):
    """teacher 的其他部分：dyn = 兩個凍結的動力學分支（本體感測 → z_Dyn 6 + θ̂ 10）；act = 正確高度 → teacher 的動作"""
    def __init__(self, ckpt):
        super().__init__(ckpt)
        p = torch.load(ckpt, map_location=DEV, weights_only=False)["actor_state_dict"]
        self.on, self.rn = [(p[f"{k}_normalizer._mean"], p[f"{k}_normalizer._std"] + 1e-2) for k in ("obs", "rnn")]
        self.g, self.hd = [], []
        for k, o in (("rnn_dyn", "dyn_head"), ("rnn_exp", "exp_head")):
            g = nn.GRU(45, 64).to(DEV)
            g.load_state_dict({n: p[f"{k}.rnn.{n}"] for n in g.state_dict()})
            self.g.append(g), self.hd.append(mlp(p, o))
        self.actor = mlp(p, "mlp")
        self.requires_grad_(False)

    @torch.no_grad()
    def dyn(self, o, done):                                     # o (T,N,45)；記憶在 done 之後歸零，和收資料時相同
        h, out = [torch.zeros(1, o.shape[1], 64, device=DEV) for _ in self.g], []
        for t in range(len(o)):
            x, y = (torch.from_numpy(o[t].astype(np.float32)).to(DEV) - self.rn[0]) / self.rn[1], []
            for i, g in enumerate(self.g):
                a, h[i] = g(x[None], h[i])
                y.append(self.hd[i](a[0]))
                h[i] = h[i] * torch.from_numpy(~done[t]).to(DEV)[None, :, None]
            out.append(torch.cat(y, -1).cpu())
        return torch.stack(out).numpy()

    def act(self, o, dyn, z, actor=None):
        return (actor or self.actor)(torch.cat([(o - self.on[0]) / self.on[1], dyn, z], -1))


def mlp(p, name):
    """把 teacher 權重裡的一個 MLP（Linear + ELU）做成 nn.Sequential，鍵值相同"""
    q = {k[len(name) + 1:]: v for k, v in p.items() if k.startswith(name + ".")}
    ids, m = sorted({int(k.split(".")[0]) for k in q}), []
    for i in ids:
        m += [nn.Linear(q[f"{i}.weight"].shape[1], q[f"{i}.weight"].shape[0]), nn.ELU()]
    m = nn.Sequential(*m[:-1]).to(DEV)
    m.load_state_dict(q)
    return m


def make_actor(tea, how, init, seed):
    torch.manual_seed(seed + 500)
    m = copy.deepcopy(tea.actor).requires_grad_(how != "fix")
    if init:
        m.load_state_dict(torch.load(init, map_location=DEV))
    elif how == "new":
        [x.reset_parameters() for x in m if isinstance(x, nn.Linear)]
    return m


class Data:
    """全部留在主記憶體；一段序列不跨 episode（done 之後換新的一段）"""
    def __init__(self, files, tea=None):
        self.f = [dict(np.load(f)) for f in files]
        for d in self.f if tea else []:
            d["dyn"] = tea.dyn(d["obs"], d["done"])

    def starts(self, L):                                        # 所有「長度 L 內沒有重置」的（檔案, 偶數起點, 環境）
        out = []
        for i, d in enumerate(self.f):
            c = np.r_[np.zeros((1, d["done"].shape[1]), int), np.cumsum(d["done"], 0)]
            t = np.arange(0, len(d["done"]) - L + 1, 2)
            k, n = np.nonzero(c[t + L - 1] == c[t])
            out.append(np.stack([np.full(len(k), i), t[k], n], 1))
        return np.concatenate(out)

    def batch(self, S, L):
        o, h, x = np.empty((L, len(S), 45), np.float32), np.empty((L, len(S), 187), np.float32), np.empty((L // 2, len(S), 36, 64), np.uint8)
        for i, d in enumerate(self.f):
            m = np.flatnonzero(S[:, 0] == i)
            t, n = S[m, 1], S[m, 2]
            r = t[None] + np.arange(L)[:, None]
            o[:, m], h[:, m], x[:, m] = d["obs"][r, n], d["height"][r, n], d["depth"][t[None] // 2 + np.arange(L // 2)[:, None], n]
        e = [np.empty((L, len(S), 16), np.float32)] if "dyn" in self.f[0] else []
        for i, d in enumerate(self.f if e else []):
            m = np.flatnonzero(S[:, 0] == i)
            e[0][:, m] = d["dyn"][S[m, 1][None] + np.arange(L)[:, None], S[m, 2]]
        return [torch.from_numpy(a).to(DEV, non_blocking=True) for a in (o, h, x, *e)]


def train(data, L, steps, frames, seed, ter=None, init=None, lr=1e-3, actor=None):
    torch.manual_seed(seed)
    rng, net, S = np.random.default_rng(seed), Net(out=ter.dim if ter else 187).to(DEV), data.starts(L)
    A = np.concatenate([d["obs"][::20].reshape(-1, 45) for d in data.f]).astype(np.float32)
    net.mu[:], net.sd[:] = torch.tensor(A.mean(0)), torch.tensor(A.std(0) + 1e-2)
    if init:
        net.load_state_dict(torch.load(init, map_location=DEV))
    if ter:                                                     # z_Ter 的整體大小（所有維度共用一個數字，保留 teacher 各維的輕重）
        zs = ter(torch.from_numpy(np.concatenate([d["height"][::20].reshape(-1, 187) for d in data.f[:3]]).astype(np.float32)).to(DEV)).var(0).mean()
    ps = [*net.parameters(), *(q for q in (actor.parameters() if actor else []) if q.requires_grad)]
    if actor:                                                   # 動作的整體大小（12 個關節共用一個數字）
        o, h, _, e = data.batch(S[rng.integers(len(S), size=200)], L)
        zs = ter.act(o, e, ter(h)).flatten(0, 1).var(0).mean()
    opt = torch.optim.AdamW(ps, lr / 2, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps, pct_start=0.05)
    t, run = time.time(), 0.0
    for i in range(steps):
        o, h, x, *e = data.batch(S[rng.integers(len(S), size=frames // L)], L)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y, _ = net(net.feat(x).repeat_interleave(2, 0), o)
        if actor:
            loss = nn.functional.mse_loss(ter.act(o, e[0], y.float(), actor), ter.act(o, e[0], ter(h))) / zs
        else:
            loss = nn.functional.mse_loss(y.float(), ter(h)) / zs if ter else nn.functional.smooth_l1_loss(y.float(), h, beta=0.05)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step(), sch.step()
        run = loss.item() if i == 0 else 0.98 * run + 0.02 * loss.item()
        if (i + 1) % 500 == 0:
            print(f"L{L} {i + 1}/{steps} loss {run:.5f} {time.time() - t:.0f}s", flush=True)
    return net


@torch.no_grad()
def evaluate(net, data):
    """回傳每個（環境種類、地形）的逐點誤差總和與筆數；另外算「假設四周和腳下一樣高」的對照"""
    torch.manual_seed(0)
    res = {}
    for d in data.f:
        T, N = d["done"].shape
        gx, gy = np.meshgrid(np.linspace(-.8, .8, 17), np.linspace(-.5, .5, 11))
        feet = np.flatnonzero((np.abs(np.abs(gx.ravel()) - .3) < .01) & (np.abs(np.abs(gy.ravel()) - .1) < .01))
        key = torch.tensor(d["kind"] * 10 + d["terrain"], device=DEV).long()
        E = {k: torch.zeros(60, 187, device=DEV) for k in ("net", "flat")}
        cnt, h, age = torch.zeros(60, device=DEV), torch.zeros(1, N, net.gru.hidden_size, device=DEV), torch.zeros(N, device=DEV)
        for t in range(T):
            if t % 2 == 0:
                f = net.feat(torch.from_numpy(d["depth"][t // 2]).to(DEV)[None])
            y, h = net(f, torch.from_numpy(d["obs"][t].astype(np.float32)).to(DEV)[None], h)
            g = torch.from_numpy(d["height"][t].astype(np.float32)).to(DEV)
            ok = (age >= 50).float()
            E["net"].index_add_(0, key, (y[0] - g).abs() * ok[:, None])
            E["flat"].index_add_(0, key, (g[:, feet].mean(1, keepdim=True) - g).abs() * ok[:, None])
            cnt.index_add_(0, key, ok)
            z = torch.from_numpy(d["done"][t]).to(DEV)
            h, age = h * (~z)[None, :, None], (age + 1) * (~z)
        for k, v in (*E.items(), ("n", cnt)):
            res[k] = res.get(k, 0) + v.double().cpu().numpy()
    return res


@torch.no_grad()
def eval_z(net, data, ter):
    """z_Ter 的誤差比例（0 = 完全相同，1 = 只會猜平均）；高度版的輸出先通過 teacher 的地形 MLP"""
    torch.manual_seed(0)
    e = n = a = b = 0
    for d in data.f:
        T, N = d["done"].shape
        h, age = torch.zeros(1, N, net.gru.hidden_size, device=DEV), torch.zeros(N, device=DEV)
        for t in range(T):
            if t % 2 == 0:
                f = net.feat(torch.from_numpy(d["depth"][t // 2]).to(DEV)[None])
            y, h = net(f, torch.from_numpy(d["obs"][t].astype(np.float32)).to(DEV)[None], h)
            y = y[0] if y.shape[-1] == ter.dim else ter(y[0].clamp(-1, 1))
            g, ok = ter(torch.from_numpy(d["height"][t].astype(np.float32)).to(DEV)).double(), (age >= 50).double()[:, None]
            e, n, a, b = e + ((y - g) ** 2 * ok).sum(0), n + ok.sum(), a + (g * ok).sum(0), b + (g ** 2 * ok).sum(0)
            z = torch.from_numpy(d["done"][t]).to(DEV)
            h, age = h * (~z)[None, :, None], (age + 1) * (~z)
    return float((e / n).sum() / (b / n - (a / n) ** 2).sum())


@torch.no_grad()
def eval_a(net, actor, data, tea):
    """動作誤差：(誤差比例 0 = 和 teacher 相同、1 = 只會猜平均；關節目標角的均方根誤差，度)"""
    torch.manual_seed(0)
    e = n = a = b = 0
    for d in data.f:
        T, N = d["done"].shape
        h, age = torch.zeros(1, N, net.gru.hidden_size, device=DEV), torch.zeros(N, device=DEV)
        for t in range(T):
            if t % 2 == 0:
                f = net.feat(torch.from_numpy(d["depth"][t // 2]).to(DEV)[None])
            o, x = torch.from_numpy(d["obs"][t].astype(np.float32)).to(DEV), torch.from_numpy(d["dyn"][t]).to(DEV)
            y, h = net(f, o[None], h)
            g = tea.act(o, x, tea(torch.from_numpy(d["height"][t].astype(np.float32)).to(DEV))).double()
            y, ok = tea.act(o, x, y[0], actor), (age >= 50).double()[:, None]
            e, n, a, b = e + ((y - g) ** 2 * ok).sum(0), n + ok.sum(), a + (g * ok).sum(0), b + (g ** 2 * ok).sum(0)
            z = torch.from_numpy(d["done"][t]).to(DEV)
            h, age = h * (~z)[None, :, None], (age + 1) * (~z)
    return round(float((e / n).sum() / (b / n - (a / n) ** 2).sum()), 4), round(float((e / n).mean().sqrt()) * 0.5 * 57.2958, 3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lens", type=int, nargs="+", default=[24, 50, 100, 150])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--frames", type=int, default=9600)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--target", choices=["height", "zter", "action"], default="height")
    ap.add_argument("--teacher")
    ap.add_argument("--init")
    ap.add_argument("--actor", choices=["copy", "new", "fix"], default="copy")
    ap.add_argument("--actor_init")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--name")
    a = ap.parse_args()
    act = a.target == "action"
    ter = Teach(a.teacher) if act else Terrain(a.teacher) if a.target == "zter" else None
    os.makedirs(a.out, exist_ok=True)
    tr, va = Data(a.train, ter if act else None), Data(a.val, ter if act else None)
    for s in a.seeds:
        for L in a.lens:
            actor = make_actor(ter, a.actor, a.actor_init, s) if act else None
            net = train(tr, L, a.steps, a.frames, s, ter, a.init, a.lr, actor)
            if act:
                k = a.name or f"net_L{L}_s{s}.pt"
                torch.save(net.state_dict(), os.path.join(a.out, k)), torch.save(actor.state_dict(), os.path.join(a.out, k.replace("net", "actor", 1)))
                print("RESULT", json.dumps(dict(L=L, seed=s, act_err=eval_a(net, actor, va, ter))), flush=True)
                continue
            if ter:
                torch.save(net.state_dict(), os.path.join(a.out, a.name or f"net_L{L}_s{s}.pt"))
                print("RESULT", json.dumps(dict(L=L, seed=s, z_err=round(eval_z(net, va, ter), 4))), flush=True)
                continue
            r = evaluate(net, va)
            np.savez(os.path.join(a.out, f"eval_L{L}_s{s}.npz"), **r)
            torch.save(net.state_dict(), os.path.join(a.out, f"net_L{L}_s{s}.pt"))
            n = r["n"].sum()
            print("RESULT", json.dumps(dict(L=L, seed=s, mae_cm=round(100 * r["net"].sum() / n / 187, 3), flat_cm=round(100 * r["flat"].sum() / n / 187, 3))), flush=True)

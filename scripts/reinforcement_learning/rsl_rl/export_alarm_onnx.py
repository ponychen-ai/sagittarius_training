"""
export_alarm_onnx.py — 把 ALARM / NP3O 訓練好的 student encoder + actor 合成一個 ONNX，給部署用

部署時沒有特權資訊，所以只能用學生：
    history(900) ─► 重排成 (20 幀, 45) ─► Student LSTM ─► ê(4), î(32) ─┐
    policy obs(45) ────────────────────────────────────────────────────┴─► [obs_normalizer ─► MLP] ─► action(12)

新版 checkpoint（agent.yaml 的 alarm_encoder_cfg 有 history_term_dims）：
    LSTM 每一步記憶都從 0 開始跑完這 20 幀，步與步之間不帶記憶。
    hist 照 Isaac Lab 原本的 term-major 排法餵進來就好，重排已經包在 ONNX 裡。
    ONNX 介面（batch = 1）：
        輸入  obs    [1, 45]    這一步的 policy 觀測
              hist   [1, 900]   20 幀歷史（term-major，排法見 meta.json 的 history）
        輸出  action [1, 12]    網路原始輸出（還沒乘 action_scale）
              est    [1, 4]     學生估計的 (vx, vy, vz, 機身高度)，監看用

舊版 checkpoint（沒有 history_term_dims）：保留原本的行為，多了 h_in, c_in [1, 1, 256] 輸入
    和 h_out, c_out 輸出，每一步把上一步的 h_out, c_out 餵回 h_in, c_in（第一步給 0）。

放置位置（建議）：IsaacLab/scripts/reinforcement_learning/rsl_rl/export_alarm_onnx.py
用法（在 IsaacLab 資料夾、env_isaaclab 環境；不用開 Isaac Sim）：
    python scripts/reinforcement_learning/rsl_rl/export_alarm_onnx.py \
        logs/rsl_rl/sagittarius_lower_sym_new_np3o/2026-12-08_20-59-46/model_9999.pt
輸出：同一個資料夾下的 exported/policy.onnx 和 exported/meta.json
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("checkpoint", help="model_XXXX.pt")
ap.add_argument("--out", default=None, help="輸出資料夾（預設 <checkpoint 資料夾>/exported）")
ap.add_argument("--ts-file", default=None,
                help="teacher_student.py 的路徑（import rsl_rl.modules.teacher_student 失敗時才需要）")
args = ap.parse_args()

ckpt_path = os.path.abspath(args.checkpoint)
run_dir = os.path.dirname(ckpt_path)
out_dir = args.out or os.path.join(run_dir, "exported")
os.makedirs(out_dir, exist_ok=True)

# ============================================================ 1. 讀設定與權重
agent = yaml.safe_load(open(os.path.join(run_dir, "params", "agent.yaml")))
env = yaml.load(open(os.path.join(run_dir, "params", "env.yaml")), Loader=yaml.UnsafeLoader)
enc_cfg = dict(agent["algorithm"]["np3o_cfg"]["alarm_encoder_cfg"])
ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
print(f"[export] checkpoint: {ckpt_path}（iter {ck.get('iter')}，beta = {ck.get('beta')}）")
if ck.get("beta", 1.0) < 1.0:
    print(f"[export] 注意：beta = {ck['beta']:.3f} < 1，actor 有一部分是看老師的 latent 學的，部署（只有學生）可能會比較差")

# ============================================================ 2. 建 student encoder（用訓練時同一個類別）
try:
    from rsl_rl.modules.teacher_student import ALARMEncoderBundle
except ImportError:
    if not args.ts_file:
        raise SystemExit("import rsl_rl.modules.teacher_student 失敗：請用 --ts-file 指定 teacher_student.py")
    import importlib.util
    spec = importlib.util.spec_from_file_location("teacher_student", args.ts_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ALARMEncoderBundle = mod.ALARMEncoderBundle

bundle = ALARMEncoderBundle(**enc_cfg)
bundle.load_state_dict(ck["encoder_bundle_state_dict"])
bundle.eval()
student = bundle.student
P = enc_cfg["policy_obs_dim"]            # 45
H = enc_cfg["history_len"]               # 20
NE, NI = enc_cfg["explicit_dim"], enc_cfg["implicit_dim"]
NH = enc_cfg["student_lstm_hidden"]
LEGACY = student.legacy
print(f"[export] 學生 LSTM：{'舊版（帶記憶、history 未重排）' if LEGACY else '新版（每步記憶歸零、history 重排成 (幀, 45)）'}")
A = ck["actor_state_dict"]["mlp.6.weight"].shape[0] if "mlp.6.weight" in ck["actor_state_dict"] else 12

# ============================================================ 3. 建 actor（優先用訓練時同一個類別，保證正規化公式一樣）
actor_cfg = dict(agent["actor"])
actor_cfg.pop("class_name", None)
actor_in = P + NE + NI
actor = None
try:
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict
    td = TensorDict({"policy": torch.zeros(1, actor_in)}, batch_size=[1])
    actor = MLPModel(td, {"actor": ["policy"]}, "actor", A, **actor_cfg)
    actor.load_state_dict(ck["actor_state_dict"])
    actor.eval()
    norm, mlp = actor.obs_normalizer, actor.mlp
    print("[export] actor：用 rsl_rl.models.MLPModel 重建")
except Exception as ex:  # noqa: BLE001
    print(f"[export] 無法用 MLPModel 重建（{type(ex).__name__}: {ex}），改用手動重建")
    sd = ck["actor_state_dict"]
    act = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh}[actor_cfg.get("activation", "elu")]
    layers, i = [], 0
    while f"mlp.{i}.weight" in sd:
        w = sd[f"mlp.{i}.weight"]
        layers.append(nn.Linear(w.shape[1], w.shape[0]))
        if f"mlp.{i + 2}.weight" in sd:
            layers.append(act())
        i += 2
    mlp = nn.Sequential(*layers)
    mlp.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("mlp.")})

    class _Norm(nn.Module):  # rsl_rl EmpiricalNormalization：(x - mean) / (std + eps)，eps = 1e-2
        def __init__(self, mean, std, eps=1e-2):
            super().__init__()
            self.register_buffer("mean", mean)
            self.register_buffer("std", std)
            self.eps = eps

        def forward(self, x):
            return (x - self.mean) / (self.std + self.eps)

    norm = _Norm(sd["obs_normalizer._mean"], sd["obs_normalizer._std"])
    print("[export] 警告：手動重建假設 eps = 1e-2（rsl_rl 預設），下面的比對只能驗證 ONNX 轉換本身")
norm.eval()
mlp.eval()


# ============================================================ 4. 部署用的網路（記憶從外面帶進來）
class DeployPolicy(nn.Module):
    """新版：無狀態，和 StudentEncoder.forward 一樣（to_frames 重排 → LSTM 從 0 記憶跑 20 幀 → 取最後輸出）"""

    def __init__(self):
        super().__init__()
        self.student = student
        self.norm = norm
        self.mlp = mlp

    def forward(self, obs, hist):
        out, _ = self.student.lstm(self.student.to_frames(hist))
        last = out[:, -1, :]
        e = self.student.explicit_head(last)
        i = self.student.implicit_head(last)
        action = self.mlp(self.norm(torch.cat([obs, e, i], dim=-1)))
        return action, e


class DeployPolicyLegacy(nn.Module):
    """舊版：記憶從外面帶進來"""

    def __init__(self):
        super().__init__()
        self.lstm = student.lstm
        self.explicit_head = student.explicit_head
        self.implicit_head = student.implicit_head
        self.norm = norm
        self.mlp = mlp

    def forward(self, obs, hist, h_in, c_in):
        # 和舊版 StudentEncoder.forward 一樣：900 維直接 view 成 (20, 45) 丟進 LSTM，取最後一個輸出
        x = hist.view(hist.shape[0], H, P)
        out, (h_out, c_out) = self.lstm(x, (h_in, c_in))
        last = out[:, -1, :]
        e = self.explicit_head(last)
        i = self.implicit_head(last)
        action = self.mlp(self.norm(torch.cat([obs, e, i], dim=-1)))
        return action, h_out, c_out, e


net = (DeployPolicyLegacy() if LEGACY else DeployPolicy()).eval()

# ============================================================ 5. 轉 ONNX
onnx_path = os.path.join(out_dir, "policy.onnx")
if LEGACY:
    dummy = (torch.zeros(1, P), torch.zeros(1, H * P), torch.zeros(1, 1, NH), torch.zeros(1, 1, NH))
    names_in, names_out = ["obs", "hist", "h_in", "c_in"], ["action", "h_out", "c_out", "est"]
else:
    dummy = (torch.zeros(1, P), torch.zeros(1, H * P))
    names_in, names_out = ["obs", "hist"], ["action", "est"]
with torch.no_grad():
    try:
        torch.onnx.export(net, dummy, onnx_path, input_names=names_in, output_names=names_out,
                          opset_version=17, dynamo=False)
    except TypeError:  # 舊版 torch 沒有 dynamo 參數
        torch.onnx.export(net, dummy, onnx_path, input_names=names_in, output_names=names_out,
                          opset_version=17)
print(f"[export] 已寫入 {onnx_path}")

# ============================================================ 6. 比對：原本的類別（有狀態的 student + actor） vs ONNX
import onnxruntime as ort  # noqa: E402

sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
rng = np.random.default_rng(0)
mean = ck["actor_state_dict"]["obs_normalizer._mean"][0, :P].numpy()
std = ck["actor_state_dict"]["obs_normalizer._std"][0, :P].numpy()
student._hidden = student._cell = None             # 清掉 student 內部記憶
h = np.zeros((1, 1, NH), np.float32)
c = np.zeros((1, 1, NH), np.float32)
worst = 0.0
with torch.no_grad():
    for step in range(50):                           # 50 步，檢查記憶有沒有正確帶過去
        o = (mean + std * rng.standard_normal(P)).astype(np.float32)[None]
        hi = np.tile(o, (1, H)) + 0.1 * rng.standard_normal((1, H * P)).astype(np.float32)
        e_ref, i_ref = student(torch.from_numpy(hi))
        x = torch.cat([torch.from_numpy(o), e_ref, i_ref], dim=-1)
        if actor is not None:
            a_ref = actor(TensorDict({"policy": x}, batch_size=[1])).numpy()
        else:
            a_ref = mlp(norm(x)).numpy()
        if LEGACY:
            a_onnx, h, c, _ = sess.run(None, {"obs": o, "hist": hi.astype(np.float32), "h_in": h, "c_in": c})
        else:
            a_onnx, _ = sess.run(None, {"obs": o, "hist": hi.astype(np.float32)})
        worst = max(worst, float(np.abs(a_onnx - a_ref).max()))
print(f"[export] 50 步比對：PyTorch vs ONNX 最大差 {worst:.2e} " + ("OK" if worst < 1e-4 else "<- 太大，請回報"))

# ============================================================ 7. meta.json：部署端組觀測需要的所有資訊
robot = env["scene"]["robot"]
act_cfg = env["actions"]["joint_pos"]
actu = next(iter(robot["actuators"].values()))
default_pos = robot["init_state"]["joint_pos"]
policy_terms = [k for k, v in env["observations"]["policy"].items() if isinstance(v, dict) and "func" in v]
hist_grp = env["observations"]["history"]
hist_terms = [k for k, v in hist_grp.items() if isinstance(v, dict) and "func" in v]
dims = {"base_ang_vel": 3, "projected_gravity": 3, "velocity_commands": 3,
        "joint_pos": A, "joint_vel": A, "actions": A}
scales = {k: env["observations"]["policy"][k].get("scale") for k in policy_terms}
if any(s not in (None, 1.0) for s in scales.values()):
    print(f"[export] 警告：有觀測項目有 scale：{scales}，policy_onnx.py 目前假設全部沒有 scale")
meta = {
    "checkpoint": ckpt_path,
    "iter": ck.get("iter"),
    "beta": ck.get("beta"),
    "policy_dt": env["sim"]["dt"] * env["decimation"],
    "action_scale": act_cfg["scale"],
    "use_default_offset": act_cfg.get("use_default_offset", True),
    "default_joint_pos": default_pos,
    "kp": actu["stiffness"],
    "kd": actu["damping"],
    "policy_terms": [[k, dims[k]] for k in policy_terms],
    "history": {
        "length": H,
        "terms": [[k, dims[k], hist_grp[k]["history_length"]] for k in hist_terms],
        "layout": "term-major：每一項先排 20 幀（最舊 -> 最新），再接下一項；"
                  "Isaac Lab 的 CircularBuffer 第一次 append 時會把 20 格全部填成同一筆",
    },
    "lstm_hidden": NH,
    "lstm_stateful": LEGACY,   # True：要帶 h_in/c_in；False：每步只餵 obs 和 hist
    "command_ranges": {k: list(v) for k, v in env["commands"]["base_velocity"]["ranges"].items()
                       if k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")},
    "usd_path": robot["spawn"]["usd_path"],
}
assert sum(d for _, d in meta["policy_terms"]) == P, "policy obs 維度對不上"
assert sum(d * n for _, d, n in meta["history"]["terms"]) == H * P, "history 維度對不上"
with open(os.path.join(out_dir, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
print(f"[export] 已寫入 {os.path.join(out_dir, 'meta.json')}")
print(f"[export] policy obs 順序：{policy_terms}")
print(f"[export] action_scale={meta['action_scale']} Kp={meta['kp']} Kd={meta['kd']} "
      f"default_joint_pos={default_pos} policy_dt={meta['policy_dt']}")

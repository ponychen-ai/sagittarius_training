from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app

import torch
import gymnasium as gym
import isaaclab_tasks  # noqa: F401
import isaaclab.utils.math as mu
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

task = "Isaac-Velocity-Rough-Sagittarius-NP3O-Play-v0"
cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
cfg.scene.num_envs = 1
cfg.events.add_base_mass = None   # 關掉質量隨機化
cfg.events.base_com = None        # 關掉重心隨機化
env = gym.make(task, cfg=cfg)
env.reset()

r = env.unwrapped.scene["robot"]
m = r.root_physx_view.get_masses()[0].to(r.device)
d = r.data
pc = d.body_com_pos_w[0]
pb = getattr(d, "root_link_pos_w", d.root_pos_w)[0]
q = getattr(d, "root_link_quat_w", d.root_quat_w)[0].expand(len(m), 4)
rot_inv = getattr(mu, "quat_apply_inverse", None) or mu.quat_rotate_inverse
rel = rot_inv(q, pc - pb)
com = (m[:, None] * rel).sum(0) / m.sum()

names = r.body_names
def group(prefix):
    return sum(float(m[i]) for i, n in enumerate(names) if n.startswith(prefix))
print(f"RESULT 總質量 {float(m.sum()):.3f} kg")
for leg in ["FL", "FR", "RL", "RR"]:
    print(f"RESULT {leg} 腿質量 {group(leg):.3f} kg")
print(f"RESULT 重心 (base 座標, mm): x={com[0]*1000:+.1f}  y={com[1]*1000:+.1f}  z={com[2]*1000:+.1f}")
app.close()

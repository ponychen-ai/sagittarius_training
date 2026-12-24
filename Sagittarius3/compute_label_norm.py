"""
compute_label_norm.py — 開訓前抽樣，算顯式標籤（simple，10 維）每一維的平均與標準差（TRAINING_SPEC.md 第 1 節）

分布和訓練相同，但質量用課程的最終上限（0–10 kg），這樣後期負載變重時常數仍然適用：
  機身質量 ±5 kg、質心 x −0.15～+0.10 / y ±0.10 / z ±0.05；G1 20% 無負載、G2 45%、G3 35%（出現前無負載）；
  固定箱 / 低摩擦箱 / 圓筒各 1/3，在籃底可放範圍內均勻。
執行（repo 根目錄）：python Sagittarius3/compute_label_norm.py → 把印出的兩行貼進 sagittarius_load_math.py 的 LABEL_NORM
"""
import importlib.util
import os
import xml.etree.ElementTree as ET

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MATH = os.path.join(ROOT, "source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/anymal_d",
                    "sagittarius_load_math.py")
spec = importlib.util.spec_from_file_location("lm", MATH)
lm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lm)

N = 200_000
g = torch.Generator().manual_seed(0)


def U(lo, hi, *shape):
    return torch.rand(*shape, generator=g) * (hi - lo) + lo


def link(name):
    """URDF 的 (質量, 質心, 慣量)，擴成 N 份。"""
    for el in ET.parse(os.path.join(ROOT, "Sagittarius3/urdf/Sagittarius3_legs_basket.urdf")).getroot().iter("link"):
        if el.get("name") == name:
            i = el.find("inertial")
            a = {k: float(v) for k, v in i.find("inertia").attrib.items()}
            mat = [[a["ixx"], a["ixy"], a["ixz"]], [a["ixy"], a["iyy"], a["iyz"]], [a["ixz"], a["iyz"], a["izz"]]]
            c = [float(x) for x in i.find("origin").get("xyz").split()]
            return (torch.full((N,), float(i.find("mass").get("value"))), torch.tensor(c).expand(N, 3),
                    torch.tensor(mat).expand(N, 3, 3))


m0, c0, I0 = link("base_link")
mk, ck, Ik = link("basket_Link")
BASKET = torch.tensor([-0.15458, 0.0, 0.06])
ck = ck + BASKET
nom = lm.combine_bodies(m0, c0, I0, mk, ck, Ik)

# 機身隨機化（慣量跟著質量等比例縮放，和 randomize_rigid_body_mass 相同）
m1 = m0 + U(-5, 5, N)
c1 = c0 + torch.stack([U(-0.15, 0.10, N), U(-0.10, 0.10, N), U(-0.05, 0.05, N)], -1)
base = lm.combine_bodies(m1, c1, I0 * (m1 / m0)[:, None, None], mk, ck, Ik)

# 負載
grp = torch.rand(N, generator=g)
appear, t = U(1, 12, N), U(0, 20, N)
present = (grp >= 0.20) & ((grp < 0.65) | (t >= appear))
cyl = torch.rand(N, generator=g) < 1 / 3
m = U(0, 10, N).clamp(min=0.2) * present
half = torch.where(cyl[:, None], torch.tensor([0.10, 0.05, 0.05]), torch.tensor([0.10, 0.08, 0.08]))
free = torch.tensor([0.186, 0.137]) - half[:, :2] - 0.005
c2 = torch.cat([U(-1, 1, N, 2) * free, half[:, 2:]], -1) + BASKET
I2 = torch.where(cyl[:, None, None], lm.cylinder_inertia(m, 0.05, 0.20, 0), lm.box_inertia(m, (0.20, 0.16, 0.16)))

lab = lm.inertia_label("simple", *base, m, c2, I2, *nom)
print("mean", [round(x, 5) for x in lab.mean(0).tolist()])
print("std ", [round(x, 5) for x in lab.std(0).tolist()])

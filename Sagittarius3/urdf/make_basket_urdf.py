"""
make_basket_urdf.py — 從 Sagittarius3_legs.urdf 產生 Sagittarius3_legs_basket.urdf

原本籃子的碰撞是 basket_Link.STL，轉 USD 時用 convex_hull → 變成實心盒子，負載會「浮在」籃子上面，
也撞不到護欄。這裡把籃子的碰撞換成 5 個 box：底板 + 前後左右 4 面護欄（尺寸量自 basket_Link.STL）。
  外形 0.398 × 0.30 m；內側 0.372 × 0.274 m（半寬 0.186 / 0.137）；底板上表面 z = 0；護欄頂 z = 0.032。
執行：python make_basket_urdf.py（在這個資料夾）
"""
import re

SRC, DST = "Sagittarius3_legs.urdf", "Sagittarius3_legs_basket.urdf"
OUT_HX, OUT_HY = 0.199, 0.150      # 外側半寬
IN_HX, IN_HY = 0.186, 0.137        # 內側半寬
RAIL_TOP = 0.032                   # 護欄頂（籃底上表面 = 0）
FLOOR_T = 0.010                    # 底板厚度（往下長；和機身重疊沒關係，自我碰撞是關的）


def box(x, y, z, sx, sy, sz):
    return (f'    <collision>\n      <origin xyz="{x:.4f} {y:.4f} {z:.4f}" rpy="0 0 0" />\n'
            f'      <geometry>\n        <box size="{sx:.4f} {sy:.4f} {sz:.4f}" />\n      </geometry>\n    </collision>\n')


wall_tx, wall_ty = OUT_HX - IN_HX, OUT_HY - IN_HY
cols = [
    box(0, 0, -FLOOR_T / 2, 2 * OUT_HX, 2 * OUT_HY, FLOOR_T),                                  # 底板
    box(+(IN_HX + wall_tx / 2), 0, RAIL_TOP / 2, wall_tx, 2 * OUT_HY, RAIL_TOP),               # 前
    box(-(IN_HX + wall_tx / 2), 0, RAIL_TOP / 2, wall_tx, 2 * OUT_HY, RAIL_TOP),               # 後
    box(0, +(IN_HY + wall_ty / 2), RAIL_TOP / 2, 2 * IN_HX, wall_ty, RAIL_TOP),                # 左
    box(0, -(IN_HY + wall_ty / 2), RAIL_TOP / 2, 2 * IN_HX, wall_ty, RAIL_TOP),                # 右
]

s = open(SRC, encoding="utf-8").read()
pat = re.compile(r'(<link name="basket_Link">.*?)(    <collision>.*?</collision>\n)(  </link>)', re.S)
m = pat.search(s)
assert m, "找不到 basket_Link 的 collision"
s = s[: m.start(2)] + "".join(cols) + s[m.end(2):]
open(DST, "w", encoding="utf-8").write(s)
print("寫好", DST)

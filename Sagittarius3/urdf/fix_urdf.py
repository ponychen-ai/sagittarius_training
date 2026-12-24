"""
fix_urdf.py (v2) — 把 SolidWorks exporter 匯出的 Sagittarius URDF 修正好，並產生兩個版本

用法（在 urdf 資料夾裡執行）：
    python fix_urdf.py "Sagittarius(gripper).urdf" --foot-radius 0.0415 \
        --robotiq ~/Downloads/robotiq_arg85_description-master

會產生：
    <名稱>_full.urdf   全身可動 + 兩支 Robotiq 2F-85 夾爪（給同學做上半身 / 抓取）
    <名稱>_legs.urdf   上半身全部鎖死、夾爪合併成一塊，只剩 12 個腿關節（訓練步態用）

v2 新增：
  - 所有轉動關節的轉軸統一成正方向（-1 → +1），Pitch=+Y、Roll=+X、Yaw=+Z
  - 接上 Robotiq 2F-85（社群 URDF），總重補到官方 925 g（含轉接座 GRP-CPL-062）
  - TCP（L/R_EE_Link）改掛在夾爪底座下：閉合時兩指腹中心，Mount 前方 151.5 mm
    方向：Z = 接近方向、Y = 開合方向（零點朝機器人右側）、X = 朝上
  - 手腕 WR_Roll 慣量（SolidWorks 實測）、右手 D435i 質量/慣量
  - 三顆相機各加一個 ROS 光學座標系（*_optical_Link，Z 前 / X 右 / Y 下），只在 full 版
  - 清掉 Gripper_Mount / EE 的 dummy 零件，修正 R_Gripper_Mount 命名
  - legs 版把每支夾爪（Mount + Robotiq 9 個 link + EE）合併成一個 L/R_Gripper_Link，減少剛體數量
"""
import argparse
import glob
import math
import os
import re
import shutil
import xml.etree.ElementTree as ET

# =====================================================================
# 0. 設定區
# =====================================================================
D = math.pi / 180

# ---------- 1. 正確的慣量（kg·m²），覆蓋 exporter 算錯的值 (ixx, iyy, izz, ixy, ixz, iyz) ----------
INERTIA = {
    "base_link": (0.1893, 0.4436, 0.6017, 0, 0, 0),
    "Waist_Yaw_Link": (2.799e-3, 3.084e-3, 3.044e-3, 0, 0, 0),
    "Torso_Link": (7.322e-2, 4.951e-2, 4.205e-2, 0, 0, 0),
    "Head_Yaw_Link": (1.975e-4, 1.100e-4, 1.999e-4, 0, 0, 0),
    "Head_Pitch_Link": (9.470e-4, 5.686e-4, 6.559e-4, 0, 0, 0),
    "Low_camera_Link": (5.24e-5, 7.5e-6, 5.24e-5, 0, 0, 0),        # D435i
    "Head_camera_Link": (5.135e-4, 4.804e-5, 5.083e-4, 0, 0, 0),   # D455
    "R_Hand_camera_Link": (5.24e-5, 7.5e-6, 5.24e-5, 0, 0, 0),     # D435i（座標系跟 base 平行：長邊沿 Y）
    # 手腕（SolidWorks 物質特性實測，已換到各自 link 座標系）
    "L_WR_Roll_Link": (8.2229e-5, 4.9435e-5, 3.4902e-5, 0, 0, 0),
    # FT 300-S（440 g，圓餅狀，中心軸 = R_FT_Link 的 X）
    "R_FT_Link": (4.170e-4, 2.68e-4, 2.68e-4, 0, 0, 0),
}
for leg in ("FR", "FL", "RR", "RL"):
    s = 1 if leg[0] == "R" else -1          # 後腿 +1，前腿 -1（前後鏡射 → ixz 正負相反）
    INERTIA[f"{leg}_HAA_Link"] = (3.079e-3, 3.724e-3, 3.290e-3, 0, s * 6.92e-5, 0)
    INERTIA[f"{leg}_HFE_Link"] = (3.892e-3, 3.817e-3, 2.519e-3, 0, s * 1.333e-3, 0)
    INERTIA[f"{leg}_KFE_Link"] = (2.009e-2, 2.535e-2, 8.719e-3, 0, -s * 9.856e-3, 0)
for side in ("L", "R"):
    INERTIA[f"{side}_SH_Pitch_Link"] = (2.686e-3, 2.187e-3, 1.894e-3, 0, 0, 0)
    INERTIA[f"{side}_SH_Roll_Link"] = (1.425e-3, 1.002e-3, 9.719e-4, 0, 0, 0)
    INERTIA[f"{side}_SH_Yaw_Link"] = (1.780e-3, 1.893e-3, 7.767e-4, 0, 0, 0)
    INERTIA[f"{side}_EL_Pitch_Link"] = (2.965e-4, 2.974e-4, 2.974e-4, 0, 0, 0)
    INERTIA[f"{side}_EL_Yaw_Link"] = (7.797e-4, 1.779e-3, 1.891e-3, 0, 0, 0)

# exporter 算不出來的 link：質量與重心也要覆蓋 (mass, (x, y, z))
MASS_COM = {
    "Waist_Yaw_Link": (1.9049, (4.0225e-05, -0.0045147, 0.061542)),
    "Low_camera_Link": (0.072, (0, 0, 0)),
    "Head_camera_Link": (0.380, (0, 0, 0)),
    "R_Hand_camera_Link": (0.072, (0, 0, 0)),
    # FT 300-S 手冊 Sec.5.2：重量約 442 g；重心 (x=-6, y=0, z=13.5) mm（感測器座標，從手腕面量）
    # → 換到 R_FT_Link：往前 13.5 mm；感測器 -X = 機器人右邊 → y = -6 mm
    "R_FT_Link": (0.442, (0.0135, -0.006, 0.0)),
}

# ---------- 右手腕：有沒有裝力感測器，手腕零件不一樣 → 兩組數字，程式自動判斷（有 R_FT_Link 就是力感版）----------
# SW 是「正張量表示法」→ 交叉項要加負號
R_WR_ROLL = {
    "ft": {"inertia": (3.43809e-4, 2.77312e-4, 1.00429e-4, -2.638e-8, -4.34125e-5, -1.0222e-7),
           "mass_com": (0.17407, (0.01460, 0.00001, 0.03007))},          # 3 個零件，R_WR_Roll 座標系量
    "gripper": {"inertia": (2.92614e-4, 2.27513e-4, 9.8553e-5, -2.59e-8, -3.87955e-5, -9.151e-8),
                "mass_com": None},                                          # 質量/重心沿用 exporter
}

# ---------- FT 300-S 量測座標系（R_FT_sensor_frame，只在 full 版）----------
# 依 Robotiq FT 300 手冊 p.10-11：Z 穿過中心孔、指向工具；X 指向「遠離接頭」那側；Y 用右手定則
# 原點：手冊 Fig. 1.2 畫在工具側表面中心 → 感測器朝夾爪那一面（= R_FT_Link 往前 37.2 mm，也就是 Mount 的位置）
# 外殼刻字「Y↰Z」在機器人內側（朝左），對照得到：Z = 前、X = 機器人左、Y = 上（皆為 R_FT_Link 座標）
FT_SENSOR_X = (0, 1, 0)
FT_SENSOR_Z = (1, 0, 0)
FT_SENSOR_XYZ = (0.0372, 0, 0)

# ---------- 2. 關節限位 (lower, upper) rad，以匯出姿勢為 0；effort / velocity 可選 ----------
# HAA 軸 = +X：從機器人正前方看逆時針為正（左腿往外 = 正、右腿往外 = 負）
# HFE/KFE 軸 = +Y：腳往後擺為正
LIMITS = {
    "FL_HAA_joint": (-15 * D, 180 * D), "RL_HAA_joint": (-15 * D, 180 * D),
    "FR_HAA_joint": (-180 * D, 15 * D), "RR_HAA_joint": (-180 * D, 15 * D),
    "FL_HFE_joint": (-90 * D, 30 * D), "FR_HFE_joint": (-90 * D, 30 * D),
    "FL_KFE_joint": (-70 * D, 90 * D), "FR_KFE_joint": (-70 * D, 90 * D),
    "RL_HFE_joint": (-30 * D, 90 * D), "RR_HFE_joint": (-30 * D, 90 * D),
    "RL_KFE_joint": (-90 * D, 70 * D), "RR_KFE_joint": (-90 * D, 70 * D),
}
# ---------- 上半身限位（度）：轉軸都是正方向 Pitch=+Y、Roll=+X、Yaw=+Z ----------
# 腰/頭：Yaw 正 = 往左轉（從上往下看逆時針）；Pitch 正 = 往前傾 / 低頭
LIMITS.update({
    "Waist_Yaw_joint": (-180 * D, 90 * D),
    "Waist_Pitch_joint": (-40 * D, 60 * D),
    "Head_Yaw_joint": (-90 * D, 90 * D),
    "Head_Pitch_joint": (-30 * D, 30 * D),
})
# 手臂：以左手為準。Pitch / EL_Pitch / EL_Yaw / WR_Roll 左右一樣；
# SH_Roll、SH_Yaw 左右鏡射（右手 = 左手範圍上下顛倒再加負號），因為同一個正方向，對右手來說是往內
ARM_L = {
    "SH_Pitch": (-210, 30),   # 負 = 手臂往前往上抬
    "SH_Roll": (-60, 120),    # 正 = 左手往外張（+X 轉軸，往 +Y 擺）
    "SH_Yaw": (-30, 150),     # 正 = 左手前臂往外轉
    "EL_Pitch": (0, 90),      # 0 = 零點姿勢（前臂朝前），正 = 前臂往下伸直
    "EL_Yaw": (-90, 90),
    "WR_Roll": (-165, 165),
}
MIRROR = {"SH_Roll", "SH_Yaw"}
for j, (lo, hi) in ARM_L.items():
    LIMITS[f"L_{j}_joint"] = (lo * D, hi * D)
    LIMITS[f"R_{j}_joint"] = ((-hi * D, -lo * D) if j in MIRROR else (lo * D, hi * D))
# 手腕 roll 的 effort (N·m) / velocity (rad/s)：gripper 與 force_sensor 兩版相同（2026-12-24 由 7 / 18.64 改為 34 / 11.62）
EFFORT_VEL = {}
for side in ("L", "R"):
    EFFORT_VEL[f"{side}_WR_Roll_joint"] = (34.0, 11.62)

# ---------- 3. legs 版本要鎖死的上半身關節 ----------
UPPER_JOINTS = ["Waist_Yaw_joint", "Waist_Pitch_joint", "Head_Yaw_joint", "Head_Pitch_joint"] + [
    f"{s}_{j}_joint" for s in ("L", "R") for j in ("SH_Pitch", "SH_Roll", "SH_Yaw", "EL_Pitch", "EL_Yaw", "WR_Roll")
]

# ---------- 4. Robotiq 2F-85 ----------
GRIPPER_TOTAL_MASS = 0.925   # 官方規格（含轉接座 GRP-CPL-062）
TCP_Z = 0.1515               # Mount（= Robotiq 底座原點）到閉合時兩指腹中心的距離 (m)
SMALL_MASS = 1e-3            # 純座標系 link（Mount / EE / optical）用的小質量
SMALL_I = 1e-8

CAMERAS = ["Low_camera_Link", "Head_camera_Link", "R_Hand_camera_Link"]


# =====================================================================
# 小工具：純 Python 的旋轉 / 4x4 轉換（不需要 numpy）
# =====================================================================
def fmt(v):
    return "0" if abs(v) < 1e-15 else f"{v:.6g}"


def vec(s):
    return [float(x) for x in s.split()]


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]]


def R_to_rpy(R):
    p = math.atan2(-R[2][0], math.hypot(R[2][1], R[2][2]))
    if math.hypot(R[2][1], R[2][2]) < 1e-9:          # pitch = ±90°（萬向鎖）：roll 設 0，全部丟給 yaw
        return 0.0, p, math.atan2(-R[0][1], R[1][1])
    r = math.atan2(R[2][1], R[2][2])
    y = math.atan2(R[1][0], R[0][0])
    return r, p, y


def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]


def T_from(xyz, rpy):
    R = rpy_to_R(*rpy)
    return [R[0] + [xyz[0]], R[1] + [xyz[1]], R[2] + [xyz[2]], [0, 0, 0, 1]]


def T_parts(T):
    R = [row[:3] for row in T[:3]]
    return [T[0][3], T[1][3], T[2][3]], R


def origin_T(el):
    o = el.find("origin")
    if o is None:
        return T_from([0, 0, 0], [0, 0, 0])
    return T_from(vec(o.get("xyz", "0 0 0")), vec(o.get("rpy", "0 0 0")))


def set_origin(el, T):
    o = el.find("origin")
    if o is None:
        o = ET.SubElement(el, "origin")
        el.remove(o)
        el.insert(0, o)
    xyz, R = T_parts(T)
    o.set("xyz", " ".join(fmt(v) for v in xyz))
    o.set("rpy", " ".join(fmt(v) for v in R_to_rpy(R)))


def get_inertial(link):
    ine = link.find("inertial")
    m = float(ine.find("mass").get("value"))
    To = origin_T(ine)
    I = ine.find("inertia")
    g = lambda k: float(I.get(k, "0"))
    M = [[g("ixx"), g("ixy"), g("ixz")], [g("ixy"), g("iyy"), g("iyz")], [g("ixz"), g("iyz"), g("izz")]]
    return m, To, M


def set_inertial(link, m, com, I, rpy=(0, 0, 0)):
    ine = link.find("inertial")
    if ine is None:
        ine = ET.SubElement(link, "inertial")
    for c in list(ine):
        ine.remove(c)
    ET.SubElement(ine, "origin", xyz=" ".join(fmt(v) for v in com), rpy=" ".join(fmt(v) for v in rpy))
    ET.SubElement(ine, "mass", value=fmt(m))
    ET.SubElement(ine, "inertia", ixx=fmt(I[0][0]), ixy=fmt(I[0][1]), ixz=fmt(I[0][2]),
                  iyy=fmt(I[1][1]), iyz=fmt(I[1][2]), izz=fmt(I[2][2]))


def make_frame_link(robot, name):
    """純座標系 link：小質量、沒有外型。"""
    link = robot.find(f"link[@name='{name}']")
    if link is None:
        link = ET.SubElement(robot, "link", name=name)
    for tag in ("visual", "collision"):
        for el in link.findall(tag):
            link.remove(el)
    set_inertial(link, SMALL_MASS, (0, 0, 0), [[SMALL_I, 0, 0], [0, SMALL_I, 0], [0, 0, SMALL_I]])
    return link


def add_fixed_joint(robot, name, parent, child, xyz, rpy):
    j = ET.SubElement(robot, "joint", name=name, type="fixed")
    ET.SubElement(j, "origin", xyz=" ".join(fmt(v) for v in xyz), rpy=" ".join(fmt(v) for v in rpy))
    ET.SubElement(j, "parent", link=parent)
    ET.SubElement(j, "child", link=child)
    return j


# =====================================================================
# 修正步驟
# =====================================================================
def rename(robot):
    """R_Gripper_Mount → R_Gripper_Mount_Link（joint 也一起改名）"""
    for side in ("L", "R"):
        for l in robot.findall("link"):
            if l.get("name") == f"{side}_Gripper_Mount":
                l.set("name", f"{side}_Gripper_Mount_Link")
        for j in robot.findall("joint"):
            if j.get("name") == f"{side}_Gripper_Mount":
                j.set("name", f"{side}_Gripper_Mount_joint")
            for tag in ("parent", "child"):
                e = j.find(tag)
                if e is not None and e.get("link") == f"{side}_Gripper_Mount":
                    e.set("link", f"{side}_Gripper_Mount_Link")


def normalize_axes(robot):
    """轉軸 (-1,0,0)/(0,-1,0)/(0,0,-1) → 正方向"""
    flipped = []
    for j in robot.findall("joint"):
        if j.get("type") not in ("revolute", "continuous", "prismatic"):
            continue
        ax = j.find("axis")
        v = vec(ax.get("xyz"))
        nz = [i for i, c in enumerate(v) if abs(c) > 1e-6]
        if len(nz) != 1:
            print(f"  [警告] {j.get('name')} 的轉軸 {v} 不是沿 X/Y/Z，沒有自動修正，請檢查座標系")
            continue
        if v[nz[0]] < 0:
            v = [abs(c) for c in v]
            ax.set("xyz", " ".join(fmt(c) for c in v))
            flipped.append(j.get("name"))
    if flipped:
        print(f"  轉軸翻成正方向（{len(flipped)} 個）：{', '.join(flipped)}")


def fix_common(robot, foot_radius):
    rename(robot)
    normalize_axes(robot)
    links = {l.get("name"): l for l in robot.findall("link")}
    ver = "ft" if "R_FT_Link" in links else "gripper"
    print(f"  版本判斷：{'有力感測器' if ver == 'ft' else '沒有力感測器'} → 右手腕用「{ver}」那組數字")
    inertia = dict(INERTIA, R_WR_Roll_Link=R_WR_ROLL[ver]["inertia"])
    if ver == "gripper":                      # 沒有力感測器的版本，不用處理 R_FT_Link（也就不會跳警告）
        inertia.pop("R_FT_Link", None)
    mass_com = {k: v for k, v in MASS_COM.items() if not (ver == "gripper" and k == "R_FT_Link")}
    if R_WR_ROLL[ver]["mass_com"] is not None:
        mass_com["R_WR_Roll_Link"] = R_WR_ROLL[ver]["mass_com"]
    for name, (ixx, iyy, izz, ixy, ixz, iyz) in inertia.items():
        if name not in links:
            print(f"  [警告] 找不到 link {name}，略過")
            continue
        I = links[name].find("inertial/inertia")
        for k, v in zip(("ixx", "iyy", "izz", "ixy", "ixz", "iyz"), (ixx, iyy, izz, ixy, ixz, iyz)):
            I.set(k, fmt(v))
    for name, (m, com) in mass_com.items():
        if name in links:
            links[name].find("inertial/mass").set("value", fmt(m))
            if com is not None:
                links[name].find("inertial/origin").set("xyz", " ".join(fmt(c) for c in com))
    for j in robot.findall("joint"):
        if j.get("type") == "fixed":
            for lim in j.findall("limit"):
                j.remove(lim)
        if j.get("name") in LIMITS:
            lo, hi = LIMITS[j.get("name")]
            lim = j.find("limit")
            lim.set("lower", f"{lo:.4f}")
            lim.set("upper", f"{hi:.4f}")
        if j.get("name") in EFFORT_VEL:
            e, v = EFFORT_VEL[j.get("name")]
            j.find("limit").set("effort", fmt(e))
            j.find("limit").set("velocity", fmt(v))
    for mesh in robot.iter("mesh"):
        fn = mesh.get("filename")
        if fn.startswith("package://"):
            mesh.set("filename", "../meshes/" + os.path.basename(fn))
    if foot_radius:
        for name, link in links.items():
            if name.endswith("_foot_Link"):
                geom = link.find("collision/geometry")
                for c in list(geom):
                    geom.remove(c)
                ET.SubElement(geom, "sphere", radius=fmt(foot_radius))
                link.find("collision/origin").set("xyz", "0 0 0")


def attach_robotiq(robot, side, rq_root):
    """把 Robotiq 2F-85 接到 {side}_Gripper_Mount_Link 下面，EE 改掛到夾爪底座"""
    rq = ET.parse(os.path.join(rq_root, "robots", "robotiq_arg85_description.URDF")).getroot()
    pre = f"{side}_"
    base_name = pre + "robotiq_85_base_link"
    # 1. 複製 link
    total_fingers = 0.0
    for l in rq.findall("link"):
        nl = ET.fromstring(ET.tostring(l))
        nl.set("name", pre + l.get("name"))
        for mesh in nl.iter("mesh"):
            mesh.set("filename", "../meshes/" + os.path.basename(mesh.get("filename")))
        for mat in nl.iter("material"):
            mat.set("name", "robotiq_black")
            for c in list(mat):
                mat.remove(c)
            ET.SubElement(mat, "color", rgba="0.15 0.15 0.15 1")
        robot.append(nl)
        if l.get("name") != "robotiq_85_base_link":
            total_fingers += float(l.find("inertial/mass").get("value"))
    # 2. 複製 joint（含 mimic）
    for j in rq.findall("joint"):
        nj = ET.fromstring(ET.tostring(j))
        nj.set("name", pre + j.get("name"))
        for tag in ("parent", "child"):
            nj.find(tag).set("link", pre + j.find(tag).get("link"))
        mm = nj.find("mimic")
        if mm is not None:
            mm.set("joint", pre + mm.get("joint"))
            # 社群版 URDF 的 mimic 關節限位都寫 0~0.8757，但 multiplier = -1 的關節實際要轉到負角度
            # （ROS 只拿來顯示不會檢查，物理模擬會被限位卡住 → 手指歪掉）→ 依 finger_joint 的範圍重算
            src = rq.find(f"joint[@name='{mm.get('joint')[len(pre):]}']/limit")
            k, off = float(mm.get("multiplier", "1")), float(mm.get("offset", "0"))
            lo, hi = sorted((k * float(src.get("lower")) + off, k * float(src.get("upper")) + off))
            lim = nj.find("limit")
            lim.set("lower", fmt(lo - 0.05))
            lim.set("upper", fmt(hi + 0.05))
        if nj.get("type") == "fixed":
            for lim in nj.findall("limit"):
                nj.remove(lim)
        robot.append(nj)
    # 3. 底座質量補到總重 925 g，慣量照比例放大
    base = robot.find(f"link[@name='{base_name}']")
    m0, To, I0 = get_inertial(base)
    m_new = GRIPPER_TOTAL_MASS - total_fingers
    k = m_new / m0
    xyz, R = T_parts(To)
    set_inertial(base, m_new, xyz, [[v * k for v in row] for row in I0], R_to_rpy(R))
    # 4. Mount 清成純座標系，接上底座
    mount = f"{side}_Gripper_Mount_Link"
    make_frame_link(robot, mount)
    add_fixed_joint(robot, f"{side}_Gripper_Mount_to_robotiq", mount, base_name, (0, 0, 0), (0, 0, 0))
    # 5. EE 改掛到底座：Z 前、X 上、Y 右（相對 Robotiq 底座繞 Z 轉 +90°）
    ee = f"{side}_EE_Link"
    make_frame_link(robot, ee)
    for j in robot.findall("joint"):
        if j.find("child").get("link") == ee:
            robot.remove(j)
    add_fixed_joint(robot, f"{side}_EE_joint", base_name, ee, (0, 0, TCP_Z), (0, 0, math.pi / 2))
    return m_new, total_fingers


def add_optical_frames(robot):
    for cam in CAMERAS:
        if robot.find(f"link[@name='{cam}']") is None:
            continue
        opt = cam.replace("_Link", "_optical_Link")
        make_frame_link(robot, opt)
        add_fixed_joint(robot, cam.replace("_Link", "_optical_joint"), cam, opt, (0, 0, 0), (-math.pi / 2, 0, -math.pi / 2))
    # 力感測器的量測座標系
    if robot.find("link[@name='R_FT_Link']") is not None:
        x, z = FT_SENSOR_X, FT_SENSOR_Z
        y = (z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0])   # y = z × x
        R = [[x[i], y[i], z[i]] for i in range(3)]
        make_frame_link(robot, "R_FT_sensor_frame")
        add_fixed_joint(robot, "R_FT_sensor_joint", "R_FT_Link", "R_FT_sensor_frame", FT_SENSOR_XYZ, R_to_rpy(R))


def lock_upper(robot):
    names = {j.get("name"): j for j in robot.findall("joint")}
    for jn in UPPER_JOINTS:
        j = names.get(jn)
        if j is None:
            print(f"  [警告] 找不到 joint {jn}，略過")
            continue
        j.set("type", "fixed")
        for tag in ("limit", "mimic", "axis"):
            for e in j.findall(tag):
                j.remove(e)


def collapse_subtree(robot, root_name, new_name):
    """把 root 底下整棵子樹（不管關節類型，以 0 度姿勢）合併成一個 link：
    質量/重心/慣量正確合成，所有外型與碰撞保留（各自換算位置）。"""
    links = {l.get("name"): l for l in robot.findall("link")}
    kids = {}
    for j in robot.findall("joint"):
        kids.setdefault(j.find("parent").get("link"), []).append(j)
    members, stack, rm_joints = [], [(root_name, T_from([0, 0, 0], [0, 0, 0]))], []
    while stack:
        ln, T = stack.pop()
        members.append((ln, T))
        for j in kids.get(ln, []):
            rm_joints.append(j)
            stack.append((j.find("child").get("link"), matmul(T, origin_T(j))))
    M, csum, parts = 0.0, [0, 0, 0], []
    for ln, T in members:
        m, To, I = get_inertial(links[ln])
        Tc = matmul(T, To)
        c, R = T_parts(Tc)
        Iw = matmul(matmul(R, I), [list(r) for r in zip(*R)])
        parts.append((m, c, Iw))
        M += m
        csum = [csum[i] + m * c[i] for i in range(3)]
    com = [v / M for v in csum]
    Itot = [[0.0] * 3 for _ in range(3)]
    for m, c, Iw in parts:
        d = [c[i] - com[i] for i in range(3)]
        dd = sum(x * x for x in d)
        for a in range(3):
            for b in range(3):
                Itot[a][b] += Iw[a][b] + m * ((dd if a == b else 0) - d[a] * d[b])
    root = links[root_name]
    for ln, T in members:
        if ln == root_name:
            continue
        for tag in ("visual", "collision"):
            for el in links[ln].findall(tag):
                set_origin(el, matmul(T, origin_T(el)))
                root.append(el)
        robot.remove(links[ln])
    for j in rm_joints:
        robot.remove(j)
    set_inertial(root, M, com, Itot)
    root.set("name", new_name)
    for j in robot.findall("joint"):
        if j.find("child").get("link") == root_name:
            j.find("child").set("link", new_name)
    return M, len(members)


def remove_subtree(robot, root_name):
    """把 root_name 這個 link 和它底下所有東西（連同接上它的關節）整個拿掉"""
    kids = {}
    for j in robot.findall("joint"):
        kids.setdefault(j.find("parent").get("link"), []).append(j)
    links = {l.get("name"): l for l in robot.findall("link")}
    gone, stack = [], [root_name]
    while stack:
        ln = stack.pop()
        gone.append(ln)
        for j in kids.get(ln, []):
            stack.append(j.find("child").get("link"))
            robot.remove(j)
    for j in robot.findall("joint"):
        if j.find("child").get("link") == root_name:
            robot.remove(j)
    m = 0.0
    for ln in gone:
        if ln in links:
            m += float(links[ln].find("inertial/mass").get("value"))
            robot.remove(links[ln])
    return len(gone), m


def copy_robotiq_meshes(rq_root, mesh_dir):
    os.makedirs(mesh_dir, exist_ok=True)
    n = 0
    for f in glob.glob(os.path.join(rq_root, "meshes", "*.STL")):
        dst = os.path.join(mesh_dir, os.path.basename(f))
        if not os.path.exists(dst):
            shutil.copy(f, dst)
            n += 1
    print(f"  Robotiq mesh 複製到 {mesh_dir}（新增 {n} 個）")


def summary(robot, tag):
    mass = sum(float(l.find("inertial/mass").get("value")) for l in robot.findall("link"))
    rev = [j.get("name") for j in robot.findall("joint") if j.get("type") != "fixed" and j.find("mimic") is None]
    mim = [j.get("name") for j in robot.findall("joint") if j.find("mimic") is not None]
    print(f"  {tag}: 總質量 {mass:.2f} kg，link {len(robot.findall('link'))} 個，"
          f"可動關節 {len(rev)} 個" + (f"（另有 mimic {len(mim)} 個）" if mim else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("urdf")
    ap.add_argument("--foot-radius", type=float, default=None, help="腳底圓球半徑 (m)")
    ap.add_argument("--robotiq", type=str, default=None, help="robotiq_arg85_description 資料夾路徑")
    ap.add_argument("--lower", action="store_true", help="另外產生只有下半身的 <名稱>_lower.urdf（Waist_Yaw_Link 以上全拿掉）")
    ap.add_argument("--only", nargs="+", choices=["full", "legs", "lower"], default=None,
                    help="只產生指定的版本，其他版本的檔案不會被覆蓋，例如 --only lower")
    a = ap.parse_args()
    base = os.path.splitext(a.urdf)[0]
    rq = os.path.expanduser(a.robotiq) if a.robotiq else None
    if rq and not os.path.exists(os.path.join(rq, "robots", "robotiq_arg85_description.URDF")):
        raise SystemExit(f"找不到 {rq}/robots/robotiq_arg85_description.URDF")
    if rq:
        copy_robotiq_meshes(rq, os.path.join(os.path.dirname(os.path.abspath(a.urdf)), "..", "meshes"))
    else:
        print("  [注意] 沒有給 --robotiq，夾爪不會接上去")

    tags = a.only if a.only else ["full", "legs"] + (["lower"] if a.lower else [])
    for tag in tags:
        print(f"--- {tag} ---")
        text = open(a.urdf, encoding="utf-8").read()
        text = text[text.find("<"):]
        robot = ET.fromstring(text)
        tree = ET.ElementTree(robot)
        fix_common(robot, a.foot_radius)
        if tag == "lower":
            n, m = remove_subtree(robot, "Waist_Yaw_Link")
            print(f"  lower 版：拿掉 Waist_Yaw_Link 以上 {n} 個 link（{m:.2f} kg），只剩四足")
            add_optical_frames(robot)
        elif rq:
            for side in ("L", "R"):
                mb, mf = attach_robotiq(robot, side, rq)
            print(f"  夾爪：底座 {mb:.3f} kg + 手指 {mf:.3f} kg = {mb + mf:.3f} kg（每支），TCP 在 Mount 前方 {TCP_Z * 1000:.1f} mm")
        if tag == "full":
            add_optical_frames(robot)
        elif tag == "legs":
            lock_upper(robot)
            if rq:
                for side in ("L", "R"):
                    M, n = collapse_subtree(robot, f"{side}_Gripper_Mount_Link", f"{side}_Gripper_Link")
                print(f"  legs 版：每支夾爪 {n} 個 link 合併成 L/R_Gripper_Link（{M:.3f} kg）")
        ET.indent(tree, space="  ")
        out = f"{base}_{tag}.urdf"
        tree.write(out, encoding="utf-8", xml_declaration=True)
        summary(robot, out)


if __name__ == "__main__":
    main()

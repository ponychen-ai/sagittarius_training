<!-- 這是 claude.ai 專案文件「claude/thesis-progress.md」的副本（2026-12-20 晚上）。
     正本在 claude.ai 專案裡，每天早上的進度報告讀的是正本。
     進度請在 claude.ai 的專案對話裡說「記錄進度：……」更新正本，再請 Claude 同步這份副本。 -->

# 碩論進度追蹤：人馬型機器人 Sagittarius 負載自適應步態

最後更新：2026-12-20（台北時間）
預定口試：2028-06（假設，待確認）

## 論文主題（一句話）
同一個 RL 步態策略、不需負載感測輸入，在「夾取 → 轉身放到背上 → 背著會滑動的物體走障礙賽道 → 取回交付」整個任務中，面對負載位置與質量的連續變化仍維持穩定。夾取、放置、導航只是讓負載變化自然發生的手段，用最簡單可靠的方法做。

## 完成比例計算方式
總完成比例 = Σ（里程碑權重 × 該里程碑完成度）。各里程碑權重合計 100。

| 代號 | 里程碑 | 權重 | 預定期間 | 狀態 | 完成度 |
|---|---|---|---|---|---|
| M1 | Sagittarius 下半身基本步態（左右對稱重訓、MuJoCo sim-to-sim、部署架構） | 10 | ~2027-01 | 進行中 | 70% |
| M2 | 模擬負載敏感度測試、決定負載規格與賽道規格、手臂負載分析 | 5 | 2026-12 ~ 2027-01 | 進行中 | 30% |
| M3 | 核心方法：背上動態滑動負載 + 站立時上半身擾動，模擬實驗與 baseline 比較 | 20 | 2027-02 ~ 04 | 未開始 | 0% |
| M4 | 實機：吊架測試 → 平地 → 手動放負載背著走；量摩擦係數、裝荷重元/物體 IMU | 15 | 2027-03 ~ 05 | 未開始 | 0% |
| M5 | 輕量化視覺（幾何高度點）訓練與整合，實機逐一測試地形 | 10 | 2027-05 ~ 07 | 未開始 | 0% |
| M6 | 夾取/放置等級一（AprilTag + IK + 預設路徑點）、ArUco 路徑追蹤、FSM 整合 | 10 | 2027-07 ~ 09 | 未開始 | 0% |
| M7 | 完整情境實驗與數據收集 | 10 | 2027-10 ~ 12 | 未開始 | 0% |
| M8 | 投稿論文（IROS / RA-L 等，截止日以當年公告為準） | 5 | 2027-10 ~ 2028-03 | 未開始 | 0% |
| M9 | 碩士論文撰寫與口試 | 15 | 2028-01 ~ 06 | 未開始 | 0% |

目前估計總完成比例：約 9%（M1 7 + M2 1.5）

關鍵原則：2027-05 前要有「實機背負載行走」成果，論文主體就成立；夾取、放置、視覺延遲不影響主體。

## 近期待辦（依優先順序）
1. 文獻搜尋：(a) 更好的負載搬運／負載自適應步態學習方法（已收錄 4 篇，見下方文獻紀錄）；(b) 輕量化視覺納入步態控制器的方法
2. 實機站立：策略階段改用訓練值 Kp 100 / Kd 3；STAND 目標姿勢改用模擬中策略零命令下的平均目標角度（或站立用高 Kp 再平滑降回訓練值）；用體重計量實機前後重量分布並和 URDF 比較；確認 C++ 的 Kp 單位換算
3. Isaac Lab 負載敏感度測試：背上負載 1/3/5/7 kg、位置與摩擦係數變化，找 baseline 開始失效的門檻
4. 完成左右對稱重訓與 MuJoCo 驗證（M1）
5. MuJoCo 加入「固定機身吊起」模式，供實機吊架測試對照關節軌跡
6. 用完整 mesh 在模擬中驗證腰轉 180° 放置動作有無碰撞

## 已確定的設計數據
- 整機含夾爪 58 kg；估計重心在機身中心往前約 6 cm，前腳約承擔 60% 體重
- 步態訓練用腿部 PD：Kp 100、Kd 3（ImplicitActuatorCfg，armature 0.0577）；實機策略階段必須一致
- 手臂靜態負載上限（URDF effort 視為峰值，SF 0.6 / 0.7）：
  - 前方水平伸直：左 4.2 / 5.3 kg，右 4.1 / 5.2 kg，右加 FT 300-S 3.6 / 4.6 kg（瓶頸：肩 pitch）
  - 抱持姿勢（q=0）：約 5.0 / 6.1 kg，右加 FT 4.3 / 5.2 kg（瓶頸：肘 pitch）
  - 腰轉 180° 放入背上籃子：約 10 / 12 kg 以上，扭矩不是問題，籃子後緣也搆得到
- 建議負載：單手 2–3 kg 以內；雙手箱子 6–7 kg 以內；Robotiq 2F-85 額定約 5 kg
- 指標：通過率、跌倒、機身姿態誤差、速度追蹤誤差、物體撞護欄次數、物體相對籃子位移
- 賽道用一般課程學習訓練（參數涵蓋並略超過賽道規格），賽道只做評估；MuJoCo 是驗證工具不是訓練工具

## 文獻與方法紀錄

### A. 負載搬運／負載自適應步態

| 論文 | 出處 | 方法重點 | 和我的論文的關係 |
|---|---|---|---|
| **MULE** | V. K. Kurva, S. Kolathaya, "MULE: Multi-terrain and Unknown Load Adaptation for Effective Quadrupedal Locomotion," IEEE RA-L, vol. 11, no. 1, 2026（arXiv:2505.00488） | 在基礎步態策略上加一個負載適應的殘差策略（additive residual），只用本體感測適應未知負載與多種地形；PAMORT 把它歸在「處理容器內動態負載」的研究 | 殘差式負載適應的代表；背負模式（Phase 2a）的參考架構，也是 baseline 候選 |
| **Beyond Robustness** | L. Chang, Y. Nai, H. Chen, L. Yang, "Beyond Robustness: Learning Unknown Dynamic Load Adaptation for Quadruped Locomotion on Rough Terrain," ICRA 2025, pp. 10282–10288, doi: 10.1109/ICRA55743.2025.11128639 | 負載特性建模（load characteristics modeling）；teacher–student 兩階段 + 非對稱 actor-critic，學生只用本體感測推估負載特性並穩定動態負載；比較 NLW（無負載特權）、LW（負載特權）、Oracle；MuJoCo 測平地、樓梯、粗糙地、斜坡，並有 7 kg、μ = 0.02 滑盒的站立測試 | 最接近我的題目（會滑的動態負載）；主要比較對象；NLW / LW / Oracle 的比較方式可直接借用 |
| **PAMORT** | N. Namura, M. Hiromoto, K. Uemura, H. Sasaki, K. Suzuki, "Transporting Unsecured Stacked Payloads with a Quadrupedal Robot via Multi-Objective Reinforcement Learning," arXiv:2610.05819, 2026 | 以 TAR 為基礎；多目標 RL，策略以「移動 vs 負載穩定」偏好向量為條件，再訓練 weight adjuster 用本體感測線上調整偏好；preference-aware 地形課程；負載是放在無邊框平板上的未固定堆疊箱；Go2 實機 8 項任務平均成功率 0.850（baseline 0.675），斜坡 38% / 44%、台階 16 / 20 cm | 「速度追蹤 vs 負載穩定」取捨的處理方式；平面加速度懲罰、負載位移指標可借用；未固定負載和我的情境最像 |
| **Feeling Through the Load** | S. A. Mehta, M. Mishra, P. KrisshnaKumar, S. Scherer, K. Niinuma, "Feeling Through the Load: Compliant Quadruped Locomotion under Payload Interactions," arXiv:2610.08637, 2026 | 力感知的柔順負載搬運策略（虛擬質量-彈簧-阻尼參考）+ 因果力估測器（estimator-in-the-loop 資料聚合與微調），只用機上量測推估施加在未固定負載上的外力；人推負載可以引導路徑 | 交付給人、人機互動那一段的參考；從本體感測估測外力的做法 |

#### A-2. 2026-12-21 網路搜尋補充（2025 年以後；只看過摘要／專案頁，數字引用前要讀原文確認）

**學習式（RL）**

| 論文 | 出處 | 方法重點 | 和我的論文的關係 |
|---|---|---|---|
| **RINA** | O. Youngquist, H. Zhang, "Rapid Introspective Neural Adaptation," ICRA 2025, pp. 15972–15979（hcrlab.gitlab.io/project/rina） | 用「預期 vs 實際關節力矩」的差，配上固定的學習基底函數做殘差動力學線上適應，處理訓練沒看過的負載，不用重訓 | 超出訓練範圍負載（OOD）的處理方式；可當「負載超過 7 kg」時的討論對照 |
| **LocoTouch** | C. Lin et al., CoRL 2025（PMLR v305；arXiv:2505.23175） | 整個背部貼高密度觸覺陣列；teacher（物體特權狀態）→ student（模擬觸覺）蒸餾，零樣本上實機；運送未固定圓柱物、抗推 | 和我「不用負載感測」相反，可當「有感測器上限」的對照組；背部未固定物體的獎勵設計可參考 |
| **Proprioceptive Force Estimation** | arXiv:2609.34222, 2026 | 從本體感測歷史估測三軸負載力（N）；Go1 背 8.5 kg（超過訓練上限 70 N）；同一介面也做牽繩引導 | 顯式「負載力」估測，可考慮加進 ALARM 顯式部分做消融實驗 |
| **LOADNav** | "Load-Aware Quadruped Navigation with Online Contact-based Geometry Estimation," arXiv:2610.14596, 2026 | 先用負載幾何當特權訓練導航策略，再用模仿學習訓練幾何預測器（只用本體感測） | 背上載物後機身「變大」的導航問題；M6 導航那段的參考 |
| **SOMA** | "Stack-of-Objects Manipulation using a Quadruped Robot," arXiv:2610.20968, 2026 | 階層式 RL 全身操作疊放物體，上層物體可自由滑動，目標是不滑不倒 | 「上面的東西會滑」的獎勵／觀測設計 |
| **SteadyTray**（人形） | A. Huang et al., arXiv:2603.10306, 2026（UCSD） | ReST-RL：先訓練端盤行走策略，凍結後加殘差模組穩定盤上物體（裝水的杯子） | 「凍結基礎策略 + 殘差」和 MULE 同一路線；人形版本參考 |

**模型式（MPC／自適應控制）**

| 論文 | 出處 | 方法重點 | 和我的論文的關係 |
|---|---|---|---|
| **OPI-PINNPC** | arXiv:2503.06995, 2025 | 線上辨識負載質量／姿態 + physics-informed NN + NMPC；Kirin 機器人 25–100 kg 負載，追蹤精度約提升 35% | 重負載、模型式 baseline 的代表 |
| **Adaptive MPC via Online Learning** | arXiv:2510.15626, 2025 | MPC + 隨機傅立葉特徵、最小平方法線上學殘差動力學；Gazebo / MuJoCo 模擬 | 模型式「線上學負載」做法，討論章節用 |
| **Indirect Adaptive MPC** | "Predictive Control with Indirect Adaptive Laws for Payload Transportation by Quadrupedal Robots," arXiv:2603.08831, 2026 | 梯度下降自適應律估測降階模型的未知參數，餵給帶凸穩定條件的 MPC | 模型式 baseline 候選（若需要一個非 RL 比較對象） |
| **ZiMPedance** | arXiv:2606.18883, 2026（IIT） | 把被動彈簧-阻尼負載介面的動力學加進 ZMP，嵌入 SRBD-MPC；實機 2 kg 抗拉放擾動 | 「負載和機身之間有彈性／滑動」對 ZMP 穩定裕度的影響，可用來解釋滑動負載 |
| **Gait-Dependent Effects (Passive Mechanism)** | G. B. Dessy, C. Semini, V. Barasuol, arXiv:2609.11059, 2026（IIT） | 模擬比較被動手臂不同剛性／阻尼下，crawl / trot 步態的 ZMP 裕度地圖（0–5 kg） | 「步態 × 負載阻抗」交互作用的分析方式，可借來分析籃子內物體滑動 |

找不到原文的：Active Dynamic Load Adaptation（2026-12-21 搜尋無結果，以專案檔案為準）。專案檔案中已有、尚未整理：SplitAdapter（arXiv:2606.03297）；ACQL（arXiv:2107.12482，2021，早於範圍）。

### B. 輕量化視覺納入步態控制器（2024 年以後）

**和負載直接相關（最重要）**

| 論文 | 出處 | 方法重點 | 和我的論文的關係 |
|---|---|---|---|
| **LOAD** | K. Ren, Z. Zhu, X. Xiong, "LOAD: Locomotion with Online Awareness of Dynamics for Precision Footholds," arXiv:2610.17930, 2026 | 感知步態 + 「隱式動力學特徵」+「顯式慣性估測」，在未知負載下走窄梁；兩者合併接近特權策略 | **幾乎就是「負載自適應 + 視覺」的結合**，而且隱式+顯式的結構和我的 ALARM 一樣；必讀 |
| **DreamWaQ++** | KAIST/MIT, arXiv:2409.19709, 2024（據二手資料登於 IEEE T-RO 2026，待確認） | 原始 3D 點雲 → PointNet 式編碼器（含信心過濾）+ 本體感測歷史，MLP-Mixer 融合；單階段訓練；新聞稿提到可背負載跨障礙 | 稀疏點輸入 + 單階段訓練；有背負載跨障礙的展示 |

**輕量化感知步態（四足）**

| 論文 | 出處 | 方法重點 | 和我的論文的關係 |
|---|---|---|---|
| **PIE** | S. Luo et al., IEEE RA-L 2024（arXiv:2408.13740） | 單階段端到端；「隱式（本體）+ 顯式（深度）」雙層估測；CNN 處理時序深度 + MLP；低成本 Lite3 實機 | 隱式+顯式估測和 ALARM 架構最好接；單階段不用蒸餾 |
| **AME** | J. He, C. Zhang, …, M. Hutter, Science Robotics（doi:10.1126/scirobotics.adv3604；arXiv:2506.09588, 2025） | CNN 編碼高度圖 + 多頭注意力用本體感測「挑選」地形點，挑出的點自然對應未來落腳點；ANYmal-D 與 GR-1 | 可用來決定我那 20–30 個稀疏高度點要放哪裡 |
| **AME-2** | C. Zhang, V. Klemm, F. Yang, M. Hutter, arXiv:2601.08485, 2026 | AME + 學習式 elevation mapping（深度 → 帶不確定度的局部高度） | 深度 → 高度圖的輕量替代方案 |
| **Resource-Constrained Quadrupeds** | D. Plozza et al.（ETH PBL）, arXiv:2505.12537, 2025；程式碼 github.com/ETH-PBL/elmap-rl-controller | 小型四足、有限算力；stereo + ToF 做 elevation map，不需 VIO；狀態估測器和策略一起訓練，估測器輸出也當建圖里程計 | 和 Orin NX 算力限制最接近；有開源 |
| **WMP** | H. Lai et al., arXiv:2409.16784, 2024 | 在模擬中訓練 world model 用過去影像預測未來感知，策略吃 world model 的抽象表示；A1 實機 | 想用深度圖而非高度點時的替代路線 |
| **SoloParkour** | E. Chane-Sane et al., CoRL 2024（arXiv:2409.13678） | 先訓練無視覺特權策略，用它的經驗暖啟動 off-policy RL 學深度輸入；constrained RL（CaT）；輕型 Solo-12 | 「先特權、再視覺」省模擬算力的方法 |
| **REAL** | arXiv:2603.17653, 2026 | teacher–student，學生用前方 D435i 深度取代特權地形；全部在 Jetson 上推論；Go2 | 相機型號、算力配置和我幾乎一樣 |

**輕量化感知步態（人形／雙足）**

| 論文 | 出處 | 方法重點 | 和我的論文的關係 |
|---|---|---|---|
| **Gait-Adaptive Perceptive Humanoid** | H. Song et al., arXiv:2512.07464, 2025 | 機身下方朝下深度相機 + 小型 U-Net，每幀 50 Hz 重建腳下高度圖；策略同時輸出步頻 | 最「輕」的設計；朝下相機和我下傾 45° 的 D435i 類似 |
| **DPL** | arXiv:2510.07152, 2025 | 只用深度：Transformer 由深度 + 本體歷史預測前方 1 m × 1 m、5 cm 解析度高度圖，再給策略 | 深度 → 高度圖的學習式投影 |
| **Hiking in the Wild** | arXiv:2601.07718, 2026 | 人形端到端深度 parkour，50 Hz 跑在 Jetson Orin NX 上 | 證明 Orin NX 跑得動深度策略 |
| **RPL** | arXiv:2602.03002, 2026 | 高度圖地形專家 → 蒸餾成吃多視角深度的 transformer 統一策略；G1 | 多專家蒸餾的做法（較重） |

## 方法構想：視覺 × 負載自適應（2026-12-21 整理，待討論）
- 最直接的模板是 **LOAD**：感知 + 隱式動力學 latent + 顯式慣性估測，剛好對應 ALARM 的「32 維隱式 latent + 顯式特權」結構。
- 稀疏高度點的位置可參考 **AME** 的注意力選點，或 Gait-Adaptive 的「只看腳下附近」。
- 高度點要用 IMU 姿態投影；背負載時機身會前傾／下沉，投影要用實際姿態而非名目姿態（可對照 PIE 的顯式估測）。

## LOAD 精讀筆記（arXiv:2610.17930v1，2026-10-13；2026-12-21 讀 HTML 版）
作者：Kunzhao Ren、Xiaobin Xiong（Shanghai Innovation Institute）、Zhishuo Zhu（UW-Madison）。發表場合與程式碼：沒寫。平台：Unitree Go2 + 機身上固定購物籃（0.76 kg）。

### 架構
策略輸入 = 本體感測（角速度、投影重力、關節位置偏差、關節速度、上一步動作）+ 步態相位 sin/cos（週期 0.6 s）+ 速度命令 + **顯式慣性估測 θ̂（10 維）** + **隱式動力學特徵 z_Dyn（6 維）** + 地形特徵 z_Ter。輸出 12 個關節目標角，用 PD 追蹤。
- **隱式分支**：GRU（hidden 64）→ MLP → 6 維，由 PPO 的梯度直接訓練。
- **顯式分支**：另一個獨立的 GRU（hidden 64，不和隱式分支共享）→ MLP → 10 維。目標是「機身 + 籃子 + 負載」相對名目機身的慣性參數差，用 log-Cholesky 參數化（½·log m、3 個對角、3 個非對角、3 維質心）。損失是正規化後的 MSE，和 PPO 一起訓練；**送進 actor 前先 detach**。兩個分支都**不吃視覺**。
- **Teacher 地形**：0.80 × 0.40 m 的高度圖，中心在機身前方 0.12 m，21 × 21 = 441 點（縱向間距 4 cm、橫向 2 cm），加 ±0.10 m 雜訊，用 MLP 編碼。
- **Student 地形**：前方深度圖 424 × 240（截在 0.3–3.0 m），CNN + GRU 地形記憶。用 DAgger 蒸餾（執行 teacher 動作的機率從 1 線性降到 0）。**蒸餾時凍結兩個動力學分支**；論文說一起更新會讓蒸餾失敗。
- 非對稱 critic：拿得到真值慣性參數、高度圖、線速度、腳高、接觸力等。

### 訓練設定
- 負載：每包 1 kg、共 0–8 包（0–8 kg）的沙包，在 2 × 3 × 6 的格子裡隨機堆疊。質心與慣量由堆疊結果算出，不另外隨機。**每個 episode 重置時才換，走的過程中不會變，也不會滑動。**
- 窄梁課程：15 個寬度等級，3.20 m → 0.50 → 0.20 → 每級 −1 cm 一路到 0.08 m；成功就升級，失敗或超時就降級。
- 命令：前進 0.5–0.7 m/s，不給側移和轉向；5% 的 episode 是站立。步態用固定相位（duty factor 0.8，接近 crawl）。
- 獎勵（Δt = 0.02 s）：線速度／角速度追蹤各 1、步態接觸一致 0.5、支撐寬度姿勢 1、**質心角動量 −0.025**、機身角速度 −0.05、抬腳高度 −1（目標 0.10 m）、腳滑 −0.25、失敗 −200 等。
- 另外加了 action-bound 正則化（|μ| > 3 的部分平方懲罰，權重 1e-3）。

### 結果
- Teacher（8 kg、8 cm 梁）：Baseline 41.7%、Explicit 62.0%、Explicit-GT 78.6%、Implicit 91.7%、LOAD 95.3%。10 kg（超出訓練範圍）：LOAD 69.8%、Implicit 57.8%。
- Student：8 kg、10 cm 梁時 LOAD 約 90%、Implicit 70%、**Explicit 12%**；6 kg、8 cm 梁時 LOAD 63%、Implicit 23%。12 kg 時 LOAD 每種寬度都低於 50%。
- 估測品質：**左右方向的質心偏移收斂很快且準**；質量和慣量會持續偏高，負載越重誤差越大。
- 實機：15 cm 梁單側 9 kg、10 cm 梁單側 6 kg、15 cm 梁平均分布 11 kg（Implicit 在 10 cm 梁只能 0 kg）。

### 用小學生的話說
它讓機器狗同時有兩種「感覺」：一種是說不出來的「手感」（隱式 6 維），另一種是會報數字的「我大概背了幾公斤、重心偏左多少」（顯式 10 維）。只有手感的話學得快；只會報數字的話，一換成真的相機就不行了（12%）；兩個一起用最好。

### 對我的論文的意義
**可以直接借用的：**
1. 「隱式 + 顯式」的消融表（Baseline / Explicit / Explicit-GT / Implicit / 兩者合併 / 合併-GT）幾乎可以照抄，用來證明 ALARM 每一部分都有用。
2. 在 ALARM 顯式部分（目前是 base_lin_vel + base_pos_z）**加上負載質心估測**，至少加左右和前後的質心偏移，因為這幾項在 LOAD 裡最容易估準。質量和慣量估不準，可以不估。
3. 估測器輸出送進 actor 前先 detach；視覺蒸餾時凍結負載相關的 encoder。這兩點和 ALARM 的 β 交接要一起想清楚。
4. 用質心角動量懲罰（−0.025）抑制擺動，對上半身會動的人馬型可能特別有用。

**我和 LOAD 不一樣、可以當貢獻的地方（重要）：**
1. **負載會滑動**：LOAD 的沙包是靜止堆疊的，我的物體會在籃子裡滑。
2. **走的過程中負載會改變**：LOAD 明確把這點列為未來工作，我的「夾取 → 放上背 → 走」正好就是這種情況。
3. **上半身本身會動**（腰轉 180°、手臂伸出），重心變化的來源不只有負載。
4. **輕量化視覺**：LOAD 的 student 用整張 424 × 240 深度圖配 CNN + GRU；我用 20–30 個稀疏高度點，算力小很多。可以比較「稀疏點 vs 整張深度圖」在負載下的表現。
5. 負載占體重的比例：Go2 約 15 kg 背 8 kg（約 50%），我 58 kg 背 ≤ 7 kg（約 12%）；比例較小，但重心原本就偏前（前腳承擔約 60%），要在論文裡說明這個差異。

**要注意的：**
- LOAD 的情境是窄梁、只往前走、固定步態相位；我的賽道是一般障礙，命令也比較多樣，結果不能直接比數字。
- 它的 teacher 高度圖有 441 點，我只打算用 20–30 點；點數少的時候窄梁類地形可能不夠，賽道設計要考慮。
- 待確認：第 IV-D 節「6 kg、8 cm 梁」的 Explicit 數字在讀取時被截斷（大概是 2%），引用前要看 PDF。

## 進度紀錄（新的寫在最上面；日期為台北時間）
- 2026-12-21：網路文獻搜尋。負載類補 11 篇（2025 後，RL 6 篇、模型式 5 篇）；輕量視覺步態類收錄 13 篇（2024 後，含與負載直接結合的 LOAD）。都只看過摘要／專案頁，引用數字前要讀原文。
- 2026-12-20（晚上）：文獻紀錄建立，負載搬運類已收錄 MULE、Beyond Robustness、PAMORT、Feeling Through the Load。之後引用的論文與方法都要寫進這份文件與 CLAUDE.md。
- 2026-12-20（下午）：實機初步站立測試，腿部全用 Kp 150 / Kd 4，前腳 pitch 明顯下沉；查到訓練用的是 Kp 100 / Kd 3，確認問題在站立階段與訓練參數不一致。建立給 Claude Code 用的 CLAUDE.md 與 PROGRESS.md。
- 2026-12-20：完成碩論整體規劃（任務情境、負載規格建議、時程 M1–M9）；用 URDF 完成手臂負載分析；決定賽道只做評估不做訓練。明天起開始文獻搜尋（負載搬運學習方法、輕量化視覺步態）。
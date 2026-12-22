<!-- 這是 claude.ai 專案文件「claude/literature.md」的副本（2026-12-22）。
     2026-12-22 起文獻紀錄從 PROGRESS.md 拆出來放在這裡。新的論文與方法都要補進來。 -->

# 文獻與方法紀錄（Sagittarius 負載自適應步態）

標記說明：
- **【精讀】**：讀過 PDF 原文，數字可以引用。
- **【摘要】**：只看過摘要或專案頁，引用數字前要讀原文確認。

---

## A. 負載搬運／負載自適應步態

### A-1. 精讀過的

| 論文 | 出處 | 方法重點 | 和我的論文的關係 |
|---|---|---|---|
| **MULE**【精讀】 | V. K. Kurva, S. Kolathaya, "MULE: Multi-terrain and Unknown Load Adaptation for Effective Quadrupedal Locomotion," IEEE RA-L, vol. 11, no. 1, 2026（arXiv:2505.00488） | 在基礎步態策略上加一個負載適應的殘差策略（additive residual），只用本體感測適應未知負載與多種地形。PAMORT 把它歸在「處理容器內動態負載」的研究 | 殘差式負載適應的代表；baseline 候選 |
| **Beyond Robustness**【精讀】 | L. Chang, Y. Nai, H. Chen, L. Yang, "Beyond Robustness: Learning Unknown Dynamic Load Adaptation for Quadruped Locomotion on Rough Terrain," ICRA 2025, pp. 10282–10288, doi: 10.1109/ICRA55743.2025.11128639 | 負載特性建模（load characteristics）= 負載位置、速度（機身座標）、質量、摩擦係數。teacher–student + 同時訓練的負載估測器，最後用 PPO 微調學生。獎勵含負載線速度項。比較 NLW（無負載特權）、LW（負載特權）、Oracle；MuJoCo 測平地、樓梯、粗糙地、斜坡；站立測試用 7 kg、μ = 0.02 的滑盒 | 最接近我的題目（會滑的動態負載），主要比較對象；NLW / LW / Oracle 的比較方式可以直接借用。我的估測向量只取它的「位置 + 質量」，速度與摩擦只給 critic（理由見 PROGRESS.md 方法架構） |
| **PAMORT**【精讀】 | N. Namura, M. Hiromoto, K. Uemura, H. Sasaki, K. Suzuki, "Transporting Unsecured Stacked Payloads with a Quadrupedal Robot via Multi-Objective Reinforcement Learning," arXiv:2610.05819, 2026 | 以 TAR 為基礎的多目標 RL：策略以「移動 vs 負載穩定」偏好向量為條件，再訓練 weight adjuster 用本體感測線上調整偏好；preference-aware 地形課程。負載是無邊框平板上未固定的堆疊箱。Go2 實機 8 項任務平均成功率 0.850（baseline 0.675），斜坡 38% / 44%、台階 16 / 20 cm | 「速度追蹤 vs 負載穩定」取捨的處理方式；平面加速度懲罰、負載位移指標可以借用 |
| **Feeling Through the Load**【精讀】 | S. A. Mehta, M. Mishra, P. KrisshnaKumar, S. Scherer, K. Niinuma, "Feeling Through the Load: Compliant Quadruped Locomotion under Payload Interactions," arXiv:2610.08637, 2026 | 力感知的柔順負載搬運策略（虛擬質量-彈簧-阻尼參考）+ 因果外力估測器（estimator-in-the-loop 資料聚合與微調），只用機上量測推估施加在未固定負載上的外力；人推負載可以引導路徑 | 交付給人那一段的參考 |
| **Proprioceptive Force Estimation**【精讀】 | R. Wang, X. Yang, A. Tuerxun, Y. Mo, "Proprioceptive Force Estimation for Quadruped Locomotion and Human-Robot Interaction," arXiv:2609.34222, 2026 | 見下方 A-3 分析 | 「用外力代替負載」的建模很省事；交給人時可以用力估測判斷人已經拉住。但不適合背上滑動負載（只有力、沒有力矩） |
| **LOAD**【精讀】 | K. Ren, Z. Zhu, X. Xiong, "LOAD: Locomotion with Online Awareness of Dynamics for Precision Footholds," arXiv:2610.17930, 2026 | 見下方 C 節精讀筆記 | **我的方法的主要模板**：顯式 + 隱式並用、顯式分支 detach |
| **FLAP**【精讀】 | O. Youngquist, H. Zhang, ICRA 2026（和 RINA 同一組作者） | **不是 RL**。模型式全身控制（WBIC）+ physics-informed NN 前向模型預測下一步關節狀態 + 自適應律 Δτ = Kc(q_ex − q̂_{t+1})，用「預期 vs 實際」的差直接補償力矩。模擬中負載用「依質量縮放的隨機力矩」代替（0–10 kg）；實機：Go1 背 5 L 水、戶外，運算用 Jetson Orin Nano | 模型式「線上補償未知負載」的代表；討論章節用。LOAD 有引用它 |
| **Rapid Embodiment Adaptation (REA)**【精讀】 | arXiv:2608.01506, 2026 | 基礎策略（URMA 架構）在 Isaac Lab 用 PPO 訓練，輸入真值「本體參數」（機身質量偏移 −3～+7 kg、關節極限等），訓練完凍結。另外用 147M 步資料**離線監督**訓練一個適應模組（每個關節一個 LSTM + Transformer）去估這些參數，約 0.4 s 內辨識出變化。實機：Go2 背 1–2 個 2.5 kg 電池包、平地、沒有箱子；只建模質量，沒有質心 | 「凍結策略 + 另外訓練估測器」的做法；只估質量的限制正好說明為什麼我要估位置。LOAD 有引用它 |

### A-2. 只看過摘要的（2025 年以後）

**學習式（RL）**

| 論文 | 出處 | 方法重點 | 和我的論文的關係 |
|---|---|---|---|
| **RINA**【摘要】 | O. Youngquist, H. Zhang, "Rapid Introspective Neural Adaptation," ICRA 2025, pp. 15972–15979（hcrlab.gitlab.io/project/rina） | 用「預期 vs 實際關節力矩」的差，配上固定的學習基底函數做殘差動力學線上適應，處理訓練沒看過的負載 | FLAP 的前身；超出訓練範圍負載的討論對照 |
| **LocoTouch**【摘要】 | C. Lin et al., CoRL 2025（PMLR v305；arXiv:2505.23175） | 整個背部貼高密度觸覺陣列；teacher（物體特權狀態）→ student（模擬觸覺）蒸餾；運送未固定圓柱物 | 「有感測器」的上限對照組；背部未固定物體的獎勵設計可參考 |
| **LOADNav**【摘要】 | "Load-Aware Quadruped Navigation with Online Contact-based Geometry Estimation," arXiv:2610.14596, 2026 | 先用負載幾何當特權訓練導航策略，再用模仿學習訓練幾何預測器（只用本體感測） | 背上載物後機身「變大」的導航問題；M6 參考 |
| **SOMA**【摘要】 | "Stack-of-Objects Manipulation using a Quadruped Robot," arXiv:2610.20968, 2026 | 階層式 RL 全身操作疊放物體，上層物體可自由滑動 | 「上面的東西會滑」的獎勵／觀測設計 |
| **SteadyTray**（人形）【摘要】 | A. Huang et al., arXiv:2603.10306, 2026（UCSD） | 先訓練端盤行走策略，凍結後加殘差模組穩定盤上物體 | 「凍結基礎策略 + 殘差」和 MULE 同一路線 |

**模型式（MPC／自適應控制）**

| 論文 | 出處 | 方法重點 | 和我的論文的關係 |
|---|---|---|---|
| **OPI-PINNPC**【摘要】 | arXiv:2503.06995, 2025 | 線上辨識負載質量／姿態 + physics-informed NN + NMPC；Kirin 25–100 kg 負載 | 重負載、模型式 baseline 的代表 |
| **Adaptive MPC via Online Learning**【摘要】 | arXiv:2510.15626, 2025 | MPC + 隨機傅立葉特徵、最小平方法線上學殘差動力學 | 討論章節用 |
| **Indirect Adaptive MPC**【摘要】 | "Predictive Control with Indirect Adaptive Laws for Payload Transportation by Quadrupedal Robots," arXiv:2603.08831, 2026 | 梯度下降自適應律估測降階模型參數，餵給帶凸穩定條件的 MPC | 非 RL 比較對象候選 |
| **ZiMPedance**【摘要】 | arXiv:2606.18883, 2026（IIT） | 把被動彈簧-阻尼負載介面的動力學加進 ZMP，嵌入 SRBD-MPC | 用來解釋滑動負載對 ZMP 裕度的影響 |
| **Gait-Dependent Effects (Passive Mechanism)**【摘要】 | G. B. Dessy, C. Semini, V. Barasuol, arXiv:2609.11059, 2026（IIT） | 模擬比較被動手臂不同剛性／阻尼下，crawl / trot 的 ZMP 裕度（0–5 kg） | 「步態 × 負載阻抗」的分析方式 |

**專案檔案中已有、尚未整理**：Active Dynamic Load Adaptation for Quadruped Locomotion on Complex Terrain；SplitAdapter（arXiv:2606.03297，人形搬箱，凍結策略 + 分解式適應模組 FiLM）；ACQL（arXiv:2107.12482，Kirin 模型式自適應控制，20–75 kg，2021）。

### A-3. Proprioceptive Force Estimation 分析【精讀】
- **負載模型**：把負載當成作用在機身上的**三軸外力**（N），**沒有力矩**。模擬中用隨機方向 0–70 N 的持續外力代替，**沒有真的加負載質量**。
- **估測器**：MLP 吃 10 步本體歷史，輸出速度、三軸力和 10 維 latent；和 PPO 一起訓練（監督損失權重 c = 3），策略吃的是估測值。
- **精度**：沒有外力時估測仍有約 1.5–2 N 誤差，所以牽繩引導用了 10 N 死區。
- **訓練**：只有平地；2000 iterations，4090 約 1 小時。沒有負載專用獎勵；機身高度 −50、腳位置 −10、姿態 −5。
- **實機**：Go1，5 kg 啞鈴靜止估測；8.5 kg（約機身 70%）負載**固定在機身下方**行走，只測平地；沒有載物盒、沒有堆疊。
- **對我的意義**：背上負載的主要影響是質心偏移（= 力矩），只估力的模型表達不了；而且負載在機身下方、沒有滑動。可以借用的是「估測器和 PPO 一起訓練」與交付時的力估測。

### A-4. 引用關係（寫 related work 時要注意）
- LOAD 引用了 RMA、concurrent training（Ji et al.）、REA [20]、FLAP [21]。
- LOAD **沒有**引用 Beyond Robustness、MULE、PAMORT。所以「動態／會滑的負載」這條線和「慣性估測」這條線，要在我的論文裡自己接起來，這也是我的定位：LOAD 的架構 + Beyond Robustness 的動態負載情境。

---

## B. 輕量化視覺納入步態控制器

### B-1. 精讀過的

| 論文 | 出處 | 視覺怎麼用 | 是否輕量 | 訓練步驟 | 和我的論文的關係 |
|---|---|---|---|---|---|
| **LOAD（視覺部分）**【精讀】 | 同 A-1 | student：前方深度 424×240 → CNN → GRU 地形記憶（補回已離開視野的腳下地形）；teacher：21×21 高度圖（0.8×0.4 m） | 中等：單相機、無建圖，但吃整張深度圖；沒寫運算平台 | 2 步：teacher（高度圖 + 動態模組，PPO）→ student（DAgger 蒸餾） | 相機配置和我的下半身前方 D435i 最像；GRU 記住腳下地形可以直接用 |
| **Gait-Adaptive Perceptive Humanoid (S-TS)**【精讀】 | H. Song et al. (LimX), "Gait-Adaptive Perceptive Humanoid Locomotion with Real-Time Under-Base Terrain Reconstruction," arXiv:2512.07464, 2025 | 機身下方**朝正下方**的 D435i → 單張深度轉點雲、投影成原始高度圖 → 小型 U-Net 補洞（約 11 ms）→ 1.2 × 0.8 m、5 cm 解析度共 25 × 17 = 425 點，50 Hz；不需里程計與時序記憶；策略同時輸出步頻 | **是**：Jetson Orin NX + D435i | 策略 1 步（single-stage successive teacher–student：switch gate 逐步把環境從 teacher 交給 student）；U-Net 另外監督式訓練 | 硬體和我一樣，單幀 + 單階段的輕量做法值得參考。**但相機配置不同**：它看得到腳下，我的相機朝前下 45°，看不到腳下，所以需要記憶（GRU） |
| **No More Blind Spots**【精讀】 | M. S. Gadde, P. Dugar, A. Malik, A. Fern, "No More Blind Spots: Learning Vision-Based Omnidirectional Bipedal Locomotion for Challenging Terrain," arXiv:2508.11929, 2026 | 4 台 D455 全方位深度 → 獨立 Jetson Orin Nano 上的 ResNet（90 Hz）→ UDP 傳給策略；視覺策略在**凍結的盲走策略**上輸出殘差動作；LSTM | 不輕（4 相機 + 專用 Jetson），延遲 < 20 ms | 3 步：盲走策略 → teacher（用高度圖 RL、從盲走初始化，**不用渲染**）→ student（深度影像監督模仿，快約 10 倍） | 「盲走 + 視覺殘差」和「teacher 用高度圖省渲染」可以借用 |
| **AME-2**【精讀】 | C. Zhang, V. Klemm, F. Yang, M. Hutter, "AME-2: Agile and Generalized Legged Locomotion via Attention-Based Neural Map Encoding," arXiv:2601.08485, 2026 | 深度點雲 → 輕量網路預測局部高程與不確定度 → LiDAR-慣性里程計融合成地圖 → 前方 36×14（8 cm）高程圖 → 注意力地圖編碼器 → 策略 | 部署輕（i7 CPU 約 2 ms），但要里程計與建圖；訓練很重（ANYmal-D 約 60 GPU-days） | 3 步：建圖網路 → teacher → student（PPO + 動作蒸餾 + 表徵損失） | 太重，不直接用；注意力編碼器與不確定度的概念可參考 |

### B-2. 只看過摘要的（2024 年以後）

| 論文 | 出處 | 方法重點 | 和我的論文的關係 |
|---|---|---|---|
| **DreamWaQ++**【摘要】 | KAIST/MIT, arXiv:2409.19709, 2024 | 原始 3D 點雲 → PointNet 式編碼器 + 本體歷史，MLP-Mixer 融合；單階段 | 稀疏點輸入 + 單階段；有背負載跨障礙的展示 |
| **PIE**【摘要】 | S. Luo et al., IEEE RA-L 2024（arXiv:2408.13740） | 單階段；隱式（本體）+ 顯式（深度）雙層估測；CNN + MLP；Lite3 實機 | 隱式 + 顯式雙層估測，和 LOAD 式架構的概念相近 |
| **AME**【摘要】 | J. He, C. Zhang, …, M. Hutter, Science Robotics（arXiv:2506.09588, 2025） | CNN 編碼高度圖 + 多頭注意力用本體感測挑選地形點 | 決定稀疏高度點放哪裡的參考 |
| **Resource-Constrained Quadrupeds**【摘要】 | D. Plozza et al.（ETH PBL）, arXiv:2505.12537, 2025；github.com/ETH-PBL/elmap-rl-controller | 小型四足、有限算力；stereo + ToF 做 elevation map，不需 VIO | 算力限制和 Orin NX 最接近；有開源 |
| **WMP**【摘要】 | H. Lai et al., arXiv:2409.16784, 2024 | world model 用過去影像預測未來感知 | 用深度圖而非高度點時的替代路線 |
| **SoloParkour**【摘要】 | E. Chane-Sane et al., CoRL 2024（arXiv:2409.13678） | 先訓練無視覺特權策略，暖啟動 off-policy RL 學深度輸入 | 省模擬算力的方法 |
| **REAL**【摘要】 | arXiv:2603.17653, 2026 | teacher–student，學生用前方 D435i 深度；全部在 Jetson 上推論；Go2 | 相機型號、算力配置和我幾乎一樣 |
| **DPL**【摘要】 | arXiv:2510.07152, 2025 | Transformer 由深度 + 本體歷史預測前方 1 m × 1 m、5 cm 高度圖 | 深度 → 高度圖的學習式投影 |
| **Hiking in the Wild**【摘要】 | arXiv:2601.07718, 2026 | 人形端到端深度 parkour，50 Hz 跑在 Jetson Orin NX | 證明 Orin NX 跑得動深度策略 |
| **RPL**【摘要】 | arXiv:2602.03002, 2026 | 高度圖地形專家 → 蒸餾成吃多視角深度的 transformer；G1 | 多專家蒸餾（較重） |

---

## C. LOAD 精讀筆記（arXiv:2610.17930v1，2026-10-13）
作者：Kunzhao Ren、Xiaobin Xiong（Shanghai Innovation Institute）、Zhishuo Zhu（UW-Madison）。發表場合與程式碼：沒寫。平台：Unitree Go2 + 機身上固定購物籃（0.76 kg）。

### 架構
策略輸入 = 本體感測 + 步態相位 sin/cos（週期 0.6 s）+ 速度命令 + **顯式慣性估測 θ̂（10 維）** + **隱式動力學特徵 z_Dyn（6 維）** + 地形特徵 z_Ter。輸出 12 個關節目標角。
- **隱式分支**：GRU（hidden 64）→ MLP → 6 維，由 PPO 梯度訓練。
- **顯式分支**：另一個獨立 GRU（hidden 64）→ MLP → 10 維，「機身 + 籃子 + 負載」相對名目機身的慣性參數差，log-Cholesky（½·log m、3 個對角、3 個非對角、3 維質心）。正規化 MSE，和 PPO 一起訓練；**送進 actor 前先 detach**。兩個分支都不吃視覺。
- **Teacher 地形**：0.80 × 0.40 m 高度圖，21 × 21 = 441 點，加 ±0.10 m 雜訊，MLP 編碼。
- **Student 地形**：前方深度 424 × 240（截 0.3–3.0 m），CNN + GRU 地形記憶，**在第二階段才訓練**。DAgger 蒸餾（執行 teacher 動作的機率 1 → 0），只用動作模仿損失。**蒸餾時凍結兩個動力學分支**；論文說一起更新會讓蒸餾失敗。
- Student actor 是另一組參數；論文**沒寫**是否從 teacher 複製初始化。
- 非對稱 critic：真值慣性參數、高度圖、線速度、腳高、接觸力等。

### 訓練設定
- 負載：1 kg 沙包 0–8 包，在 2 × 3 × 6 格子裡隨機堆疊；質心與慣量由堆疊結果算出。**每個 episode 重置時才換，走的過程不變、不滑動**（作者列為未來工作）。
- 窄梁課程：3.20 m → 0.08 m，15 級。
- 命令：前進 0.5–0.7 m/s，無側移與轉向；5% 站立。固定步態相位（duty factor 0.8）。
- 獎勵：線／角速度追蹤各 1、步態接觸 0.5、**質心角動量 −0.025**、機身角速度 −0.05、抬腳高度 −1、腳滑 −0.25、失敗 −200 等；action-bound 正則化 1e-3。

### 結果
- Teacher（8 kg、8 cm 梁）：Baseline 41.7%、Explicit 62.0%、Explicit-GT 78.6%、Implicit 91.7%、LOAD 95.3%。10 kg（超出訓練範圍）：LOAD 69.8%、Implicit 57.8%。
- Student：8 kg、10 cm 梁 LOAD 約 90%、Implicit 70%、Explicit 12%；6 kg、8 cm 梁 LOAD 63%、Implicit 23%、**Explicit 2%**（已對 PDF 確認）。12 kg 時每種寬度都低於 50%。
- 估測品質：**只有左右方向的質心估得準、收斂快**（前後方向論文沒有驗證）；質量和慣量持續偏高，負載越重誤差越大。
- 實機：15 cm 梁單側 9 kg、10 cm 梁單側 6 kg、15 cm 梁平均分布 11 kg；Implicit 在 10 cm 梁只能 0 kg。

### 為什麼它要分兩階段（討論整理）
1. 深度渲染很貴，第一階段用高度圖可以大量平行訓練。
2. 第一階段的 z^T 一直在變（移動的目標），太早讓 CNN 去模仿會白做。
3. z^T 含有前方相機看不到的資訊（腳下、背後），student 要靠 GRU 記憶補。
→ 我的稀疏幾何高度點不需要渲染深度，**有機會單階段訓練**。

### 和 ALARM（我以前的架構，已不再使用）的差別
LOAD 的動力學分支直接從本體感測學，沒有 teacher 交接；ALARM 用 β 交接把特權 latent 蒸餾給學生，我之前看到的崩潰正發生在交接時。這也是改用 LOAD 式架構的理由之一。

### 用小學生的話說
它讓機器狗同時有兩種「感覺」：一種是說不出來的「手感」（隱式 6 維），另一種是會報數字的「我大概背了幾公斤、重心偏左多少」（顯式 10 維）。只靠報數字，一換成真的相機就不行了（2–12%）；兩個一起用最好。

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

專案檔案中已有、尚未整理：Active Dynamic Load Adaptation for Quadruped Locomotion on Complex Terrain；SplitAdapter（arXiv:2606.03297，人形機器人搬箱，凍結策略 + 分解式適應模組 FiLM）；ACQL（arXiv:2107.12482，Kirin 模型式自適應控制，負載 20–75 kg）。PAMORT 引用、可追查：TAR（IROS 2025）、RINA（ICRA 2025）、LocoTouch、SteadyTray。

### B. 輕量化視覺納入步態控制器
（待整理）

## 進度紀錄（新的寫在最上面；日期為台北時間）
- 2026-12-20（晚上）：文獻紀錄建立，負載搬運類已收錄 MULE、Beyond Robustness、PAMORT、Feeling Through the Load。之後引用的論文與方法都要寫進這份文件與 CLAUDE.md。
- 2026-12-20（下午）：實機初步站立測試，腿部全用 Kp 150 / Kd 4，前腳 pitch 明顯下沉；查到訓練用的是 Kp 100 / Kd 3，確認問題在站立階段與訓練參數不一致。建立給 Claude Code 用的 CLAUDE.md 與 PROGRESS.md。
- 2026-12-20：完成碩論整體規劃（任務情境、負載規格建議、時程 M1–M9）；用 URDF 完成手臂負載分析；決定賽道只做評估不做訓練。明天起開始文獻搜尋（負載搬運學習方法、輕量化視覺步態）。
# Sagittarius 人馬型機器人：專案說明（給 Claude Code）

## 回覆規則
- 一律用繁體中文回覆。複雜的概念用簡單、像講給小學生聽的方式解釋。
- 解釋程式碼時，把函式拆開，逐一說明每個函式的功能。
- 程式碼超過 300 行時，先給一張系統架構圖再細講。
- 修改程式時只給「有改到的檔案」與它的放置路徑，不要重新打包整個專案，也不要用 zip。
- 我在終端機貼長的 heredoc 容易出錯，盡量給短指令或直接寫檔。
- 採購建議要避開中國大陸品牌（供應鏈規定）。
- git 目前只在本地使用，不要自動 push。

## 專案是什麼
- 我是成大電機所碩士生，做「人馬型機器人 Sagittarius」：四足下半身 + 人形上半身。
- 碩論主軸：用強化學習訓練**負載自適應步態**。同一個策略、不需負載感測輸入，在「夾取 → 腰轉 180° 放到背上籃子 → 背著會滑動的物體走障礙賽道 → 取回交付」整個任務中維持穩定。夾取、放置、導航只是讓負載變化發生的手段，用簡單可靠的方法做。
- 碩論進度與時程見 @PROGRESS.md
- 背上負載測試的結果、指標定義、測試腳本用法見 @LOAD_TEST.md（之後有新的負載測試就更新這個檔）

## 硬體
- 整機含夾爪約 58 kg。上半身裝在機身前端，估計重心在機身中心往前約 6 cm，前腳約承擔 60% 體重。
- 腿：每腿 3 軸（HAA、HFE、KFE），12 顆 MyActuator X8（RMD-X8-P20-120-E），EtherCAT。
- 上半身：腰 yaw + pitch、頭 yaw + pitch、雙臂各 6 軸（肩 pitch/roll/yaw、肘 pitch、腕 yaw、腕 roll），雙手 Robotiq 2F-85；右手腕有 RealSense D435i，之後會加 FT 300-S。
- 背上有附護欄的載物籃（basket_Link，在機身原點後方約 0.155 m）。
- 相機：頭部 D455、右手腕 D435i 接 Jetson AGX Orin；下半身前方 D435i（下傾 45°）接 Jetson Orin NX。
- IMU：MicroStrain 3DM-CV7-AR，裝在下半身。相對機身座標：IMU 的 x → 左、y → 前、z → 下。
- EtherCAT 分歧器：Moxa EJS-08。從站依接線位置自動編號，EJS-08 自己會佔幾個位置。
- X8 驅動器 0x6072 力矩上限設 2790‰；額定力矩要用 0x6076 讀出確認（預期 43 N·m）。

## 手臂負載上限（靜態估算，URDF effort 當峰值 × 安全係數 0.6 / 0.7）
- 前方水平伸直：單手約 4.1–4.2 / 5.2–5.3 kg；右手加 FT 300-S 約 3.6 / 4.6 kg（瓶頸：肩 pitch）。
- 抱持姿勢（上臂垂直、前臂水平，q = 0）：約 5.0 / 6.1 kg（瓶頸：肘 pitch）。
- 腰轉 180° 放入背上籃子：約 10 / 12 kg 以上，扭矩不是問題。
- 建議實驗負載：單手 2–3 kg 以內，雙手箱子 6–7 kg 以內。

## 訓練（Isaac Lab + RSL-RL）
- 演算法：NP3O + ALARM（teacher–student，β 交接）。Actor 是 MLP。Teacher encoder 輸出 32 維隱式 latent；顯式部分（base_lin_vel + base_pos_z）直接取自特權觀測。
- 步態訓練時上半身關節固定（legs URDF）；實機上半身馬達用 hold_only。
- 腿部 actuator（ImplicitActuatorCfg）：**Kp = 100、Kd = 3**、effort 120、velocity 16.55、armature 0.0577、soft_joint_pos_limit_factor 0.95。
- **實機在策略控制時必須用和訓練完全一樣的 Kp/Kd。** 站立（STAND）階段若用較高 Kp，切換到策略前要平滑降回訓練值；或把站立目標姿勢設成模擬中策略零命令下的平均目標角度。
- Isaac Lab 的關節順序是**依關節類型分組**：先四腳的 HAA（FL、FR、RL、RR），再四腳的 HFE，最後四腳的 KFE。和 MuJoCo / 實機的順序不同，轉換時一定要確認對應表。

## 部署架構（Jetson Orin NX）
- C++ FSM + EtherCAT（IgH master），1 kHz；Python ONNX 策略推論，50 Hz；兩者用 LCM 溝通。
- 主要 LCM 頻道：`LOW_CMD`（每關節 q_des、dq_des、kp、kd、tau_ff）、`LOW_STATE`、`VEL_CMD`（vx、vy、wz；超過 0.3 s 沒更新就不採用）、`FSM_CMD`、`DEPTH`。
- 策略只算 q_des；Kp/Kd 用訓練設定的常數，dq_des 與 tau_ff 給 0。C++ 端負責夾限、單位換算並以 1 kHz 送出。
- FSM 狀態：PASSIVE →（2）DAMPING →（3）RAMP_IN → STAND →（4）JOINT_PD。斷線、驅動器故障、超出限位、使能跳掉 → FAULT（要重開程式）；沒有有效指令 → 回 DAMPING。
- 安全相關（sagittarius_deploy 的 Config.h）：kSafetyGravityZ = −0.7（跌倒 → 阻尼）、kCmdTimeoutMs = 100、kKpMax = 300、kKdMax = 10、kTauFfMax = 20、kMaxQErr（測試時曾改為 1.5）、kImuTimeoutMs = 50、kStopDampMs = 1000。
- 測試方式：MuJoCo 只模擬馬達 / EtherCAT 從站與 IMU，真正的 C++ 控制器接在上面跑。實機上機前先做「吊起空跑」，並和 MuJoCo 固定機身模式的關節軌跡對照。
- 未來會在 AGX Orin 導入 ROS 2 負責感知與高層命令，經 Orin NX 上的轉接節點轉成 LCM；主控制迴路維持 LCM，不改 ROS 2。

## 參考文獻與方法（新的論文要補進來；完整表格見 PROGRESS.md）
### 負載搬運／負載自適應步態
- **MULE**（Kurva & Kolathaya, IEEE RA-L 2026, arXiv:2505.00488）：基礎步態策略 + 負載適應殘差策略（additive residual），只用本體感測。背負模式的參考架構、baseline 候選。
- **Beyond Robustness**（Chang et al., ICRA 2025, doi:10.1109/ICRA55743.2025.11128639）：負載特性建模 + teacher–student，學生用本體感測推估動態負載；比較 NLW / LW / Oracle。最接近本論文的主要比較對象。
- **PAMORT**（Namura et al., Fujitsu, arXiv:2610.05819）：以 TAR 為基礎的多目標 RL，策略以「移動 vs 負載穩定」偏好為條件，weight adjuster 線上調整；未固定的堆疊箱、無邊框平板；Go2 實機。
- **Feeling Through the Load**（Mehta et al., arXiv:2610.08637）：柔順負載搬運策略（虛擬質量-彈簧-阻尼）+ 因果外力估測器，人可推負載引導路徑。交付給人那一段的參考。

- 其他（2025 後，詳見 PROGRESS.md A-2）：RL 類 RINA（ICRA 2025）、LocoTouch（CoRL 2025，背部觸覺）、Proprioceptive Force Estimation（arXiv:2609.34222）、LOADNav（arXiv:2610.14596）、SOMA（arXiv:2610.20968）、SteadyTray（人形，arXiv:2603.10306）；模型式 OPI-PINNPC（arXiv:2503.06995）、Adaptive MPC online learning（arXiv:2510.15626）、Indirect Adaptive MPC（arXiv:2603.08831）、ZiMPedance（arXiv:2606.18883）、Gait-Dependent Passive Mechanism（arXiv:2609.11059）。

### 輕量化視覺納入步態控制器
- 目前規劃：下半身 D435i 深度 → 幾何投影 → 前方 20–30 個稀疏高度點，訓練時用加雜訊的真值高度點。
- **LOAD**（Ren, Zhu, Xiong, arXiv:2610.17930）：感知 + 隱式動力學特徵（GRU→6 維）+ 顯式慣性估測（獨立 GRU→10 維 log-Cholesky，detach 後給 actor），Go2 背 0–8 kg 走窄梁；student 用 424×240 深度圖，蒸餾時凍結動力學分支。負載是靜止沙包、episode 中不變（列為未來工作）→ 滑動負載、途中負載變化、上半身運動、稀疏高度點是我和它的差異。精讀筆記見 PROGRESS.md。
- **PIE**（Luo et al., RA-L 2024, arXiv:2408.13740）：單階段，隱式（本體）+ 顯式（深度）雙層估測。
- **AME / AME-2**（ETH, Science Robotics; arXiv:2506.09588 / 2601.08485）：注意力用本體感測挑選地形點 → 可決定稀疏高度點位置。
- 其他（詳見 PROGRESS.md B）：DreamWaQ++（2409.19709，點雲）、Resource-Constrained Quadrupeds（2505.12537，ETH 開源）、WMP（2409.16784）、SoloParkour（2409.13678）、REAL（2603.17653，D435i + Jetson）、Gait-Adaptive Perceptive Humanoid（2512.07464，朝下相機 + 小 U-Net）、DPL（2510.07152）、Hiking in the Wild（2601.07718，Orin NX 50 Hz）、RPL（2602.03002）。

## 已知的坑
- MuJoCo 的 projected_gravity 正負號要反過來。
- `last_action` 要存「策略原始輸出」，不要存處理過的值，否則會形成回饋迴圈。
- 從 `build/` 資料夾執行程式時，相對路徑要加 `../`。
- 前腳因上半身重量下沉屬正常；先確認訓練與實機 Kp/Kd 一致、URDF 質量分布與實機相符、C++ 的 Kp 單位換算正確，再考慮調參數。
# Sagittarius 人馬型機器人：專案說明（給 Claude Code）

## 回覆規則
- 一律用繁體中文回覆。複雜的概念用簡單、像講給小學生聽的方式解釋。
- 解釋程式碼時，把函式拆開，逐一說明每個函式的功能。
- 程式碼超過 300 行時，先給一張系統架構圖再細講。
- 修改程式時只給「有改到的檔案」與它的放置路徑，不要重新打包整個專案，也不要用 zip。
- 我在終端機貼長的 heredoc 容易出錯，盡量給短指令或直接寫檔。
- 採購建議要避開中國大陸品牌（供應鏈規定）。
- git 目前只在本地使用，不要自動 push。
- 我引用或討論過的論文與方法，都要補進 LITERATURE.md（標明【精讀】或【摘要】）。

## 專案是什麼
- 我是成大電機所碩士生，做「人馬型機器人 Sagittarius」：四足下半身 + 人形上半身。
- 碩論主軸：用強化學習訓練**負載自適應步態**。同一個策略、不需負載感測輸入，在「夾取 → 腰轉 180° 放到背上籃子 → 背著會滑動的物體走障礙賽道 → 取回交付」整個任務中維持穩定。夾取、放置、導航只是讓負載變化發生的手段，用簡單可靠的方法做。
- 碩論進度、時程、**方法架構（2026-12-22 確定）**、baseline 測試結論見 @PROGRESS.md
- 背上負載與夾取測試的設定、指標定義、腳本用法見 @LOAD_TEST.md（之後有新的負載測試就更新這個檔）
- 文獻與方法紀錄見 @LITERATURE.md
- **第一版訓練的實作規格（網路、分組、命令、終止、課程、獎勵權重）見 @TRAINING_SPEC.md，照它實作；規格有疑問先問我，不要自己改權重或分組**

## 方法架構摘要（細節見 PROGRESS.md）
- **PPO + LOAD 式架構**。**不再以 ALARM 為基礎（ALARM / NP3O 是過去式，NP3O 只留作備案）。**
- LOAD 式：隱式動力學 GRU（PPO 梯度訓練）+ 顯式負載估測 GRU（獨立、監督式、送進 actor 前 detach）+ 地形編碼；student 地形用 DAgger 蒸餾，蒸餾時凍結動力學分支。
- 第一版照 LOAD 原版（顯式估整體慣性差 10 維、只做背上負載）；第二版改成統一策略（手上 + 背上）。
- 第二版顯式估測 4 維（機身座標）：m、m·x、m·y、m·z（質量與一次矩，沒負載時自然為 0、多物體直接相加）。相對速度、摩擦係數只給 critic；轉動慣量不估。上半身關節角度與力矩直接當觀測與估測器輸入。
- 訓練負載形式隨機：固定箱子、低摩擦箱子（μ 0.05–0.5）、會滾的圓筒；0–10 kg；出現時機隨機（開始時、站立途中、走路途中；手上負載在手臂伸直時才出現）。
- 站立時上半身擾動：手臂伸收、腰 yaw 0–180°、腰 pitch −20°～0°。
- 獎勵：零命令站好（速度 exp 核、離錨點距離、腳離地、姿態 exp 核）；負載相對速度（背上時）、機身水平加速度、撞護欄「事件」懲罰、負載掉出終止；不直接獎勵「負載待在籃子中心」。權重見 TRAINING_SPEC.md。
- 訓練規模：8192 環境（RTX 5090）；分組 G1 無負載 20% / G2 背上一開始 45% / G3 背上途中出現 35%（G3 零命令 50%）；地形與負載質量兩個課程獨立升降。
- 任務：機器人自己夾取 2–4 kg；8 kg 人工放到背上。夾取順序：走近再拿 → 夾住 → 收回抱持姿勢 → 腰後仰 10–15° → 慢慢轉腰 180° → 放入籃子 → 回正。

## 硬體
- 整機含夾爪約 58 kg。上半身裝在機身前端，估計重心在機身中心往前約 6 cm，前腳約承擔 60% 體重。
- 腿：每腿 3 軸（HAA、HFE、KFE），12 顆 MyActuator X8（RMD-X8-P20-120-E），EtherCAT。
- 上半身：腰 yaw + pitch（pitch 接在 yaw 之後）、頭 yaw + pitch、雙臂各 6 軸（肩 pitch/roll/yaw、肘 pitch、腕 yaw、腕 roll），雙手 Robotiq 2F-85；右手腕有 RealSense D435i，之後會加 FT 300-S。
- 背上有附護欄的載物籃（basket_Link，在機身原點後方約 0.155 m）。
- 相機：頭部 D455、右手腕 D435i 接 Jetson AGX Orin；下半身前方 D435i（下傾 45°）接 Jetson Orin NX。
- IMU：MicroStrain 3DM-CV7-AR，裝在下半身。相對機身座標：IMU 的 x → 左、y → 前、z → 下。
- 全身馬達都在同一條 EtherCAT；夾爪用 RS-485 轉 USB。
- EtherCAT 分歧器 Moxa EJS-08：四支腳各一條分支、腰部兩顆一條、左手一條、右手接頭部一條（上半身斷線不影響腳的通訊）。從站依接線位置自動編號，EJS-08 自己會佔幾個位置。
- X8 驅動器 0x6072 力矩上限設 2790‰；額定力矩要用 0x6076 讀出確認（預期 43 N·m）。

## 手臂負載上限（靜態估算，URDF effort 當峰值 × 安全係數 0.6 / 0.7）
- 前方水平伸直：單手約 4.1–4.2 / 5.2–5.3 kg；右手加 FT 300-S 約 3.6 / 4.6 kg（瓶頸：肩 pitch）。
- 抱持姿勢（上臂垂直、前臂水平，q = 0）：約 5.0 / 6.1 kg（瓶頸：肘 pitch）。
- 腰轉 180° 放入背上籃子：約 10 / 12 kg 以上，扭矩不是問題。
- 實驗負載：機器人自己夾取 2–4 kg；更重的（如 8 kg）人工放到背上。

## 訓練（Isaac Lab + RSL-RL）
- 演算法：**之後一律用 PPO + LOAD 式架構**（見上方方法架構）。
- 舊程式（過去式，僅供參考）：NP3O + ALARM（teacher–student，β 交接），MLP actor，teacher encoder 32 維隱式 latent + 顯式 base_lin_vel + base_pos_z。曾在約 5000 iteration 學生交接時崩潰。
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

## 實機待辦（目前在模擬端，到實機階段再處理）
- IgH 把腳和上半身分成兩個 domain（各自看 WKC），上半身掉線時腳的 WKC 仍完整。
- FSM 故障分兩組：腳出錯 → FAULT；上半身出錯 → 只有上半身阻尼，腳繼續由策略控制，並通知高層送零速度。
- 開機檢查從站數量（28 顆 + EJS-08 佔的位置）與每個位置的型號，不符就拒絕啟動（防分支沒插好導致編號錯位）。
- 吊架驗證：策略站立時拔左手的線，確認腳不進 FAULT、左手阻尼、有印上半身故障訊息。右手那條出問題時頭會一起停。
- 夾取分工：AGX Orin 跑路徑規劃 / IK 並接夾爪，送關節軌跡點（50–100 Hz）經 ROS 2 → 轉接 → 獨立 LCM 頻道 `UPPER_CMD` / `UPPER_STATE`；Orin NX 的 C++ 只做內插、限速、夾限；路徑規劃不在 Orin NX 跑；C++ 主迴路 SCHED_FIFO + 綁核心；上層指令超時就停在原位。
- 上半身 16 軸接上後，量 C++ 每週期耗時的最大值，確認穩定在 1 ms 內。
- 備案：搬運時「腳固定 + 高 Kp、放好再切換策略」可當備案與消融比較對象；主方法仍是單一策略全程控制。

## 參考文獻（完整表格與精讀筆記見 LITERATURE.md）
- **主要模板**：LOAD（Ren, Zhu, Xiong, arXiv:2610.17930）：隱式 GRU→6 維 + 顯式 GRU→10 維慣性參數（detach）；student 用深度圖 + GRU 地形記憶，蒸餾時凍結動力學分支。負載是靜止沙包、episode 中不變；只有左右質心估得準。
- **主要比較對象**：Beyond Robustness（Chang et al., ICRA 2025）：負載位置、速度、質量、摩擦係數的負載特性建模；NLW / LW / Oracle 比較。
- **負載類其他**：MULE（RA-L 2026，殘差）、PAMORT（arXiv:2610.05819，多目標 RL）、Feeling Through the Load（arXiv:2610.08637，柔順 + 外力估測）、Proprioceptive Force Estimation（arXiv:2609.34222，只估三軸力、無力矩）、FLAP（ICRA 2026，模型式 WBIC + PINN 自適應）、Rapid Embodiment Adaptation（arXiv:2608.01506，凍結策略 + 離線估質量）。
- **視覺類**：Gait-Adaptive Perceptive Humanoid（arXiv:2512.07464，朝下相機 + U-Net，Orin NX；相機配置和我不同）、No More Blind Spots（arXiv:2508.11929，盲走 + 視覺殘差）、AME-2（arXiv:2601.08485，太重）；其他只看過摘要的見 LITERATURE.md。
- 視覺規劃：下半身 D435i 深度 → 幾何投影 → 前方 20–30 個稀疏高度點 + GRU 記憶腳下地形；訓練時用加雜訊的真值高度點，不需渲染深度，有機會單階段訓練。

## 已知的坑
- MuJoCo 的 projected_gravity 正負號要反過來。
- `last_action` 要存「策略原始輸出」，不要存處理過的值，否則會形成回饋迴圈。
- 從 `build/` 資料夾執行程式時，相對路徑要加 `../`。
- 前腳因上半身重量下沉屬正常；先確認訓練與實機 Kp/Kd 一致、URDF 質量分布與實機相符、C++ 的 Kp 單位換算正確，再考慮調參數。
- RLInit（Kp 150 固定姿勢、沒有策略）背重物時會慢慢側倒（8 kg 最差 2 秒歪 17°）；測試開場和實機都要盡快交給策略。
- MuJoCo 裡籃子網格的碰撞是實心凸包，可動負載要改用底板 + 護欄。
- MuJoCo weld 的 `eq_data` 前 3 格是 anchor（MjSpec 預設 (0, 1, 0)），只改 relpose 會把物體往旁邊拉 1 m，要一起歸零。
- 撞護欄次數要加「離開 3 mm 以上再碰到才算下一次」；爬樓梯成功要同時檢查高度，避免把繞過樓梯算成成功。

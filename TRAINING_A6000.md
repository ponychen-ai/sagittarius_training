# A6000 訓練工作手冊（給 A6000 那台的 Claude Code）

2026-12-24 整理。這份文件可以從頭照做。「專案主人」= 這個 repo 的作者；「同學」= 操作 A6000 的人。

## 0. 先讀：規則

- 用繁體中文回報。
- **不要改**獎勵權重、分組、網路、課程。有疑問就停下來問專案主人。
- **不要**動同學原本的 conda 環境和專案。這裡一律用新環境 `env_sagittarius`。
- **不要**停掉不是你啟動的程式；**不要** commit 或 push。
- 需要 sudo、接受授權條款、大型下載（Isaac Sim）時，先問同學；授權條款由同學自己接受。
- 每個階段的「通過條件」沒過，就不要做下一步。

## 1. 工作內容

四足下半身 + 人形上半身的機器人（約 56 kg），背上有籃子。我們用 PPO 訓練「背著負載也能走穩」的策略。

前一版（S1_v4、S2_v1）有個問題：**20 cm 樓梯只會斜著或側著爬，正面走就停住**，而且機身固定歪 2–3.7°。這次的修正版（名稱有 `fix`）改了四件事：

| 修正 | 內容 |
|---|---|
| 命令分布 | vx −0.6~1.0、vy ±0.4，另外 25% 是純前後走 |
| 速度追蹤獎勵 | 粗、細兩個核各一半，總權重不變 |
| 左右對稱 | 每筆資料多一份左右鏡像；GRU 也有鏡像那條的 hidden state |
| 分組 | G1 無負載 / G2 一開始就有負載 / G3 途中加負載，平均分散到所有地形 |

細節在 `TRAINING_SPEC.md` 的 8-2。同一份規格第 1、7 條還是舊文字，**和 8-2 衝突時以 8-2 和程式為準**。

### 分工

| 順序 | 機器 | 工作 | 起點 | 輪數 | 狀態 |
|---|---|---|---|---|---|
| A | **A6000** | `S1fix`：沒有負載獎勵 | 從頭 | 15,000 | 環境好了就能開始，不需要任何模型檔 |
| B1 | **A6000** | `S2fix`：加負載獎勵 | A 的最後存檔 | +5,000 | A 做完、專案主人同意後 |
| B2 | **A6000** | 對照組：S1fix 繼續練 | **和 B1 同一個存檔** | +5,000 | 同上 |
| – | 專案主人的電腦 | S2probe 短測試、樓梯測試、MuJoCo 負載測試 | – | – | 不用管 |

- B1、B2 是論文的比較：起點、環境數、輪數、種子都要一樣，只差負載獎勵。
- `S3fix` 任務已經存在，但**先不要跑**。

## 2. 檢查電腦

```bash
nvidia-smi
```
```bash
df -h ~ && free -g && nproc && cat /etc/os-release | head -3
```

通過條件：
- 顯卡沒有別人在用；可用顯存至少 24 GB（估計值，8192 環境 + 對稱還沒實測；4096 環境實測最高 10.2 GB）。
- 驅動建議 580.65.06 以上（Isaac Sim 5.1 文件的建議；原本的電腦是 580.196.07）。太舊時不要自己升級，先問同學。
- 硬碟建議留 60 GB 以上。

## 3. 取得程式並確認版本

repo：`git@github.com:ponychen-ai/sagittarius_training.git`，分支 `main`。沒有權限就請專案主人開。

以下所有指令都在 repo 根目錄執行。先確認拿到的是**有修正的版本**：

```bash
ls rsl_rl_parkour/rsl_rl/modules/load_symmetry.py scripts/reinforcement_learning/rsl_rl/eval_stairs.py
```
```bash
grep -n "(\"S1fix\"\|(\"S2fix\"" source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/anymal_d/__init__.py
```

通過條件：兩個檔案都在，且第二個指令印出 S1fix、S2fix 兩行。**少任何一個就停下來**，請專案主人先把修正版推上來，不要自己補寫。

記下版本，回報時要附：

```bash
git log -1 --format=%h && git status --short
```

## 4. 安裝環境

原本電腦的版本：Python 3.11、Isaac Sim 5.1.0、torch 2.7.0（cu128）、Isaac Lab 2.3.2（就是這個 repo）、numpy 1.26.0、tensordict 0.8.3。

```bash
conda create -n env_sagittarius python=3.11 -y
```
```bash
conda activate env_sagittarius
```
```bash
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
```
```bash
./isaaclab.sh -i none
```
```bash
pip install -e rsl_rl_parkour
```
```bash
pip install "numpy==1.26.0" "tensordict==0.8.3" GitPython tensorboard onnx onnxscript
```

注意：
- **一定要 `-i none`。** 不加 `none` 會從網路裝官方的 rsl-rl-lib 5.0.1；它的版本號和 repo 裡的修改版一樣，看起來正常，但沒有 `LoadPPO`。
- `./isaaclab.sh -i` 找不到 cmake 時會用 sudo 安裝，先問同學。
- 第一次啟動 Isaac Sim 會要求接受 NVIDIA 授權，由同學自己處理。

確認用到的是 repo 裡的版本：

```bash
python -c "import rsl_rl, torch; from rsl_rl.algorithms.load_ppo import LoadPPO; from rsl_rl.modules.load_symmetry import LoadMirror; print(rsl_rl.__file__, torch.__version__, torch.cuda.get_device_name(0))"
```

通過條件：路徑在 `<repo>/rsl_rl_parkour/` 底下，顯卡名稱正確，沒有錯誤。

## 5. 產生機器人模型（USD）

`.usd` 不在 git 裡，要從 URDF 轉一次：

```bash
python scripts/tools/convert_urdf.py Sagittarius3/urdf/Sagittarius3_legs_basket.urdf Sagittarius3/usd_basket/Sagittarius3_legs_basket.usd --joint-stiffness 100 --joint-damping 1 --headless
```
```bash
ls -l Sagittarius3/usd_basket/configuration
```

通過條件：`..._base.usd` 約 129.5 MB、`..._physics.usd` 約 11 KB。
- 不要加 `--fix-base`（機器人會被釘在空中），也不要加 `--merge-joints`。
- 這裡的 damping 1 不是訓練值；訓練時程式會改成 Kp 100 / Kd 3。
- `config.yaml` 會因為路徑和時間改變而顯示 modified，正常，不用 commit。

## 6. 開訓前測試

```bash
PYTHONUNBUFFERED=1 python scripts/reinforcement_learning/rsl_rl/check_load_env.py --task Isaac-Velocity-Rough-Sagittarius-LOAD-S1fix-v0 --num_envs 64 --headless
```

`PYTHONUNBUFFERED=1` 不能省：輸出導到檔案或管線時，少了它，最後幾行檢查結果會不見。

通過條件（看 `[check]` 開頭的行，最後一行要是「每步 … ms」，沒看到就是沒跑完）：
- 負載底面離籃底的中位數約 0（0.03 以上代表浮在空中）。
- 「籃子向下力 / (m·g)」中位數約 1。
- PhysX 和 scheduler 的質量相同，沒有 NaN。

如果出現 `CUDA error: illegal memory access` 或 `Failed to get DOF velocities`，先看顯存是不是被別的程式占滿。

再用正式規模跑 20 輪，量顯存和速度（另開一個終端機看 `nvidia-smi`）：

```bash
python scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-Rough-Sagittarius-LOAD-S1fix-v0 --headless --num_envs 8192 --max_iterations 20 --experiment_name smoke_test --run_name mem
```

通過條件：跑完 20 輪，沒有 Traceback 和 NaN，輸出有 `mirror_gap`，顯存留 3 GB 以上。

- 記下 `Iteration time`。總時間 = 每輪秒數 × 15,000 ÷ 3600 小時。A6000 的速度沒有實測過，以這裡量到的為準。
- 參考：RTX 3080 Ti、4096 環境、開對稱約 4.2 秒/輪。
- **顯存不夠時先回報**，不要自己減環境數。備案是 `--num_envs 4096`，並在最後加 `agent.algorithm.num_mini_batches=4`；A、B1、B2 必須用同一組設定。

## 7. 工作 A：S1fix（從頭，15,000 輪）

用 tmux，避免關掉終端機就中斷。

```bash
tmux new -s s1fix
```
```bash
conda activate env_sagittarius && mkdir -p logs/console
```
```bash
python scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-Rough-Sagittarius-LOAD-S1fix-v0 --headless --num_envs 8192 --max_iterations 15000 --seed 42 --run_name S1fix 2>&1 | tee logs/console/S1fix.log
```

按 `Ctrl+b` 再按 `d` 離開（訓練會繼續）；`tmux attach -t s1fix` 回來。

- 結果在 `logs/rsl_rl/sagittarius_load_v1/<日期時間>_S1fix/`，每 50 輪存一個 `model_*.pt`，全部約 2.3 GB。
- 從頭跑 15,000 輪，最後存檔是 `model_14999.pt`。

### 監看

```bash
tensorboard --logdir logs/rsl_rl/sagittarius_load_v1
```

前一版 S1_v4（8192 環境）的參考值。**獎勵和命令分布已經改了，數字不會一樣，只用來看趨勢。**

| 輪數 | 500 | 1000 | 3000 | 5000 | 10000 | 15000 |
|---|---|---|---|---|---|---|
| `Train/mean_reward` | 17.9 | 17.3 | 18.1 | 19.9 | 21.0 | 21.4 |
| `Curriculum/terrain_levels` | 2.5 | 5.0 | 6.1 | 6.3 | 6.4 | 6.4 |
| `Metrics/load/load_cap_kg_G2` | 3.3 | 3.8 | 5.3 | 7.1 | 9.6 | 9.9 |
| `Train/mean_episode_length` | 968 | 958 | 958 | 973 | 979 | 978 |
| `Loss/kl` | 0.012 | 0.011 | 0.011 | 0.011 | 0.011 | 0.012 |
| `Policy/mean_std` | 0.27 | 0.27 | 0.27 | 0.26 | 0.25 | 0.25 |

這次多看兩個：
- `Loss/mirror_gap`：左右動作的差距，越小越對稱，不該一直變大。
- `Metrics/base_velocity/progress_fwd_stairs`：正面走樓梯時的前進比例，**這次最重要的指標**，應該逐漸上升。

### 異常處理

程式有自動警報，符合任一條就存檔並停止，log 會出現 `[崩潰警報]`：
- PPO 學習率連續 200 輪在下限 1e-5。
- surrogate loss 連續 100 輪大於 0。
- 地形等級從最高點掉 30% 以上。

**警報響了不要直接續訓**，先回報輪數、原因和曲線。

如果是停電、關機這類**外部中斷**，可以續訓（`--max_iterations` 是「再跑幾輪」，不是總輪數）：

```bash
python scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-Rough-Sagittarius-LOAD-S1fix-v0 --headless --num_envs 8192 --seed 42 --resume --load_run <中斷的資料夾名稱> --checkpoint model_<最後輪數>.pt --max_iterations <剩下的輪數> --run_name S1fix_resume
```

負載課程不在存檔裡，續訓會從 3 kg 重新爬，剛接上時數字會變差。一定要在回報裡註明有續訓過。

## 8. 樓梯測試（第 3000、5000、10000、15000 輪各做一次）

顯存夠的話，訓練中就能測：

```bash
mkdir -p logs/eval/<資料夾>
```
```bash
python scripts/reinforcement_learning/rsl_rl/eval_stairs.py --headless --ckpt logs/rsl_rl/sagittarius_load_v1/<資料夾>/model_3000.pt | grep STAIRS | tee logs/eval/<資料夾>/stairs_3000.txt
```

`<資料夾>` 是完整名稱（含日期時間）。其他輪數把兩處的 3000 一起換掉。結果一定要存在 `logs/eval/<資料夾>/`，打包腳本會從那裡拿。

20 cm 台階、空籃子，每個條件 32 次。前兩版的成功次數：

| 版本 | 速度 | 正面 | 左 30° | 右 30° | 左 90° | 右 90° |
|---|---|---|---|---|---|---|
| S1_v4 | 0.5 m/s | **0** | 12 | 0 | 25 | 0 |
| S1_v4 | 1.0 m/s | **3** | 32 | 30 | 32 | 32 |
| S2（第 19350 輪） | 0.5 m/s | **0** | 2 | 0 | 0 | 5 |
| S2（第 19350 輪） | 1.0 m/s | **0** | 32 | 20 | 32 | 32 |

看兩件事：**正面有沒有變好**、**左右次數有沒有接近**。
第 5000 輪正面 1.0 m/s 如果還是 3 次以下，馬上回報，由專案主人決定要不要繼續；不要自己停。

A 結束後再做站立測試：

```bash
python scripts/reinforcement_learning/rsl_rl/eval_stand.py --headless --mass 8 --ckpt logs/rsl_rl/sagittarius_load_v1/<資料夾>/model_14999.pt | tee logs/eval/<資料夾>/stand_14999.txt
```

規格的目標：各組跌倒率 < 5%、負載掉出率 < 1%、零命令 15 秒位移 < 5 cm、8 kg 站立的 pitch 偏移 < 1°。

**做到這裡先停：照第 10 節寫報告並打包，請同學上傳，等專案主人同意再做 B。**

## 9. 工作 B：負載獎勵比較（各 +5,000 輪）

兩個都從 A 的**同一個**存檔開始，把 `<S1fix 資料夾>` 換成實際名稱。一個跑完再跑另一個；想同時跑，要先確認顯存夠。

B1，有負載獎勵：

```bash
python scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-Rough-Sagittarius-LOAD-S2fix-v0 --headless --num_envs 8192 --max_iterations 5000 --seed 42 --resume --load_run <S1fix 資料夾> --checkpoint model_14999.pt --run_name S2fix 2>&1 | tee logs/console/S2fix.log
```

B2，對照組，沒有負載獎勵：

```bash
python scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-Rough-Sagittarius-LOAD-S1fix-v0 --headless --num_envs 8192 --max_iterations 5000 --seed 42 --resume --load_run <S1fix 資料夾> --checkpoint model_14999.pt --run_name S1fix_ctrl 'agent.algorithm.explicit_lr_range=[1.0e-6,1.0e-3]' 2>&1 | tee logs/console/S1fix_ctrl.log
```

- B2 最後那個參數不能省：S2fix 的估測器學習率上限是 1e-3，S1fix 是 1e-4。不設成一樣，兩組就不只差獎勵。
- 兩個都會停在 `model_19998.pt`。
- 開始後確認 log 有 `Loading model checkpoint from: ...model_14999.pt`，而且兩次路徑相同。
- 做完後，兩個最後存檔都照第 8 節做樓梯測試和站立測試（輪數換成 19998），再照第 10 節打包。

## 10. 整理結果並交給同學上傳

每做完一個工作（A、B1、B2 各一次）就做這四步。**你負責整理和打包，由同學自己上傳雲端**；不要自己上傳，也不要放進 git。

**第 1 步：寫報告**，存成 `logs/eval/<資料夾>/REPORT.md`：

```
工作：A / B1 / B2
程式版本：<git log 的代碼>，有沒有本機修改
顯卡：<型號與顯存>，環境數，每輪秒數，最高顯存
跑到第幾輪：，有沒有中斷或續訓，有沒有警報
最後 500 輪平均：跌倒率 G1/G2/G3、掉出率 G2/G3、地形等級、負載上限 G2/G3、mirror_gap
樓梯測試：每個存檔的 STAIRS 輸出
站立測試：eval_stand 輸出
異常與疑問：
```

數字要從 tensorboard 或 log 讀，沒有的就寫「沒有」，不要估。

**第 2 步：打包**（訓練結束後才做）：

```bash
bash scripts/reinforcement_learning/rsl_rl/pack_results.sh <資料夾>
```

腳本只複製，不會刪除或修改原本的檔案。內容如下：

| 檔案 | 用途 |
|---|---|
| `model_3000 / 5000 / 10000 / 17500.pt`（有的才帶）和最後一個 `model_*.pt` | 測試、接著訓練 |
| `events.out.tfevents.*` | 畫訓練曲線 |
| `params/`、`git/` | 訓練設定、開訓當時的程式版本 |
| `<名稱>.log` | 終端機輸出 |
| 樓梯、站立測試的結果、`REPORT.md` | 測試數據與報告 |
| `INFO.txt`、`SHA256SUMS` | 顯卡與版本、檢查檔案有沒有傳壞 |

想多帶其他輪數，就在後面列出全部要帶的，例如 `<資料夾> 3000 5000 8000 10000`。

**第 3 步：檢查輸出**
- 最後要出現「完成，上傳這一個檔」。
- 出現「注意：沒有 …」就先補齊那個檔，把舊的 `logs/upload/<資料夾>` 改名，再重跑。
- 有中斷續訓的話，每一段的資料夾都要各打包一次。

**第 4 步：告訴同學**要上傳的檔案完整路徑（`logs/upload/<資料夾>.tar.gz`，一包約 50–100 MB）和畫面上那串 sha256，請他上傳後把連結和 sha256 一起傳給專案主人。

原本的 `logs/rsl_rl/...` 資料夾**不要刪**，等專案主人確認收到且能開，再由同學決定。

## 11. 哪些測過、哪些沒有

- 在 RTX 3080 Ti 用乾淨的 clone 測過：轉 USD，以及 S1fix 從頭開始、S2fix 續訓、B2 續訓（各 2–3 輪、160 環境）。另外在原本的 repo 用 4096 環境跑過 S1fix 12 輪，`check_load_env.py` 配 S1fix 也通過（64 環境，2026-12-25）。打包腳本用前兩版的訓練結果測過。
- **沒測過**：第 4 節在全新環境的完整安裝、A6000 上的速度與顯存、8192 環境 + 對稱。第 6 節通過前不要離開電腦；B1、B2 開始後先看前 20 輪。

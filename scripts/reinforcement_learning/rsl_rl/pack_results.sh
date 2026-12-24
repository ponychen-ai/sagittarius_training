#!/usr/bin/env bash
# 把一次訓練的結果挑好、壓成一個檔，準備上傳雲端。只讀取和複製，不會刪除或修改原本的檔案。
# 用法（repo 根目錄）：
#   bash scripts/reinforcement_learning/rsl_rl/pack_results.sh <run 資料夾名稱> [要帶的輪數...]
# 沒給輪數時帶 3000 5000 10000 17500（沒有的會跳過）；最後一個存檔一定會帶。
# 輸出：logs/upload/<run 資料夾名稱>.tar.gz
set -euo pipefail
[ $# -ge 1 ] || { echo "用法：bash $0 <run 資料夾名稱> [輪數...]"; exit 1; }
RUN=$(basename "$1"); shift
ITERS=("$@"); [ ${#ITERS[@]} -gt 0 ] || ITERS=(3000 5000 10000 17500)
SRC=logs/rsl_rl/sagittarius_load_v1/$RUN
[ -d "$SRC" ] || { echo "找不到 $SRC（要在 repo 根目錄執行）"; exit 1; }
NAME=${RUN#????-??-??_??-??-??_}   # 去掉日期時間，例如 S1fix
OUT=logs/upload/$RUN
[ ! -e "$OUT" ] || { echo "$OUT 已存在，請先改名或移走再重跑"; exit 1; }

LAST=$(ls "$SRC" | sed -nE 's/^model_([0-9]+)\.pt$/\1/p' | sort -n | tail -1)
[ -n "$LAST" ] || { echo "$SRC 裡沒有 model_*.pt"; exit 1; }
EVENTS=("$SRC"/events.out.tfevents.*)
[ -e "${EVENTS[0]}" ] || { echo "$SRC 裡沒有 tensorboard 曲線檔"; exit 1; }

mkdir -p "$OUT"
for i in $(printf '%s\n' "${ITERS[@]}" "$LAST" | sort -nu); do
    if [ -f "$SRC/model_$i.pt" ]; then cp "$SRC/model_$i.pt" "$OUT/"; else echo "跳過 model_$i.pt（沒有這個檔）"; fi
done
cp "${EVENTS[@]}" "$OUT/"
[ ! -d "$SRC/params" ] || cp -r "$SRC/params" "$OUT/"   # 訓練設定
[ ! -d "$SRC/git" ] || cp -r "$SRC/git" "$OUT/"         # 開訓當時的程式版本與未提交修改
for f in "logs/console/$NAME.log" "logs/eval/$RUN"; do
    if [ -e "$f" ]; then cp -r "$f" "$OUT/"; else echo "注意：沒有 $f"; fi
done
if [ -f "logs/eval/$RUN/REPORT.md" ]; then cp "logs/eval/$RUN/REPORT.md" "$OUT/"; else echo "注意：還沒寫 logs/eval/$RUN/REPORT.md"; fi
{
    echo "run: $RUN"; echo "最後存檔: model_$LAST.pt"; echo "打包時間: $(date '+%F %T')"
    echo "打包時程式版本: $(git rev-parse --short HEAD)"; git status --short
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true
} > "$OUT/INFO.txt"
(cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)

tar -C logs/upload -czf "$OUT.tar.gz" "$RUN"
gzip -t "$OUT.tar.gz"
echo "完成，上傳這一個檔："; ls -lh "$OUT.tar.gz" | awk '{print $5, $9}'
sha256sum "$OUT.tar.gz"

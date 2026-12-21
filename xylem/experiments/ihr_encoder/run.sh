#!/usr/bin/env bash
# Heart-rate encoder vs features-only XylemTCN on MESA at three heart-rate resolutions
# (beat, 1s, 5s) x seeds 0-2: 18 runs, then the evaluation.
#
# Usage: xylem/experiments/ihr_encoder/run.sh MESA_ROOT RUN_DIR
#   RUN_DIR goes under sleep-models/xylem/results/ (e.g. xylem/results/2026-12-21-hr-res).
# One hybrid run at a time (each needs > 20 GB of GPU memory); features-only runs two at a time beside it.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MESA="$1"
R="$(realpath -m "$2")"
mkdir -p "$R"
[ -f "$R/split.json" ] || python3 "$HERE/prepare_mesa.py" "$MESA" "$R/data"
[ -f "$R/split.json" ] || cp "$R/data/split.json" "$R/split.json"

one() {
  read -r arch res s <<<"$1"
  out=$R/${arch}_${res}_s$s
  [ -f "$out/results.json" ] && return 0
  if [ "$arch" = hybrid ]; then hp="--batch 4 --lr 5e-4"; else hp="--batch 8 --lr 1e-3"; fi
  mkdir -p "$out"
  python3 "$HERE/train.py" --arch "$arch" "$R/data/cache/$res" "$R/data/features/mesa_hr_$res.parquet" \
    "$R/split.json" "$out" --epochs 60 --seed "$s" $hp > "$out/train.log" 2>&1
}
export -f one; export R HERE
(export XLA_PYTHON_CLIENT_MEM_FRACTION=0.70
 for res in beat 1s 5s; do for s in 0 1 2; do one "hybrid $res $s"; done; done) &
hyb=$!
(export XLA_PYTHON_CLIENT_MEM_FRACTION=0.10
 for res in beat 1s 5s; do for s in 0 1 2; do echo "xtcn $res $s"; done; done | xargs -P 2 -I{} bash -c 'one "{}"') &
xt=$!
wait $hyb; wait $xt
python3 "$HERE/evaluate.py" "$R" "$R/data/cache/beat" "$R/split.json" "$R/eval.json" | tee "$R/eval.txt"

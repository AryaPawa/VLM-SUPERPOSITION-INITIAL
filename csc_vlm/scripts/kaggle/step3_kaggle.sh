#!/bin/bash
# step3_kaggle.sh  --  STEP 3 on a Kaggle notebook with 2x T4 (forward only; no attacks)
#
# In a notebook cell, from the csc_vlm/ folder:
#   !bash scripts/kaggle/step3_kaggle.sh setup    # packages, tests, models, POPE/GQA, VG inventory (~25-40 min)
#   !bash scripts/kaggle/step3_kaggle.sh pilot    # small run: LLaVA | M3 in parallel, then Qwen (~1-1.5 h)
#   !bash scripts/kaggle/step3_kaggle.sh pack     # analyses + /kaggle/working/step3_results_<stamp>.tar.gz
#   !bash scripts/kaggle/step3_kaggle.sh full-a   # full LLaVA | M3: POPE, VG, GQA (~4-5.5 h)   [after pilot review]
#   !bash scripts/kaggle/step3_kaggle.sh full-b   # full Qwen-3B: POPE | GQA (~3.5-5 h)          [after pilot review]
#   !bash scripts/kaggle/step3_kaggle.sh status   # last lines of every task log
#   !bash scripts/kaggle/step3_kaggle.sh setup-vg / vg-pilot / vg   # the VG packing part on its own (optional)
#   !bash scripts/kaggle/step3_kaggle.sh task <llava|llava-m3|qwen-3b> <pope|gqa|vg> [pilot]   # rerun ONE task
#   (Do not 'git pull' while a run is going: bash reads this script while it runs.)
#
# The Visual Genome packing test is OPTIONAL: it feeds G-PACK v2 only, not the Step-3 gates (G3-a..e) that
# decide Step 4. If the VG inventory cannot be built, setup warns and continues, and the VG tasks are skipped.
#
# GPU use: two lanes in parallel, one model per T4 (fp16; a T4 has no native bf16). A task that runs out
# of memory is retried on both T4s (--multi-gpu); a task that returns NaN/inf (Qwen2.5-VL can overflow in
# fp16) is retried in fp32 on both T4s. Same output folders and tags as run_vqa.slurm, so the analyses
# are identical to the cluster runs.
set -o pipefail
cd "$(dirname "$0")/../.."                                   # csc_vlm/
export HF_HOME=${HF_HOME:-/tmp/hf_home}                    # models live outside /kaggle/working (20 GB cap)
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
OUT=${KAGGLE_OUT:-/kaggle/working}
L=logs_kaggle
mkdir -p "$L" runs_vqa runs_m3 runs_preflight
MODE=${1:-help}
DT=${CSC_DTYPE:-float16}
KEEPS_FULL="1,0.25,0.0625,0.015625"
KEEPS_PILOT="1,0.0625"

say() { echo "[$(date +%H:%M:%S)] $*"; }

# CPU threads per task: two lanes share the CPU (Kaggle: 4 vCPUs). Unbounded BLAS/torch threads in two
# processes oversubscribe it, which made the per-item CPU work 10-20x slower in the first pilot.
NCPU=$(nproc 2>/dev/null || echo 4)
threads() {   # threads <gpu list>  -> exports *_NUM_THREADS (half the CPUs per single-GPU lane)
  local n=$(( NCPU / 2 )); [[ "$1" == *,* ]] && n=$NCPU; [ $n -lt 1 ] && n=1
  export OMP_NUM_THREADS=$n MKL_NUM_THREADS=$n OPENBLAS_NUM_THREADS=$n NUMEXPR_NUM_THREADS=$n
}

# a task whose result file exists is skipped (rerunning a mode resumes); FORCE=1 reruns everything
done_already() {
  if [ -f "$1" ] && [ "${FORCE:-0}" != "1" ]; then say "skip  $2 (already done: $1; FORCE=1 to redo)"; return 0; fi
  return 1
}

# classify a failed log: 3 = non-finite (fp16 overflow), 4 = CUDA OOM or CPU offload, 1 = anything else
why() {
  if grep -q "NON-FINITE\|\[FAIL\] logits_finite" "$1"; then return 3; fi
  if grep -qi "out of memory\|OutOfMemoryError\|OFFLOADED" "$1"; then return 4; fi
  return 1
}

# vqa GPU MODEL DATASET DNAME PILOT DTYPE MULTI
vqa() {
  local GPU=$1 MODEL=$2 DS=$3 DN=$4 PILOT=$5 DTY=$6 MULTI=$7
  local POS="--positions contiguous --pad-square" TAG="${MODEL}_${DN}" KEEPS=$KEEPS_FULL EXTRA="" MG=""
  [ "$MODEL" == "qwen-3b" ] && POS="--positions original"
  if [ "$PILOT" == "1" ]; then TAG="${TAG}_pilot"; KEEPS=$KEEPS_PILOT; EXTRA="--max-items 900 --n-monitor 360"; fi
  [ "$MULTI" == "1" ] && MG="--multi-gpu"
  done_already "runs_vqa/$TAG/vqa_forward.json" "$TAG" && return 0
  local LOGF=$L/${TAG}.log t0=$SECONDS
  say "start $TAG  gpu=$GPU dtype=$DTY ${MG}  log=$LOGF"
  ( export CUDA_VISIBLE_DEVICES=$GPU; threads "$GPU"
    python scripts/preflight.py --model "$MODEL" --dataset "$DS" --dtype "$DTY" $POS $MG \
           --out "runs_preflight/${TAG}_vqa" &&
    python scripts/run_vqa_forward.py --model "$MODEL" --dataset "$DS" --keeps "$KEEPS" \
           --methods pool,drop_random --dtype "$DTY" $POS $EXTRA $MG --out "runs_vqa/$TAG" ) > "$LOGF" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then say "done  $TAG  ($(( (SECONDS - t0) / 60 )) min)"; return 0; fi
  why "$LOGF"; rc=$?
  say "FAIL  $TAG  (code $rc after $(( (SECONDS - t0) / 60 )) min); last lines:"; tail -n 8 "$LOGF" | sed 's/^/      /'
  echo "vqa $MODEL $DS $DN $PILOT $rc" >> "$L/retry.txt"
  return $rc
}

# vg GPU MODEL PILOT DTYPE MULTI   (packing geometry on the Visual Genome inventory)
vg() {
  local GPU=$1 MODEL=$2 PILOT=$3 DTY=$4 MULTI=$5
  local TAG="${MODEL}_vg" KEEPS=$KEEPS_FULL MG=""
  [ "$PILOT" == "1" ] && { TAG="${TAG}_pilot"; KEEPS=$KEEPS_PILOT; }
  [ "$MULTI" == "1" ] && MG="--multi-gpu"
  done_already "runs_m3/$TAG/contrast_results.json" "$TAG" && return 0
  local LOGF=$L/${TAG}.log t0=$SECONDS
  say "start $TAG  gpu=$GPU dtype=$DTY ${MG}  log=$LOGF"
  threads "$GPU"
  CUDA_VISIBLE_DEVICES=$GPU python scripts/run_m3_contrast.py --model "$MODEL" \
      --dataset cocoml:data/vg_inventory:bottle --keeps "$KEEPS" --methods pool,drop_random \
      --positions contiguous --dtype "$DTY" --block-proj 128 $MG --out "runs_m3/$TAG" > "$LOGF" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then say "done  $TAG  ($(( (SECONDS - t0) / 60 )) min)"; return 0; fi
  why "$LOGF"; rc=$?
  say "FAIL  $TAG  (code $rc after $(( (SECONDS - t0) / 60 )) min); last lines:"; tail -n 8 "$LOGF" | sed 's/^/      /'
  echo "vg $MODEL - vg $PILOT $rc" >> "$L/retry.txt"
  return $rc
}

# one model's tasks on one GPU, in order
lane() {
  local GPU=$1 MODEL=$2 PILOT=$3
  vqa "$GPU" "$MODEL" pope:hf pope "$PILOT" "$DT" 0
  if [ -f data/vg_inventory/labels.json ]; then vg "$GPU" "$MODEL" "$PILOT" "$DT" 0
  else say "skip  ${MODEL}_vg (no VG inventory; optional, POPE/GQA unaffected)"; fi
  [ "$PILOT" == "1" ] || vqa "$GPU" "$MODEL" gqa:hf:4000 gqa 0 "$DT" 0
  return 0
}

# retry what failed: OOM -> same dtype on both GPUs; non-finite -> fp32 on both GPUs; others are reported
retry_failed() {
  [ -s "$L/retry.txt" ] || return 0
  mv "$L/retry.txt" "$L/retry_round.txt"
  local bad=0
  while read -r KIND MODEL DS DN PILOT CODE; do
    local DTY=$DT
    if [ "$CODE" == "3" ]; then DTY=float32; elif [ "$CODE" != "4" ]; then
      say "NOT RETRIED: $KIND $MODEL $DN (unexpected error; see $L/)"; bad=1; continue; fi
    say "retry $KIND $MODEL $DN on both GPUs, dtype=$DTY"
    if [ "$KIND" == "vqa" ]; then vqa 0,1 "$MODEL" "$DS" "$DN" "$PILOT" "$DTY" 1 || bad=1
    else vg 0,1 "$MODEL" "$PILOT" "$DTY" 1 || bad=1; fi
  done < "$L/retry_round.txt"
  return $bad
}

# optional: Visual Genome inventory for the packing test; never fatal
build_vg() {
  say "== 5. Visual Genome inventory (optional; annotation zips ~0.9 GB streamed, 600 COCO images fetched) =="
  if [ ! -f data/vg_inventory/labels.json ]; then
    python scripts/build_vg_inventory.py --download --vg-root /tmp/vg_download --coco-images /tmp/coco_val2017 \
           --fetch-cache /tmp/coco_vg --output data/vg_inventory --n 600 > "$L/build_vg.txt" 2>&1
    if [ $? -ne 0 ]; then
      tail -n 12 "$L/build_vg.txt" | sed 's/^/      /'
      echo "  [warn] VG inventory NOT built: the packing test (G-PACK v2) will be skipped. The Step-3 gates use"
      echo "         POPE/GQA only, so the main run is unaffected. Retry later: step3_kaggle.sh setup-vg"
      return 1
    fi
    grep "^\[vg\]\|^\[coco\]\|^Wrote" "$L/build_vg.txt" | sed 's/^/  /'
  fi
  python -c "import json; m=json.load(open('data/vg_inventory/labels.json', encoding='utf-8')); print(f\"  VG OK: {m['n']} images, {len(m['categories'])} concepts\")"
}

need_setup() {
  [ -f "$L/setup_ok" ] || { echo "[FAIL] run 'setup' first (it did not finish: $L/setup_ok missing)"; exit 1; }
  [ -f data/vg_inventory/labels.json ] || echo "[note] no VG inventory: the optional VG packing tasks will be skipped"
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1               # everything is cached by 'setup'
  rm -f "$L/retry.txt"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
}

case "$MODE" in
setup)
  T0=$SECONDS
  say "== 1. GPUs and packages =="
  nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv
  pip install -q "transformers>=4.49,<6" "accelerate>=0.34" "datasets>=2.19" "qwen-vl-utils>=0.0.8" \
      "sentencepiece>=0.2" pytest 2>&1 | grep -v "^\s*$" | tail -n 3
  python - <<'PY' || exit 1
import torch, transformers, datasets
from csc_vlm.vlm import resolve_dtype
n = torch.cuda.device_count()
print("torch", torch.__version__, "cuda", torch.version.cuda, "| transformers", transformers.__version__,
      "| datasets", datasets.__version__, "| GPUs", n)
assert n >= 1, "no GPU: Settings -> Accelerator -> GPU T4 x2"
print("auto dtype on this GPU:", resolve_dtype("auto", "cuda"))
PY
  say "== 2. tests + self-checks (CPU) =="
  python -m pytest tests/ -q -p no:cacheprovider 2>&1 | tail -n 2 || echo "  [warn] some tests failed (see above); continuing"
  for s in run_vqa_forward run_m3_contrast run_attack; do
    python scripts/$s.py --self-check > "$L/selfcheck_$s.txt" 2>&1 && echo "  $s: ALL PASS" \
      || { echo "[FAIL] $s self-check"; tail -n 20 "$L/selfcheck_$s.txt"; exit 1; }
  done
  say "== 3. models (~36 GB into $HF_HOME) =="
  mkdir -p "$HF_HOME"
  df -h "$HF_HOME" "$OUT" 2>/dev/null | sed 's/^/  /'
  FREE_GB=$(( $(df -Pk "$HF_HOME" | awk 'NR==2 {print $4}') / 1048576 ))
  if [ "$FREE_GB" -lt 40 ]; then
    echo "  [warn] only ${FREE_GB} GB free for models (need ~36 GB + data). If a download fails with 'No space left',"
    echo "         set HF_HOME to a larger disk, or run the LLaVA part (full-a) and Qwen part (full-b) in separate sessions."
  fi
  python - <<'PY' || exit 1
from huggingface_hub import snapshot_download as s
skip = ["*.bin", "*.pt", "*.pth", "*.h5", "*.msgpack", "*.onnx"]
s("llava-hf/llava-1.5-7b-hf", ignore_patterns=skip)
s("mucai/llava-v1.5-7b-m3", allow_patterns=["*.safetensors", "*.json"])
s("Qwen/Qwen2.5-VL-3B-Instruct", ignore_patterns=skip)
print("MODELS OK")
PY
  say "== 4. POPE + GQA =="
  python scripts/prepare_vqa_data.py > "$L/prepare_vqa.txt" 2>&1 || { tail -n 20 "$L/prepare_vqa.txt"; exit 1; }
  grep "^\[ok\]" "$L/prepare_vqa.txt" | sed 's/^/  /'
  python scripts/prepare_vqa_data.py --check > "$L/prepare_vqa_check.txt" 2>&1 \
    || { tail -n 20 "$L/prepare_vqa_check.txt"; echo "[FAIL] POPE/GQA not usable offline"; exit 1; }
  tail -n 2 "$L/prepare_vqa_check.txt"
  touch "$L/setup_ok"                                   # POPE/GQA + models ready: the main run can start
  build_vg
  df -h /tmp "$OUT" 2>/dev/null | sed 's/^/  /'
  say "SETUP DONE in $(( (SECONDS - T0) / 60 )) min -> next: !bash scripts/kaggle/step3_kaggle.sh pilot"
  ;;

pilot)
  need_setup; T0=$SECONDS
  say "== pilot: LLaVA (GPU 0) | LLaVA-M3 (GPU 1), then Qwen-3B =="
  lane 0 llava 1 & P0=$!
  lane 1 llava-m3 1 & P1=$!
  wait $P0 $P1
  vqa 0 qwen-3b pope:hf pope 1 "$DT" 0
  retry_failed; RC=$?
  say "PILOT FINISHED in $(( (SECONDS - T0) / 60 )) min (exit $RC) -> next: !bash scripts/kaggle/step3_kaggle.sh pack"
  exit $RC
  ;;

full-a)
  need_setup; T0=$SECONDS
  say "== full A: LLaVA (GPU 0) | LLaVA-M3 (GPU 1): POPE, VG, GQA =="
  lane 0 llava 0 & P0=$!
  lane 1 llava-m3 0 & P1=$!
  wait $P0 $P1
  retry_failed; RC=$?
  say "FULL-A FINISHED in $(( (SECONDS - T0) / 60 )) min (exit $RC) -> pack"
  exit $RC
  ;;

full-b)
  need_setup; T0=$SECONDS
  say "== full B: Qwen-3B POPE (GPU 0) | Qwen-3B GQA (GPU 1) =="
  vqa 0 qwen-3b pope:hf pope 0 "$DT" 0 & P0=$!
  vqa 1 qwen-3b gqa:hf:4000 gqa 0 "$DT" 0 & P1=$!
  wait $P0 $P1
  retry_failed; RC=$?
  say "FULL-B FINISHED in $(( (SECONDS - T0) / 60 )) min (exit $RC) -> pack"
  exit $RC
  ;;

setup-vg)
  build_vg || exit 1
  ;;

vg|vg-pilot)
  need_setup; T0=$SECONDS
  [ -f data/vg_inventory/labels.json ] || { echo "[FAIL] no VG inventory: run setup-vg first"; exit 1; }
  P=0; [ "$MODE" == "vg-pilot" ] && P=1
  say "== VG packing only: LLaVA (GPU 0) | LLaVA-M3 (GPU 1) =="
  vg 0 llava $P "$DT" 0 & P0=$!
  vg 1 llava-m3 $P "$DT" 0 & P1=$!
  wait $P0 $P1
  retry_failed; RC=$?
  say "VG FINISHED in $(( (SECONDS - T0) / 60 )) min (exit $RC) -> pack"
  exit $RC
  ;;

task)
  need_setup; M=${2:?model}; K=${3:?pope|gqa|vg}; P=0; [ "${4:-}" == "pilot" ] && P=1
  case "$K" in
    pope) vqa 0 "$M" pope:hf pope $P "$DT" 0 ;;
    gqa)  vqa 0 "$M" gqa:hf:4000 gqa $P "$DT" 0 ;;
    vg)   vg 0 "$M" $P "$DT" 0 ;;
    *) echo "unknown task kind $K"; exit 1 ;;
  esac
  retry_failed; exit $?
  ;;

status)
  for f in "$L"/*.log; do [ -f "$f" ] && { echo "--- $f"; tail -n 3 "$f"; }; done
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null
  ;;

pack)
  STAMP=$(date +%Y%m%d_%H%M)
  D=step3_results_$STAMP
  mkdir -p "$D"
  for KIND in pope gqa; do
    for SUF in "" _pilot; do
      FILES=$(ls runs_vqa/*_${KIND}${SUF}/vqa_forward.json 2>/dev/null || true)
      [ -n "$FILES" ] && { python scripts/analyze_vqa_forward.py $FILES --out "$D/${KIND}${SUF}_gates.txt" \
          > /dev/null 2>"$D/${KIND}${SUF}_gates.err" && echo "  wrote $D/${KIND}${SUF}_gates.txt" \
          || echo "  [warn] analysis failed: $D/${KIND}${SUF}_gates.err"; }
    done
  done
  for SUF in "" _pilot; do
    V=runs_m3/llava_vg${SUF}/contrast_results.json; M=runs_m3/llava-m3_vg${SUF}/contrast_results.json
    [ -f "$V" ] && [ -f "$M" ] && { python scripts/analyze_m3_contrast.py --vanilla "$V" --m3 "$M" \
        --out "$D/vg${SUF}_packing.txt" > /dev/null 2>"$D/vg${SUF}_packing.err" && echo "  wrote $D/vg${SUF}_packing.txt" \
        || echo "  [warn] analysis failed: $D/vg${SUF}_packing.err"; }
  done
  { echo "CSC-VLM Step 3 (forward only) on Kaggle 2x T4"; echo "commit: $(git rev-parse HEAD 2>/dev/null)"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null
    python -c "import torch, transformers, datasets; print('torch', torch.__version__, 'transformers', transformers.__version__, 'datasets', datasets.__version__)" 2>/dev/null
  } > "$D/RUN_INFO.txt"
  # JSON results + logs + VG labels; the per-item reads (*.npz) stay in runs_*/ (download separately if needed)
  tar -czf "$OUT/$D.tar.gz" --exclude='*.npz' --exclude='*.npy' \
      $(ls -d runs_vqa runs_m3 runs_preflight "$L" data/vg_inventory/labels.json "$D" 2>/dev/null)
  ls -lh "$OUT/$D.tar.gz"
  echo "download from the notebook's Output panel: $D.tar.gz"
  ;;

*)
  sed -n '2,16p' "$0"
  ;;
esac

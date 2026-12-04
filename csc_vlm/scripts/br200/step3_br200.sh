#!/bin/bash
# step3_br200.sh  --  STEP 3 on Big Red 200 (forward only: yes/no VQA readout + VG packing geometry)
#
# Run on a LOGIN node (internet needed for 'setup'), from anywhere:
#   bash scripts/br200/step3_br200.sh setup    # code check, models, POPE/GQA, VG inventory, BR200 job copies
#   bash scripts/br200/step3_br200.sh pilot    # GPU gate -> pilot (5 tasks: POPE x 3 models, VG x 2), ~1 h
#   bash scripts/br200/step3_br200.sh status   # queue + last lines of each log
#   bash scripts/br200/step3_br200.sh pack     # analyses + one tar.gz to send back (works for pilot or full)
#   bash scripts/br200/step3_br200.sh full     # ONLY after the pilot has been reviewed: all 8 tasks
#
# Paths/account follow the v3.3 M3 run (br200_scripts/setup_all.sh); override with env vars if needed.
set -eo pipefail
R=${CSC_ROOT:-/N/slate/shdipu/csc_vlm_br200}
C=${CSC_CODE:-$R/VLM-SUPERPOSITION-INITIAL/csc_vlm}
CONDA_SH=${CSC_CONDA_SH:-/N/slate/shdipu/miniforge3/etc/profile.d/conda.sh}
ENV=${CSC_ENV:-csc_vlm_br200}
ACCT=${CSC_ACCOUNT:-r02230}
export HF_HOME=${HF_HOME:-/N/slate/shdipu/hf_home}
export CONDA_PKGS_DIRS=${CONDA_PKGS_DIRS:-/N/slate/shdipu/conda_pkgs}
S=$R/br200_run_vqa.slurm
G=$R/gate_step3.sh
MODE=${1:-help}

source "$CONDA_SH"
conda activate "$ENV"
cd "$C"
mkdir -p logs

case "$MODE" in
setup)
  echo "== 1. code =="
  git log --oneline -3
  [ -f tests/test_step3_vg.py ] || { echo "[FAIL] Step-3 patch not in this checkout (git pull origin p2)"; exit 1; }
  DIRTY=$(git status --short | grep -v '^??' || true)
  [ -z "$DIRTY" ] && echo "REPO CLEAN at $(git rev-parse --short HEAD)" || { echo "[WARN] uncommitted changes:"; echo "$DIRTY"; }
  python -c "import torch, transformers, datasets; print('ENV OK', torch.__version__, transformers.__version__, datasets.__version__)"

  echo "== 2. models (LLaVA + M3 cached in v3.3; Qwen2.5-VL-3B added) =="
  python - <<'PY'
from huggingface_hub import snapshot_download as s
s("llava-hf/llava-1.5-7b-hf", ignore_patterns=["*.bin", "*.pt", "*.pth", "*.h5", "*.msgpack"])
s("mucai/llava-v1.5-7b-m3", allow_patterns=["*.safetensors", "*.json"])
s("Qwen/Qwen2.5-VL-3B-Instruct", ignore_patterns=["*.bin", "*.pt", "*.pth", "*.h5", "*.msgpack"])
print("MODELS OK")
PY

  echo "== 3. POPE + GQA (HF cache) =="
  python scripts/prepare_vqa_data.py
  python scripts/prepare_vqa_data.py --check          # same offline path the compute nodes use

  echo "== 4. Visual Genome inventory (annotation zips streamed; ~600 COCO images) =="
  [ -d coco_download/val2017 ] || echo "[note] coco_download/val2017 missing: every selected image will be downloaded"
  if [ ! -f data/vg_inventory/labels.json ]; then
    python scripts/build_vg_inventory.py --download --vg-root vg_download --coco-images coco_download/val2017 \
           --output data/vg_inventory --n 600
  fi
  python - <<'PY'
import json
m = json.load(open("data/vg_inventory/labels.json", encoding="utf-8"))
print(f"VG OK: {m['n']} images, {len(m['categories'])} concepts, balanced on {m['balance_category']!r}")
PY

  echo "== 5. BR200 job copies (repo untouched) =="
  sed -e "s|^#SBATCH --gres=gpu:1|#SBATCH --gpus-per-node=1\n#SBATCH -A $ACCT\n#SBATCH -p gpu|" \
      -e "s|^source \"\$(conda info --base)/etc/profile.d/conda.sh\"|source $CONDA_SH|" \
      -e "s|^conda activate csc_vlm\$|conda activate $ENV|" \
      scripts/run_vqa.slurm > "$S"
  diff scripts/run_vqa.slurm "$S" || true
  grep -q -- "-A $ACCT" "$S" && grep -q "conda activate $ENV" "$S" || { echo "[FAIL] launcher edit did not apply"; exit 1; }
  cat > "$G" <<GATE
#!/bin/bash
#SBATCH -A $ACCT
#SBATCH -p gpu-debug
#SBATCH --gpus-per-node=1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -J csc_gate3
#SBATCH -o logs/gate3_%j.out
source $CONDA_SH && conda activate $ENV || exit 1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available(); torch.ones(1).cuda(); print('CUDA OK', torch.__version__, torch.version.cuda)" || exit 1
python -m pytest tests/ -q || exit 1
python scripts/run_vqa_forward.py --self-check || exit 1
python scripts/run_m3_contrast.py --self-check || exit 1
python scripts/run_attack.py --self-check || exit 1
echo GATE PASS
GATE
  echo "SETUP DONE -> next: bash scripts/br200/step3_br200.sh pilot"
  ;;

pilot|full)
  [ -f "$S" ] && [ -f "$G" ] || { echo "[FAIL] run 'setup' first"; exit 1; }
  [ -f data/vg_inventory/labels.json ] || { echo "[FAIL] VG inventory missing; run 'setup'"; exit 1; }
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
  GJ=$(sbatch --parsable "$G")
  if [ "$MODE" == "pilot" ]; then
    J=$(PILOT=1 sbatch --parsable --array=0-4 --dependency=afterok:$GJ "$S")
  else
    unset PILOT
    J=$(sbatch --parsable --array=0-7 --dependency=afterok:$GJ "$S")
  fi
  echo "$(date '+%F %T') $MODE gate=$GJ jobs=$J" | tee -a "$R/step3_job_ids.txt"
  squeue -u "$USER"
  ;;

status)
  squeue -u "$USER" || true
  for f in $(ls -t logs/gate3_*.out logs/vqa_*.out 2>/dev/null | head -10); do echo "--- $f"; tail -n 3 "$f"; done
  ;;

pack)
  STAMP=$(date +%Y%m%d_%H%M)
  OUT=$R/step3_results_$STAMP
  mkdir -p "$OUT"
  for KIND in pope gqa; do
    for SUF in "" _pilot; do
      FILES=$(ls runs_vqa/*_${KIND}${SUF}/vqa_forward.json 2>/dev/null || true)
      [ -n "$FILES" ] && python scripts/analyze_vqa_forward.py $FILES --out "$OUT/${KIND}${SUF}_gates.txt" \
          || true
    done
  done
  for SUF in "" _pilot; do
    V=runs_m3/llava_vg${SUF}/contrast_results.json; M=runs_m3/llava-m3_vg${SUF}/contrast_results.json
    [ -f "$V" ] && [ -f "$M" ] && python scripts/analyze_m3_contrast.py --vanilla "$V" --m3 "$M" \
        --out "$OUT/vg${SUF}_packing.txt" || true
  done
  { echo "CSC-VLM Step 3 (forward only) on Big Red 200"; echo "commit: $(git rev-parse HEAD)";
    python -c "import torch, transformers, datasets; print('torch', torch.__version__, 'transformers', transformers.__version__, 'datasets', datasets.__version__)" || true;
    cat "$R/step3_job_ids.txt" 2>/dev/null; } > "$OUT/RUN_INFO.txt"
  cp "$S" "$G" "$OUT/" 2>/dev/null || true
  # JSON results + logs + VG labels; the saved per-item reads (*.npz) are left on slate (large)
  tar -czf "$OUT.tar.gz" --exclude='*.npz' --exclude='*.npy' -C "$C" \
      $(ls -d runs_vqa runs_m3/*vg* runs_preflight/*_vqa logs/gate3_* logs/vqa_* data/vg_inventory/labels.json 2>/dev/null) \
      -C "$R" "$(basename "$OUT")"
  ls -lh "$OUT.tar.gz"
  echo "send back: $OUT.tar.gz"
  ;;

*)
  sed -n '2,12p' "$0"
  ;;
esac

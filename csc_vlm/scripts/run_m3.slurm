#!/bin/bash
# run_m3.slurm  --  pipeline v3.3: learned (M3) vs frozen (vanilla) compression contrast
# Submit from the csc_vlm/ project dir:   sbatch scripts/run_m3.slurm
#
# Array tasks (one GPU each):
#   0  forward-only contrast, vanilla LLaVA-1.5-7B      (bf16, ~0.5-1 h incl. data build)
#   1  forward-only contrast, LLaVA-1.5-7B-M3           (bf16, + ~14 GB checkpoint download)
#   2  patch-leaf attacks, vanilla                       (fp32, pool, keeps 1/4 1/16 1/64; hours)
#   3  patch-leaf attacks, M3                            (fp32)
# Run 0 and 1 first (cheap, decisive for G-PACK); 2 and 3 only if the forward half is clean.
# PILOT=1 for the attacks: 8 images, keeps 1 and 1/16 (gate: converged ~1, failed ~0, pgd_beat ~0).
# Both models use the SAME operator (pool = M3's avg_pool2d after the projector), CONTIGUOUS
# positions and LLaVA's pad-to-square preprocessing. Resubmitting the attack tasks resumes.
#SBATCH --job-name=csc_m3
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/m3_%A_%a.out
#SBATCH --requeue

set -uo pipefail
mkdir -p logs runs_m3 runs_attack runs_preflight
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate csc_vlm
export CUDA_VISIBLE_DEVICES=0

ID=${SLURM_ARRAY_TASK_ID:-0}
MODELS=( llava llava-m3 llava llava-m3 )
MODEL=${MODELS[$ID]}
DS="cocoml:data/coco_multilabel:bottle"
KEEPS="1,0.25,0.0625,0.015625"
NIMG=32
TIME_LIMIT_H=11.5
PILOT=${PILOT:-0}
TAG=$(echo "${MODEL}_${DS}" | tr '/:' '__')

if [ ! -f data/coco_multilabel/labels.json ]; then
  python scripts/build_multilabel_dataset.py --download --output data/coco_multilabel --n 480 \
    || { echo "[FAIL] could not build the multi-label dataset"; exit 1; }
fi

echo "==== self-checks (CPU) ===="
python scripts/run_m3_contrast.py --self-check || { echo "[FAIL] contrast self-check"; exit 1; }

if [ "$ID" -le 1 ]; then
  echo "==== preflight: $MODEL (contiguous positions, pad-square) ===="
  srun python scripts/preflight.py --model "$MODEL" --dataset "$DS" --dtype auto --positions contiguous \
       --pad-square --out "runs_preflight/${MODEL}_m3contrast" \
    || { echo "[FAIL] preflight failed for $MODEL"; exit 1; }
  echo "==== forward-only contrast: $MODEL ===="
  srun python scripts/run_m3_contrast.py --model "$MODEL" --dataset "$DS" --keeps "$KEEPS" \
       --methods pool,drop_random --positions contiguous --dtype auto --out "runs_m3/${TAG}"
  echo "done: runs_m3/${TAG}/contrast_results.json"
  echo "pair:  python scripts/analyze_m3_contrast.py --vanilla runs_m3/llava_${DS//[\/:]/_}/contrast_results.json --m3 runs_m3/llava-m3_${DS//[\/:]/_}/contrast_results.json"
else
  python scripts/run_attack.py --self-check || { echo "[FAIL] attack self-check"; exit 1; }
  echo "==== gradient preflight: $MODEL fp32 ===="
  srun python scripts/preflight.py --model "$MODEL" --dataset "$DS" --dtype float32 --grad \
       --positions contiguous --pad-square --out "runs_preflight/${MODEL}_grad_m3" \
    || { echo "[FAIL] gradient preflight failed for $MODEL"; exit 1; }
  if [ "$PILOT" == "1" ]; then NIMG=8; KEEPS="1,0.0625"; TAG="${TAG}_pilot"; fi
  echo "==== patch-leaf attacks: $MODEL keeps=$KEEPS n=$NIMG ===="
  srun python scripts/run_attack.py --model "$MODEL" --dataset "$DS" --dtype float32 --leaf patch \
       --modes free,thr,thrq --methods pool --selections frozen --keeps "$KEEPS" --n-images "$NIMG" \
       --positions contiguous --pad-square --time-limit-hours "$TIME_LIMIT_H" \
       --out "runs_attack/${TAG}_patch"
  echo "done: runs_attack/${TAG}_patch/{attack_results.json,attack_summary.txt}"
fi

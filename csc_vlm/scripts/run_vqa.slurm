#!/bin/bash
# run_vqa.slurm  --  STEP 3 (forward only): yes/no VQA readout + packing geometry  [written in Step 2]
# Submit from csc_vlm/ AFTER Step 2 is merged and the data is cached:
#
#   python scripts/prepare_vqa_data.py && python scripts/prepare_vqa_data.py --check   # login node, internet
#   python scripts/build_vg_inventory.py --download --coco-images coco_download/val2017 \
#          --output data/vg_inventory --n 600     # login node: VG annotation zips (streamed, low RAM)
#                                                 # + ~600 COCO images, the missing ones fetched one by one
# On Big Red 200 all of this (data, gate, pilot, full run, packing) is driven by scripts/br200/step3_br200.sh.
#   sbatch --array=0-4 --export=ALL,PILOT=1 scripts/run_vqa.slurm         # pilot: 900 items (~50 images, all 3 POPE splits) / keeps 1, 1/16
#   python scripts/analyze_vqa_forward.py runs_vqa/*_pope_pilot/vqa_forward.json
#   sbatch --array=0-7 scripts/run_vqa.slurm                              # full job
#   python scripts/analyze_vqa_forward.py runs_vqa/llava_pope/vqa_forward.json \
#          runs_vqa/llava-m3_pope/vqa_forward.json runs_vqa/qwen-3b_pope/vqa_forward.json --out runs_vqa/pope_gates.txt
#   python scripts/analyze_m3_contrast.py --vanilla runs_m3/llava_vg/contrast_results.json \
#          --m3 runs_m3/llava-m3_vg/contrast_results.json --out runs_m3/vg_packing.txt
#
# Tasks (one GPU each; bf16, forward only):
#   0 vanilla LLaVA-1.5-7B  POPE (all 3 splits)     contiguous positions + pad-square (as the M3 contrast)
#   1 LLaVA-1.5-7B-M3       POPE                    contiguous + pad-square
#   2 Qwen2.5-VL-3B         POPE                    original positions (mrope), processor preprocessing
#   3 vanilla LLaVA         VG inventory packing    run_m3_contrast.py --block-proj 128
#   4 LLaVA-M3              VG inventory packing
#   5-7 the three models on GQA yes/no (testdev_balanced, capped at 4000 items)
# Cluster-specific lines (account, partition, conda env) are edited by your launcher copy, as for run_m3.slurm.
#SBATCH --job-name=csc_vqa
#SBATCH --array=0-7
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/vqa_%A_%a.out
#SBATCH --requeue

set -uo pipefail
mkdir -p logs runs_vqa runs_m3 runs_preflight
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate csc_vlm
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}

ID=${SLURM_ARRAY_TASK_ID:-0}
PILOT=${PILOT:-0}
MODELS=( llava llava-m3 qwen-3b llava llava-m3 llava llava-m3 qwen-3b )
DATA=( pope:hf pope:hf pope:hf vg vg gqa:hf:4000 gqa:hf:4000 gqa:hf:4000 )
DNAME=( pope pope pope vg vg gqa gqa gqa )
MODEL=${MODELS[$ID]}
DS=${DATA[$ID]}
if [ "$MODEL" == "qwen-3b" ]; then POS="--positions original"; else POS="--positions contiguous --pad-square"; fi
TAG="${MODEL}_${DNAME[$ID]}"
KEEPS="1,0.25,0.0625,0.015625"
EXTRA=""
if [ "$PILOT" == "1" ]; then TAG="${TAG}_pilot"; KEEPS="1,0.0625"; EXTRA="--max-items 900 --n-monitor 360"; fi

echo "==== self-checks (CPU) ===="
python scripts/run_vqa_forward.py --self-check || { echo "[FAIL] vqa self-check"; exit 1; }
python scripts/run_m3_contrast.py --self-check || { echo "[FAIL] contrast self-check"; exit 1; }

if [ "$DS" == "vg" ]; then
  [ -f data/vg_inventory/labels.json ] || { echo "[FAIL] build data/vg_inventory first (see header)"; exit 1; }
  VGK=$KEEPS
  echo "==== packing geometry on the VG inventory: $MODEL ===="
  srun python scripts/run_m3_contrast.py --model "$MODEL" --dataset cocoml:data/vg_inventory:bottle \
       --keeps "$VGK" --methods pool,drop_random --positions contiguous --dtype auto --block-proj 128 \
       --out "runs_m3/${TAG}"
  echo "done: runs_m3/${TAG}/contrast_results.json"
else
  echo "==== preflight: $MODEL on $DS ===="
  srun python scripts/preflight.py --model "$MODEL" --dataset "$DS" --dtype auto $POS \
       --out "runs_preflight/${TAG}_vqa" || { echo "[FAIL] preflight"; exit 1; }
  echo "==== forward readout: $MODEL on $DS ===="
  srun python scripts/run_vqa_forward.py --model "$MODEL" --dataset "$DS" --keeps "$KEEPS" \
       --methods pool,drop_random --dtype auto $POS $EXTRA --out "runs_vqa/${TAG}"
  echo "done: runs_vqa/${TAG}/vqa_forward.json"
fi

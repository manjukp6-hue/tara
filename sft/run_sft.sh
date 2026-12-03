#!/usr/bin/env bash
# ==============================================================================
# TARA Autonomous SFT Runner — Colab & Kaggle Dual Support
# 100% Standalone Execution - Isolated from Pretraining Pipelines
# ==============================================================================

set -euo pipefail

echo "=============================================================================="
echo "  TARA AUTONOMOUS SFT RUNNER (COLAB & KAGGLE CLOUD ACCELERATION)"
echo "=============================================================================="

# 1. Environment Auto-Detection
IS_COLAB=0
IS_KAGGLE=0

if [ -d "/kaggle/working" ]; then
    IS_KAGGLE=1
    PLATFORM="Kaggle"
    WORK_DIR="/kaggle/working"
    OUTPUT_DIR="/kaggle/working/sft_checkpoints"
    DATA_DIR="/kaggle/working/datasets"
elif [ -d "/content" ]; then
    IS_COLAB=1
    PLATFORM="Google Colab"
    WORK_DIR="/content"
    OUTPUT_DIR="/content/sft_checkpoints"
    DATA_DIR="/content/datasets"
else
    PLATFORM="Standalone Linux Host"
    WORK_DIR="$(pwd)"
    OUTPUT_DIR="storage/models/sft_checkpoints"
    DATA_DIR="storage/datasets"
fi

echo "[PLATFORM] Detected: $PLATFORM"
echo "[WORKSPACE] Working directory: $WORK_DIR"
echo "[OUTPUT] SFT Checkpoints: $OUTPUT_DIR"

# 2. Hardware Inspection & VRAM Adaptation
GPU_MEM_MB=0
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "------------------------------------------------------------------------------"
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true
    GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo "0")
    echo "------------------------------------------------------------------------------"
fi

if [ -n "$GPU_MEM_MB" ] && [ "$GPU_MEM_MB" -ge 35000 ] 2>/dev/null; then
    # A100 / H100 (40GB / 80GB)
    BATCH_SIZE=1
    GRAD_ACCUM=8
    MAX_SEQ_LEN=2048
elif [ -n "$GPU_MEM_MB" ] && [ "$GPU_MEM_MB" -ge 14000 ] 2>/dev/null; then
    # Tesla T4 / P100 / L4 (15GB - 24GB, Standard Colab & Kaggle)
    BATCH_SIZE=1
    GRAD_ACCUM=16
    MAX_SEQ_LEN=1024
elif [ -n "$GPU_MEM_MB" ] && [ "$GPU_MEM_MB" -ge 7000 ] 2>/dev/null; then
    # 8GB VRAM
    BATCH_SIZE=1
    GRAD_ACCUM=16
    MAX_SEQ_LEN=512
else
    # Low-spec / CPU fallback
    BATCH_SIZE=1
    GRAD_ACCUM=32
    MAX_SEQ_LEN=256
fi

# Auto-install bitsandbytes for 8-bit AdamW on Colab / Kaggle
if [ "$IS_COLAB" -eq 1 ] || [ "$IS_KAGGLE" -eq 1 ]; then
    python3 -c "import bitsandbytes" 2>/dev/null || pip install -q bitsandbytes || true
fi

# 3. Environment Variables
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export HF_DATASET_REPO="${HF_DATASET_REPO:-manjukp6/tara_sft_v1}"
export HF_MODEL_REPO="${HF_MODEL_REPO:-manjukp6/tara}"

# 4. Checkpoint Selection: Check Resume Folder First; Only on Fresh Start Check Pretraining Folders
BASE_MODEL_DIR="${1:-${BASE_MODEL:-}}"

HAS_RESUME=0
CHECK_RESUME_CMD="
import sys, os
sys.path.insert(0, '$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)')
from sft_train import resolve_highest_sft_checkpoint
step, path = resolve_highest_sft_checkpoint(
    local_output_dir='$OUTPUT_DIR',
    gdrive_dir='/content/drive/MyDrive/tara_sft_checkpoints' if os.path.exists('/content/drive/MyDrive') else None,
    hf_repo='$HF_MODEL_REPO',
    hf_token='${HF_TOKEN:-}'
)
if step > 0 and path:
    print(path)
"
RESUME_CHECKPOINT_DIR=$(python3 -c "$CHECK_RESUME_CMD" 2>/dev/null | tail -n1 || true)

if [ -n "$RESUME_CHECKPOINT_DIR" ] && [ -d "$RESUME_CHECKPOINT_DIR" ]; then
    echo "[CHECKPOINT PRIORITY] Found existing SFT resume checkpoint: $RESUME_CHECKPOINT_DIR"
    echo "[CHECKPOINT PRIORITY] Resuming from SFT checkpoint. Pretraining folders bypassed."
    BASE_MODEL_DIR="$RESUME_CHECKPOINT_DIR"
    HAS_RESUME=1
fi

if [ "$HAS_RESUME" -eq 0 ]; then
    echo "[CHECKPOINT PRIORITY] No existing SFT resume checkpoint found. Starting fresh training."
    echo "[CHECKPOINT PRIORITY] Checking pretraining folders for highest/best base checkpoint..."
    if [ -z "$BASE_MODEL_DIR" ] || [ ! -f "$BASE_MODEL_DIR/config.json" ]; then
        RESOLVE_CMD="
import sys
sys.path.insert(0, '$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)')
from sft_train import resolve_highest_base_checkpoint
step, path = resolve_highest_base_checkpoint(
    hf_repo='$HF_MODEL_REPO',
    hf_token='${HF_TOKEN:-}',
    target_work_dir='$WORK_DIR'
)
print(path)
"
        RESOLVED_DIR=$(python3 -c "$RESOLVE_CMD" 2>/dev/null | tail -n1)
        if [ -n "$RESOLVED_DIR" ] && [ -f "$RESOLVED_DIR/config.json" ]; then
            BASE_MODEL_DIR="$RESOLVED_DIR"
        elif [ -d "storage/models/tara_candidate_v1" ]; then
            BASE_MODEL_DIR="storage/models/tara_candidate_v1"
        fi
    fi
fi

echo "[BASE MODEL] Selected checkpoint: $BASE_MODEL_DIR"

# 5. SFT Dataset Configuration (JIT Single-Shard Streaming & Local Fallback)
if [ -d "$DATA_DIR" ] && [ -n "$(ls -A "$DATA_DIR" 2>/dev/null)" ]; then
    echo "[DATASET] Using local SFT dataset directory: $DATA_DIR"
else
    echo "[DATASET] Local data directory is empty or absent ($DATA_DIR)."
    echo "[DATASET] JIT single-shard streaming will fetch shards on demand from Hugging Face ($HF_DATASET_REPO)."
fi

# 6. Execute Isolated SFT Optimization Loop
SFT_STEPS="${MAX_STEPS:-15000}"
LR="${LR:-2e-5}"
DOMAIN_WEIGHTS="${DOMAIN_WEIGHTS:-02_code_algorithmic_logic:0.15,01_math_scientific_reasoning:0.15,12_planning_reasoning_traces:0.12,04_linguistics_multilingual:0.12,03_natural_sciences_stem:0.08,05_philosophy_cognitive_ethics:0.06,06_social_historical_knowledge:0.06,07_engineering_systems_infra:0.06,08_commonsense_world_model:0.05,10_multimodal_vision:0.05,09_multimodal_audio:0.04,11_tool_use_execution_chains:0.04,13_debugging_self_correction:0.04,sft:0.04}"
PROMOTED_DIR="${SFT_PROMOTED_DIR:-storage/models/tara_promoted_sft_v1}"

RESUME_FLAG=""
if [ "$HAS_RESUME" -eq 1 ] || [ "${SFT_RESUME:-false}" = "true" ]; then
    RESUME_FLAG="--resume"
fi

CONTINUE_FLAG=""
if [ "${SFT_CONTINUE:-false}" = "true" ]; then
    CONTINUE_FLAG="--continue-sft"
fi

echo "=============================================================================="
echo "  STARTING SUPERVISED FINE-TUNING PIPELINE (SFT)"
echo "  Batch Size: $BATCH_SIZE | Grad Accum: $GRAD_ACCUM | Max Steps: $SFT_STEPS"
echo "  Sequence Length: $MAX_SEQ_LEN | Learning Rate: $LR"
echo "  Promoted Target: $PROMOTED_DIR"
echo "=============================================================================="

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/sft_train.py"

python3 -u "$SCRIPT_PATH" \
    --model-dir "$BASE_MODEL_DIR" \
    --data-dir "$DATA_DIR" \
    --hf-dataset-repo "$HF_DATASET_REPO" \
    --output-dir "$OUTPUT_DIR" \
    --promoted-dir "$PROMOTED_DIR" \
    --hf-repo "$HF_MODEL_REPO" \
    ${HF_TOKEN:+--hf-token "$HF_TOKEN"} \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --lr "$LR" \
    --max-steps "$SFT_STEPS" \
    --max-seq-len "$MAX_SEQ_LEN" \
    --checkpoint-interval 100 \
    --probe-interval 50 \
    --benchmark-interval 50 \
    --domain-weights "$DOMAIN_WEIGHTS" \
    --gradient-checkpointing \
    --optimizer auto \
    ${RESUME_FLAG} \
    ${CONTINUE_FLAG}

echo "=============================================================================="
echo "  TARA SFT TRAINING PIPELINE COMPLETED SUCCESSFULLY!"
echo "=============================================================================="

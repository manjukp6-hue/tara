#!/usr/bin/env bash
# =============================================================================
# TARA Neural Model — JAX TPU SFT Launcher
# =============================================================================
# Auto-detects Colab / Kaggle / Standalone.
# All paths and hyperparameters from environment variables.
# No hardcoded values.
# =============================================================================

set -euo pipefail

export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"
if [ "${TPU_PROCESS_ADDRESSES:-}" = "local" ]; then
    unset TPU_PROCESS_ADDRESSES
fi
unset CLOUD_TSK_ID 2>/dev/null || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------------------------
# Platform detection
# ---------------------------------------------------------------------------
if [ -d "/content" ]; then
    PLATFORM="colab"
    DEFAULT_OUTPUT_DIR="/content/tpu_nural_sft"
    DEFAULT_DATA_DIR="/content/datasets"
    DEFAULT_MODEL_DIR="/content/base_model"
elif [ -d "/kaggle/working" ]; then
    PLATFORM="kaggle"
    DEFAULT_OUTPUT_DIR="/kaggle/working/tpu_nural_sft"
    DEFAULT_DATA_DIR="/kaggle/working/datasets"
    DEFAULT_MODEL_DIR="/kaggle/working/base_model"
else
    PLATFORM="standalone"
    DEFAULT_OUTPUT_DIR="storage/models/tpu_nural_sft"
    DEFAULT_DATA_DIR="storage/datasets"
    DEFAULT_MODEL_DIR="storage/models/base"
fi

# ---------------------------------------------------------------------------
# Config from env vars (positional args as fallback)
# ---------------------------------------------------------------------------
MODEL_DIR="${SFT_MODEL_DIR:-${1:-$DEFAULT_MODEL_DIR}}"
DATA_DIR="${SFT_DATA_DIR:-${2:-$DEFAULT_DATA_DIR}}"
OUTPUT_DIR="${SFT_OUTPUT_DIR:-${3:-$DEFAULT_OUTPUT_DIR}}"
MAX_STEPS="${SFT_MAX_STEPS:-${4:-15000}}"
BATCH_SIZE="${SFT_BATCH_SIZE:-${5:-8}}"
GRAD_ACCUM="${SFT_GRAD_ACCUM:-64}"
LR="${SFT_LR:-2e-5}"
MAX_SEQ_LEN="${SFT_MAX_SEQ_LEN:-2048}"
CKPT_INTERVAL="${SFT_CKPT_INTERVAL:-100}"
PROBE_INTERVAL="${SFT_PROBE_INTERVAL:-50}"
BENCHMARK_INTERVAL="${SFT_BENCHMARK_INTERVAL:-50}"
RESUME="${SFT_RESUME:-false}"
BENCHMARK_FILE="${SFT_BENCHMARK_FILE:-}"

# Domain weights across all 14 canonical domains (Zero domains dropped)
DOMAIN_WEIGHTS="${SFT_DOMAIN_WEIGHTS:-02_code_algorithmic_logic:0.15,01_math_scientific_reasoning:0.15,12_planning_reasoning_traces:0.12,04_linguistics_multilingual:0.12,03_natural_sciences_stem:0.08,05_philosophy_cognitive_ethics:0.06,06_social_historical_knowledge:0.06,07_engineering_systems_infra:0.06,08_commonsense_world_model:0.05,10_multimodal_vision:0.05,09_multimodal_audio:0.04,11_tool_use_execution_chains:0.04,13_debugging_self_correction:0.04,sft:0.04}"

# HF credentials from env (never hardcoded)
HF_REPO="${HF_REPO:-${HF_MODEL_REPO:-manjukp6/tara}}"
HF_TOKEN="${HF_TOKEN:-}"
HF_DATASET_REPO="${HF_DATASET_REPO:-manjukp6/tara_sft_v1}"

# ---------------------------------------------------------------------------
# Dependency check
# ---------------------------------------------------------------------------
check_dep() {
    python3 -c "import $1" 2>/dev/null && return 0
    echo "[WARN] Python package '$1' not found. Installing..."
    pip install -q "$2"
}

check_dep jax "jax[tpu] -f https://storage.googleapis.com/jax-releases/libtpu_releases.html"
check_dep optax "optax"
check_dep tokenizers "tokenizers"
check_dep safetensors "safetensors"
check_dep huggingface_hub "huggingface_hub"
check_dep pyarrow "pyarrow"

# ---------------------------------------------------------------------------
# Checkpoint Selection: Check Resume Folder First; Only on Fresh Start Check Pretraining Folders
# ---------------------------------------------------------------------------
HAS_RESUME=0
RESUME_PATH_FILE="/tmp/tara_sft_resume_path_$$.txt"
rm -f "$RESUME_PATH_FILE"
CHECK_RESUME_CMD="
import sys, os
sys.path.insert(0, '$SCRIPT_DIR')
from sft_train_tpu import resolve_highest_sft_checkpoint
step, path = resolve_highest_sft_checkpoint(
    local_output_dir='$OUTPUT_DIR',
    gdrive_dir='/content/drive/MyDrive/tpu_nural_sft' if os.path.exists('/content/drive/MyDrive') else None,
    hf_repo='${HF_REPO:-manjukp6/tara}',
    hf_token='${HF_TOKEN:-}'
)
if step > 0 and path:
    with open('$RESUME_PATH_FILE', 'w') as f:
        f.write(path)
"
python3 -c "$CHECK_RESUME_CMD" || true
RESUME_CHECKPOINT_DIR=""
if [ -f "$RESUME_PATH_FILE" ]; then
    RESUME_CHECKPOINT_DIR="$(cat "$RESUME_PATH_FILE")"
    rm -f "$RESUME_PATH_FILE"
fi

if [ -n "$RESUME_CHECKPOINT_DIR" ] && [ -d "$RESUME_CHECKPOINT_DIR" ]; then
    echo "[CHECKPOINT PRIORITY] Found existing SFT resume checkpoint: $RESUME_CHECKPOINT_DIR"
    echo "[CHECKPOINT PRIORITY] Resuming from SFT checkpoint. Pretraining folders bypassed."
    MODEL_DIR="$RESUME_CHECKPOINT_DIR"
    HAS_RESUME=1
fi

if [ "$HAS_RESUME" -eq 0 ]; then
    echo "[CHECKPOINT PRIORITY] No existing SFT resume checkpoint found. Starting fresh training."
    echo "[CHECKPOINT PRIORITY] Checking pretraining folders for highest/best base checkpoint..."
    if [ ! -f "${MODEL_DIR}/config.json" ] || [ ! -f "${MODEL_DIR}/tokenizer.json" ]; then
        WORK_PARENT="$(dirname "$OUTPUT_DIR")"
        BASE_PATH_FILE="/tmp/tara_sft_base_path_$$.txt"
        rm -f "$BASE_PATH_FILE"
        RESOLVE_CMD="
import sys
sys.path.insert(0, '$SCRIPT_DIR')
from sft_train_tpu import resolve_highest_base_checkpoint
step, path = resolve_highest_base_checkpoint(
    hf_repo='${HF_REPO:-manjukp6/tara}',
    hf_token='${HF_TOKEN:-}',
    target_work_dir='$WORK_PARENT'
)
if path:
    with open('$BASE_PATH_FILE', 'w') as f:
        f.write(path)
"
        python3 -c "$RESOLVE_CMD" || true
        RESOLVED_DIR=""
        if [ -f "$BASE_PATH_FILE" ]; then
            RESOLVED_DIR="$(cat "$BASE_PATH_FILE")"
            rm -f "$BASE_PATH_FILE"
        fi
        if [ -n "$RESOLVED_DIR" ] && [ -f "$RESOLVED_DIR/config.json" ]; then
            MODEL_DIR="$RESOLVED_DIR"
            echo "[BASE MODEL] Dynamically resolved base checkpoint to: ${MODEL_DIR}"
        fi
    fi
fi

if [ ! -f "${MODEL_DIR}/config.json" ]; then
    echo "[ERROR] config.json not found in MODEL_DIR: ${MODEL_DIR}"
    echo "        Set SFT_MODEL_DIR to a valid checkpoint directory."
    exit 1
fi

if [ ! -f "${MODEL_DIR}/tokenizer.json" ]; then
    echo "[ERROR] tokenizer.json not found in MODEL_DIR: ${MODEL_DIR}"
    echo "        Set SFT_MODEL_DIR to a valid checkpoint directory."
    exit 1
fi

# ---------------------------------------------------------------------------
# Dataset Streaming
# ---------------------------------------------------------------------------
echo "[Dataset] JIT Multi-Domain streaming active from: ${DATA_DIR}"

# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------
echo "=============================================================="
echo "  TARA Neural Model — JAX TPU SFT"
echo "  Platform    : ${PLATFORM}"
echo "  Model Dir   : ${MODEL_DIR}"
echo "  Data Dir    : ${DATA_DIR}"
echo "  Output Dir  : ${OUTPUT_DIR}"
echo "  Max Steps   : ${MAX_STEPS}  |  Batch: ${BATCH_SIZE}  |  LR: ${LR}"
echo "  Grad Accum  : ${GRAD_ACCUM}  |  Max Seq Len: ${MAX_SEQ_LEN}"
echo "  Domain Wts  : ${DOMAIN_WEIGHTS}"
echo "  HF Repo     : ${HF_REPO:-<not set>}"
echo "  Dataset Repo: ${HF_DATASET_REPO:-<not set>}"
echo "=============================================================="

mkdir -p "${OUTPUT_DIR}"

# ---------------------------------------------------------------------------
# Build optional args
# ---------------------------------------------------------------------------
RESUME_FLAG=""
if [ "$HAS_RESUME" -eq 1 ] || [ "${RESUME}" = "true" ]; then
    RESUME_FLAG="--resume"
fi

PROMOTED_DIR="${SFT_PROMOTED_DIR:-storage/models/tara_promoted_sft_v1}"
CONTINUE_FLAG=""
if [ "${SFT_CONTINUE:-false}" = "true" ]; then
    CONTINUE_FLAG="--continue-sft"
fi

HF_REPO_ARG=""
if [ -n "${HF_REPO}" ]; then
    HF_REPO_ARG="--hf-repo ${HF_REPO}"
fi

HF_TOKEN_ARG=""
if [ -n "${HF_TOKEN}" ]; then
    HF_TOKEN_ARG="--hf-token ${HF_TOKEN}"
fi

HF_DATASET_ARG=""
if [ -n "${HF_DATASET_REPO}" ]; then
    HF_DATASET_ARG="--hf-dataset-repo ${HF_DATASET_REPO}"
fi

BENCHMARK_FILE_ARG=""
if [ -n "${BENCHMARK_FILE}" ] && [ -f "${BENCHMARK_FILE}" ]; then
    BENCHMARK_FILE_ARG="--benchmark-file ${BENCHMARK_FILE}"
fi

# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------
python3 "${SCRIPT_DIR}/sft_train_tpu.py" \
    --model-dir            "${MODEL_DIR}"            \
    --data-dir             "${DATA_DIR}"             \
    --output-dir           "${OUTPUT_DIR}"           \
    --promoted-dir         "${PROMOTED_DIR}"         \
    --max-steps            "${MAX_STEPS}"            \
    --batch-size           "${BATCH_SIZE}"           \
    --grad-accum           "${GRAD_ACCUM}"           \
    --lr                   "${LR}"                   \
    --max-seq-len          "${MAX_SEQ_LEN}"          \
    --checkpoint-interval  "${CKPT_INTERVAL}"        \
    --probe-interval       "${PROBE_INTERVAL}"       \
    --benchmark-interval   "${BENCHMARK_INTERVAL}"   \
    --domain-weights       "${DOMAIN_WEIGHTS}"       \
    ${RESUME_FLAG}                                   \
    ${CONTINUE_FLAG}                                 \
    ${HF_REPO_ARG}                                   \
    ${HF_TOKEN_ARG}                                  \
    ${HF_DATASET_ARG}                                \
    ${BENCHMARK_FILE_ARG}

echo "=============================================================="
echo "  SFT TPU Training complete."
echo "  Checkpoint: ${OUTPUT_DIR}"
echo "=============================================================="

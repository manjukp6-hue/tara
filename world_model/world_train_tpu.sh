#!/usr/bin/env bash
# =============================================================================
# TARA World Model — JAX TPU Pretraining Launcher
# =============================================================================
# Auto-detects Colab / Kaggle / Standalone.
# All paths and hyperparameters from environment variables.
# No hardcoded values.
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------------------------
# Platform detection
# ---------------------------------------------------------------------------
if [ -d "/content" ]; then
    PLATFORM="colab"
    DEFAULT_OUTPUT_DIR="/content/tpu_world_model_pretraining"
    DEFAULT_DATA_DIR="/content/datasets/world_model"
elif [ -d "/kaggle/working" ]; then
    PLATFORM="kaggle"
    DEFAULT_OUTPUT_DIR="/kaggle/working/tpu_world_model_pretraining"
    DEFAULT_DATA_DIR="/kaggle/working/datasets/world_model"
else
    PLATFORM="standalone"
    DEFAULT_OUTPUT_DIR="storage/models/tpu_world_model_pretraining"
    DEFAULT_DATA_DIR="storage/datasets/world_model"
fi

# ---------------------------------------------------------------------------
# Config from env vars (positional args as fallback for quick testing)
# ---------------------------------------------------------------------------
DATA_PATH="${WM_DATA_PATH:-${1:-$DEFAULT_DATA_DIR}}"
OUTPUT_DIR="${WM_OUTPUT_DIR:-${2:-$DEFAULT_OUTPUT_DIR}}"
EPOCHS="${WM_EPOCHS:-${3:-10}}"
BATCH_SIZE="${WM_BATCH_SIZE:-${4:-64}}"
LR="${WM_LR:-${5:-3e-4}}"
LATENT_DIM="${WM_LATENT_DIM:-2048}"
ACTION_DIM="${WM_ACTION_DIM:-512}"
HIDDEN_SIZE="${WM_HIDDEN_SIZE:-2048}"
INTERMEDIATE_SIZE="${WM_INTERMEDIATE_SIZE:-5632}"
LAYERS="${WM_LAYERS:-8}"
HEADS="${WM_HEADS:-32}"
KV_HEADS="${WM_KV_HEADS:-8}"
HEAD_DIM="${WM_HEAD_DIM:-64}"
LAMBDA_DYN="${WM_LAMBDA_DYN:-2.0}"
LAMBDA_REW="${WM_LAMBDA_REW:-1.0}"
LAMBDA_FAIL="${WM_LAMBDA_FAIL:-1.0}"
LAMBDA_VAL="${WM_LAMBDA_VAL:-0.5}"
RESUME="${WM_RESUME:-true}"

# HF credentials from env (never hardcoded)
HF_REPO="${HF_WORLD_MODEL_REPO:-${HF_MODEL_REPO:-${HF_REPO:-manjukp6/tara}}}"
HF_TOKEN="${HF_TOKEN:-}"
HF_DATASET_REPO="${HF_DATASET_REPO:-manjukp6/world-model-v1}"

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
check_dep safetensors "safetensors"
check_dep huggingface_hub "huggingface_hub"
check_dep pyarrow "pyarrow"
check_dep h5py "h5py"

# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------
echo "=============================================================="
echo "  TARA World Model — JAX TPU Pretraining"
echo "  Platform    : ${PLATFORM}"
echo "  Data Path   : ${DATA_PATH}"
echo "  Output Dir  : ${OUTPUT_DIR}"
echo "  Epochs      : ${EPOCHS}  |  Batch: ${BATCH_SIZE}  |  LR: ${LR}"
echo "  Arch        : latent=${LATENT_DIM} action=${ACTION_DIM} layers=${LAYERS}"
echo "  HF Repo     : ${HF_REPO:-<not set>}"
echo "  Dataset Repo: ${HF_DATASET_REPO:-<not set>}"
echo "=============================================================="

mkdir -p "${OUTPUT_DIR}"

# ---------------------------------------------------------------------------
# Build args
# ---------------------------------------------------------------------------
RESUME_FLAG=""
if [ "${RESUME}" = "true" ]; then
    RESUME_FLAG="--resume"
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

# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------
python3 "${SCRIPT_DIR}/world_train_tpu.py" \
    --data-path       "${DATA_PATH}"          \
    --output-dir      "${OUTPUT_DIR}"         \
    --epochs          "${EPOCHS}"             \
    --batch-size      "${BATCH_SIZE}"         \
    --lr              "${LR}"                 \
    --latent-dim      "${LATENT_DIM}"         \
    --action-dim      "${ACTION_DIM}"         \
    --hidden-size     "${HIDDEN_SIZE}"        \
    --intermediate-size "${INTERMEDIATE_SIZE}" \
    --layers          "${LAYERS}"             \
    --heads           "${HEADS}"              \
    --kv-heads        "${KV_HEADS}"           \
    --head-dim        "${HEAD_DIM}"           \
    --lambda-dyn      "${LAMBDA_DYN}"         \
    --lambda-rew      "${LAMBDA_REW}"         \
    --lambda-fail     "${LAMBDA_FAIL}"        \
    --lambda-val      "${LAMBDA_VAL}"         \
    ${RESUME_FLAG}                            \
    ${HF_REPO_ARG}                            \
    ${HF_TOKEN_ARG}                           \
    ${HF_DATASET_ARG}

echo "=============================================================="
echo "  World Model TPU Pretraining complete."
echo "  Checkpoint: ${OUTPUT_DIR}"
echo "=============================================================="

#!/usr/bin/env bash
# Train PRISM. Defaults reproduce the released checkpoint (SigLIP2-so400m /
# Qwen3-Embedding-0.6B, 6 epochs, bs4 x 7 GPUs, constant-warmup lr 7e-5).
# Start the composer first: bash scripts/serve_composer.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# ---- data paths (REQUIRED) ----
SPLIT_JSON="${SPLIT_JSON:?set SPLIT_JSON to the segment split JSON}"
CAPTIONS_JSON="${CAPTIONS_JSON:?set CAPTIONS_JSON to the per-clip caption JSON}"
VIDEO_ROOT="${VIDEO_ROOT:?set VIDEO_ROOT to the directory of videos}"
OUTPUT_DIR="${OUTPUT_DIR:-./prism_run}"
COMPOSE_CACHE_DIR="${COMPOSE_CACHE_DIR:-${OUTPUT_DIR}/compose_cache}"

# ---- composer endpoint ----
COMPOSE_BASE_URL="${COMPOSE_BASE_URL:-http://127.0.0.1:8765/v1}"
COMPOSE_API_KEY="${COMPOSE_API_KEY:-EMPTY}"     # real key (if any) set here, never in code
COMPOSE_MODEL="${COMPOSE_MODEL:-Qwen/Qwen3-1.7B}"

# ---- frozen backbones ----
VISION_BACKBONE="${VISION_BACKBONE:-google/siglip2-so400m-patch14-384}"
TEXT_BACKBONE="${TEXT_BACKBONE:-Qwen/Qwen3-Embedding-0.6B}"

# ---- compute ----
NUM_GPUS="${NUM_GPUS:-7}"
TRAIN_GPUS="${TRAIN_GPUS:-0,1,2,3,4,5,6}"

CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" uv run torchrun --nproc_per_node="${NUM_GPUS}" -m prism.train \
    --vision_backbone_name "${VISION_BACKBONE}" \
    --text_backbone_name "${TEXT_BACKBONE}" \
    --split_json "${SPLIT_JSON}" \
    --captions_json "${CAPTIONS_JSON}" \
    --video_root "${VIDEO_ROOT}" \
    --base_url "${COMPOSE_BASE_URL}" \
    --api_key "${COMPOSE_API_KEY}" \
    --compose_model "${COMPOSE_MODEL}" \
    --compose_cache_dir "${COMPOSE_CACHE_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --num_train_epochs 6 \
    --per_device_train_batch_size 4 \
    --learning_rate 7e-5 \
    --lr_scheduler_type constant_with_warmup \
    --warmup_ratio 0.1 \
    --weight_decay 0.01 \
    --max_grad_norm 1.0 \
    --lambda_decomp 1.0 \
    --lambda_temp 0.5 \
    --use_ema True \
    --ema_decay 0.998 \
    --fps 4.0 --max_clip_sec 32.0 --t_max 128 --frame_size 384 --text_max_length 128 \
    --bf16 True \
    --dataloader_num_workers 4 \
    --seed 42 \
    --logging_steps 10 --save_steps 500 --save_total_limit 2

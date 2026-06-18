#!/usr/bin/env bash
# Encode a manifest of clips into PRISM embeddings (features.npz).
set -euo pipefail
cd "$(dirname "$0")/.."

CHECKPOINT_DIR="${CHECKPOINT_DIR:?set CHECKPOINT_DIR to the PRISM weights dir}"
MANIFEST_JSON="${MANIFEST_JSON:?set MANIFEST_JSON to the clip manifest JSON}"
VIDEO_ROOT="${VIDEO_ROOT:?set VIDEO_ROOT to the directory of videos}"
OUTPUT_PATH="${OUTPUT_PATH:-./features.npz}"
GPU="${GPU:-0}"

CUDA_VISIBLE_DEVICES="${GPU}" uv run python -m prism.encode \
    --checkpoint_dir "${CHECKPOINT_DIR}" \
    --manifest_json "${MANIFEST_JSON}" \
    --video_root "${VIDEO_ROOT}" \
    --output_path "${OUTPUT_PATH}" \
    --fps 4.0 \
    --t_max 128 \
    --per_device_batch_size 16 \
    --num_workers 4 \
    --dtype bfloat16

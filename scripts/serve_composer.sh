#!/usr/bin/env bash
# Serve the recomposition LLM over an OpenAI-compatible endpoint (vLLM).
# Run this on its own GPU(s); the trainer talks to it over HTTP.
set -euo pipefail
cd "$(dirname "$0")/.."

COMPOSE_MODEL="${COMPOSE_MODEL:-Qwen/Qwen3-1.7B}"
COMPOSE_GPUS="${COMPOSE_GPUS:-0}"            # GPU(s) for the composer (separate from training)
COMPOSE_HOST="${COMPOSE_HOST:-127.0.0.1}"
COMPOSE_PORT="${COMPOSE_PORT:-8765}"
TP_SIZE="${TP_SIZE:-1}"

CUDA_VISIBLE_DEVICES="${COMPOSE_GPUS}" uv run --extra serve vllm serve "${COMPOSE_MODEL}" \
    --host "${COMPOSE_HOST}" \
    --port "${COMPOSE_PORT}" \
    --tensor-parallel-size "${TP_SIZE}"

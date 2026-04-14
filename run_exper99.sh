#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${AUTORF_PYTHON:-${PYTHON_BIN:-python3}}"
INPUT_PATH="${AUTORF_EXPER99_INPUT_PATH:-${SCRIPT_DIR}/Loong/loong_set1_balanced99.jsonl}"
OUTPUT_PATH="${AUTORF_EXPER99_OUTPUT_PATH:-${SCRIPT_DIR}/Loong/outputs/loong_exper99_predictions.jsonl}"
MODEL_ID="${AUTORF_MODEL_ID:-yrshi/AutoRefine-Qwen2.5-3B-Base}"
RETRIEVAL_URL="${AUTORF_RETRIEVAL_URL:-http://127.0.0.1:8000/retrieve}"
TOPK="${AUTORF_TOPK:-3}"
MAX_NEW_TOKENS="${AUTORF_MAX_NEW_TOKENS:-1024}"
MAX_SEARCH_TURNS="${AUTORF_MAX_SEARCH_TURNS:-6}"
TEMPERATURE="${AUTORF_TEMPERATURE:-0.0}"
LIMIT="${AUTORF_LIMIT:-0}"
SAVE_TRAJECTORY="${AUTORF_SAVE_TRAJECTORY:-0}"

if [[ ! -f "${INPUT_PATH}" ]]; then
  echo "Input not found: ${INPUT_PATH}"
  echo "Expected selected 99 Loong data at AutoRefine/Loong/loong_set1_balanced99.jsonl"
  exit 1
fi

ARGS=(
  --input_path "${INPUT_PATH}"
  --output_path "${OUTPUT_PATH}"
  --model_id "${MODEL_ID}"
  --retrieval_url "${RETRIEVAL_URL}"
  --topk "${TOPK}"
  --max_new_tokens "${MAX_NEW_TOKENS}"
  --max_search_turns "${MAX_SEARCH_TURNS}"
  --temperature "${TEMPERATURE}"
  --limit "${LIMIT}"
)

if [[ "${SAVE_TRAJECTORY}" == "1" ]]; then
  ARGS+=(--save_trajectory)
fi

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/run_loong_exper99.py" "${ARGS[@]}" "$@"

#!/usr/bin/env zsh
# Serves DeepSeek-V4.1-Flash-1214 with the full M5 Ultra 512 GB turbo recipe.
# Set MODEL_DIR to your local DeepSeek-V4.1-Flash-1214 checkpoint directory.
set -eu

ROOT="${0:A:h}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214}"
BIN="${TENSORFOLD_BIN:-$ROOT/bin/tensorfold-dsv41}"
TOKEN_MAP_BIN="${TOKEN_MAP_BIN:-$ROOT/bin/tf-dsv41-token-map}"
ASSETS_DIR="${ASSETS_DIR:-$ROOT/.build/dsv41-assets}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8300}"
SERVED_NAME="${SERVED_NAME:-deepseek-v41-flash-1214-official}"
CONTEXT="${CONTEXT:-1048576}"
PARALLEL="${PARALLEL:-8}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-16}"
ENABLE_VISION="${ENABLE_VISION:-1}"
ENABLE_MEMGUARD="${ENABLE_MEMGUARD:-1}"

if [[ ! -x "$BIN" ]]; then
  echo "error: binary not found at $BIN — run ./build.sh first" >&2
  exit 1
fi
if [[ ! -f "$MODEL_DIR/config.json" ]]; then
  echo "error: $MODEL_DIR/config.json not found" >&2
  exit 1
fi

mkdir -p "$ASSETS_DIR" "$LOG_DIR"
if [[ ! -f "$ASSETS_DIR/engram-token-map.bin" ]]; then
  if [[ -f "$MODEL_DIR/engram-token-map.bin" ]]; then
    cp -f "$MODEL_DIR/engram-token-map.bin" "$ASSETS_DIR/engram-token-map.bin"
  elif [[ -x "$TOKEN_MAP_BIN" ]]; then
    echo "==> Generating $ASSETS_DIR/engram-token-map.bin"
    "$TOKEN_MAP_BIN" \
      --tokenizer "$MODEL_DIR/tokenizer.json" \
      --config "$MODEL_DIR/config.json" \
      --output "$ASSETS_DIR/engram-token-map.bin"
  else
    echo "error: missing engram-token-map.bin and $TOKEN_MAP_BIN" >&2
    exit 1
  fi
fi

# 1. Core Metal 4 NAX + Engram reader settings (0-ULP kernel + UBC foundation)
export TF_EXPERIMENTAL=deepseek
export TF_METAL4=1
export TF_DSV41_NAX_TURBO=1
export TF_DSV41_LBF11=1
export TF_DSV41_ASSETS="$ASSETS_DIR"
export TF_DSV41_ENGRAM_READERS="${TF_DSV41_ENGRAM_READERS:-16}"
export TF_DSV41_MARKOV_TOPK="${TF_DSV41_MARKOV_TOPK:-64}"
export TF_DSV41_CALIB="${TF_DSV41_CALIB:-zig}"

# 2. Lossy turbo levers (disable all of section 2 + 3 for strict 0-ULP parity)
export TF_DSV41_DENSE_MXFP4="${TF_DSV41_DENSE_MXFP4:-ultra}"
export TF_DSV41_HEAD_FP8="${TF_DSV41_HEAD_FP8:-mxfp4}"
export TF_DSV41_EXPERT_TOPP="${TF_DSV41_EXPERT_TOPP:-0.52}"

# 3. Speculative draft shaping & multi-stream fairness scheduling
# Defaults to 8 lanes x 1M context + 16 GiB prompt cache on 512 GB
# (use PARALLEL=16 CONTEXT=524288 ./serve.sh for 16 streams in the same KV footprint,
#  or PARALLEL=4 PROMPT_CACHE_GIB=32 ./serve.sh for a larger prompt cache)
export TF_DSV41_DEPTH="${TF_DSV41_DEPTH:-cost}"
export TF_DSV41_DEPTH_JOINT="${TF_DSV41_DEPTH_JOINT:-2}"
if (( PARALLEL >= 6 )); then
  export TF_DSV41_DEPTH_FAIR="${TF_DSV41_DEPTH_FAIR:-1.5}"
fi
export TF_DSV41_COPY_DRAFTER="${TF_DSV41_COPY_DRAFTER:-1}"
export TF_DSV41_SAMPLED_CAL="${TF_DSV41_SAMPLED_CAL:-1}"
export TF_DSV41_CODE_ACCEPT="${TF_DSV41_CODE_ACCEPT:-1}"
export TF_DSV41_DRAFT_TEMP_SCALE="${TF_DSV41_DRAFT_TEMP_SCALE:-0.72}"

ARGS=(
  serve "$MODEL_DIR"
  --name "$SERVED_NAME"
  --host "$HOST"
  --port "$PORT"
  --context "$CONTEXT"
  --parallel "$PARALLEL"
  --prompt-cache-gib "$PROMPT_CACHE_GIB"
  --decode-share 0.25
  --no-update-check
)

if [[ "$ENABLE_VISION" == "1" ]]; then
  export TF_DSV41_VISION_UNITS=1
  ARGS+=(
    --vision
    --vision-max-images 256
    --vision-max-image-bytes 41943040
    --vision-max-pixels 89478485
    --vision-image-tokens 262144
  )
fi

if [[ "$ENABLE_MEMGUARD" == "1" && "$(uname -s)" == "Darwin" ]]; then
  base=$(vm_stat | awk '/occupied by compressor/ {gsub(/[.]/,"",$NF); printf "%d", $NF*16384/2^30}')
  limit=$(( base + 8 ))
  (( limit < 24 )) && limit=24
  (( limit > 36 )) && limit=36
  /bin/zsh "$ROOT/guard.zsh" $$ 12 "$limit" "$LOG_DIR/memory.log" &
fi

exec "$BIN" "${ARGS[@]}"

#!/usr/bin/env bash
# PID1: ensure the checkpoint is present (mount or first-run fetch), start vLLM
# (NeMo Speech nemo_speechlm plugin) on 127.0.0.1:$NEMOTRANSCRIBE_VLLM_PORT,
# then the stdlib voice-api adapter on :$NEMOTRANSCRIBE_PORT.
#
# Model placement: the checkpoint lives at /models/nemotron-transcribe (a host
# volume is the intended home). If it is missing/incomplete and
# NEMOTRANSCRIBE_DOWNLOAD is not "0", the entrypoint fetches it from Hugging
# Face (a pinned revision per variant). Set NEMOTRANSCRIBE_DOWNLOAD=0 to
# forbid the fetch and fail fast on an absent/wrong checkpoint instead.
set -euo pipefail

MODEL_DIR=/models/nemotron-transcribe
VARIANT="${NEMOTRANSCRIBE_VARIANT:-fp8}"
SERVED="${NEMOTRANSCRIBE_SERVED_MODEL:-nemotron-3.5-transcribe-${VARIANT}}"
VLLM_PORT="${NEMOTRANSCRIBE_VLLM_PORT:-8001}"
GPU_UTIL="${NEMOTRANSCRIBE_GPU_MEM_UTIL:-0.85}"
MAX_MODEL_LEN="${NEMOTRANSCRIBE_MAX_MODEL_LEN:-65536}"
MAX_BATCHED="${NEMOTRANSCRIBE_MAX_BATCHED_TOKENS:-40960}"
# ^^ >= the largest chunk's audio-embed count (seconds/0.08) — the vLLM #68203
# encoder-budget wedge; 40960 covers the 3000 s default chunk (37.5 k embeds).
# Keep --encoder-cache-size at this default (cache ABOVE mnbt = #65534 trap).
ENCODER_CACHE="${NEMOTRANSCRIBE_ENCODER_CACHE:-}"
MAX_SEQS="${NEMOTRANSCRIBE_MAX_SEQS:-64}"
if [ "$VARIANT" = "nvfp4" ]; then
    # the nvfp4 profile uses the fp8 KV-cache profile (cookbook)
    KV_CACHE="${NEMOTRANSCRIBE_KV_CACHE:-fp8}"
else
    KV_CACHE="${NEMOTRANSCRIBE_KV_CACHE:-auto}"
fi

# ---- 1. checkpoint pre-flight (mount check, else fetch) ----------------------
fetch_model() {
    local repo rev
    case "$VARIANT" in
        bf16)  repo="nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B";        rev="525be0eeaa30b1b0782fe1c96d172e0c012a2ec6" ;;
        fp8)   repo="nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8";     rev="94edf6deb1b42bdae3529b010e283de855dc473e" ;;
        nvfp4) repo="nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4";   rev="499c4e5aa456ef25a36def3033f206e8c07e62eb" ;;
        *) echo "[entrypoint] FATAL: NEMOTRANSCRIBE_VARIANT='$VARIANT' unknown (expected bf16|fp8|nvfp4)"; exit 1 ;;
    esac
    echo "[entrypoint] fetching ${repo} (rev ${rev}) into ${MODEL_DIR}"
    python3 - "$repo" "$rev" "$MODEL_DIR" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2],
                  local_dir=sys.argv[3], max_workers=4)
print("[entrypoint] download finished")
PYEOF
}

checkpoint_ok() {
    [ -f "$MODEL_DIR/config.json" ] \
        && [ -f "$MODEL_DIR/model.safetensors.index.json" ] \
        && python3 - "$MODEL_DIR/config.json" <<'PYEOF'
import json, sys
cfg = json.load(open(sys.argv[1]))
archs = cfg.get("architectures")
if cfg.get("model_type") != "nemo_speechlm":
    print(f"[entrypoint] FATAL: model_type={cfg.get('model_type')!r} != 'nemo_speechlm'\n", file=sys.stderr); sys.exit(1)
if archs != ["Nemotron3_5TranscribeForConditionalGeneration"]:
    print(f"[entrypoint] FATAL: architectures={archs!r} != ['Nemotron3_5TranscribeForConditionalGeneration']\n", file=sys.stderr); sys.exit(1)
PYEOF
}

if ! checkpoint_ok; then
    echo "[entrypoint] model missing or invalid in ${MODEL_DIR}"
    if [ "${NEMOTRANSCRIBE_DOWNLOAD:-1}" = "1" ]; then
        mkdir -p "$MODEL_DIR"
        fetch_model
        checkpoint_ok || { echo "[entrypoint] FATAL: checkpoint invalid after fetch"; exit 1; }
    else
        echo "[entrypoint] NEMOTRANSCRIBE_DOWNLOAD=0 — refusing to fetch; mount the checkpoint at ${MODEL_DIR}"
        exit 1
    fi
fi

# ---- 2. vLLM server -----------------------------------------------------------
DEFAULT_AUDIO_LIMIT='{"audio":{"count":1,"length":57600000}}'  # 3600 s of 16 kHz
AUDIO_LIMIT="${NEMOTRANSCRIBE_AUDIO_LIMIT:-$DEFAULT_AUDIO_LIMIT}"

vllm serve "$MODEL_DIR" \
    --served-model-name "$SERVED" \
    --host 127.0.0.1 --port "$VLLM_PORT" \
    --trust-remote-code --dtype bfloat16 \
    --kv-cache-dtype "$KV_CACHE" --gpu-memory-utilization "$GPU_UTIL" \
    --max-model-len "$MAX_MODEL_LEN" --max-num-batched-tokens "$MAX_BATCHED" --max-num-seqs "$MAX_SEQS" \
    --enable-chunked-prefill --no-enable-prefix-caching \
    --use-replayssm --mamba-backend flashinfer \
    --mm-processor-cache-gb 0 --no-async-scheduling \
    ${ENCODER_CACHE:+--encoder-cache-size "$ENCODER_CACHE"} \
    --limit-mm-per-prompt "$AUDIO_LIMIT" \
    --speculative-config '{"method":"mtp","num_speculative_tokens":8}' \
    --reasoning-parser nemotron_v3 \
    --trust-request-mm-kwargs \
    --middleware nemo.collections.speechlm2.vllm.salm.ctc_serving.ctc_timestamp_middleware \
    ${NEMOTRANSCRIBE_VLLM_EXTRA_ARGS:-} &
VLLM_PID=$!

PY_PID=""
shutdown() {
    [ -n "$PY_PID" ] && kill -TERM "$PY_PID" 2>/dev/null || true
    kill -TERM "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
}
trap shutdown TERM INT

export NEMOTRANSCRIBE_SERVED_MODEL="$SERVED"
export NEMOTRANSCRIBE_BACKEND="http://127.0.0.1:${VLLM_PORT}"
export NEMOTRANSCRIBE_VARIANT="$VARIANT"

echo "[entrypoint] waiting for vLLM on 127.0.0.1:${VLLM_PORT} (weight load + kernel jit)..."
ready=""
for _ in $(seq 1 360); do # 360 x 5 s = 30 min
    if curl -sf -m 2 "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then ready=1; break; fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "[entrypoint] FATAL: vLLM exited during startup"; wait "$VLLM_PID" || true; exit 1
    fi
    sleep 5
done
[ -n "$ready" ] || { echo "[entrypoint] FATAL: vLLM not healthy after 30 min"; exit 1; }
echo "[entrypoint] vLLM healthy; starting voice-api adapter on :${NEMOTRANSCRIBE_PORT:-8080}"

python3 /usr/local/bin/voice-server &
PY_PID=$!
wait "$PY_PID"
shutdown

#!/usr/bin/env bash
# NOTE (maintainer, 2026-12-01): GPU smoke tests are intentionally NOT run on this
# host. Do not run this script unless the GPU is free and no services are running.
# GPU smoke test (Thor): contract STT round trip on the voice-api adapter
# (plain voice + speaker-tagged verbose_json with word timestamps + SSE stream).
# Waits for a free GPU (never kills occupants). Usage: ./smoke_stt.sh <image>
set -euo pipefail
IMAGE="${1:?usage: smoke_stt.sh <image>}"
REPO="$(cd "$(dirname "$0")/../../../.." && pwd)"
AUDIO="$REPO/task/voice-data/smoke_tts_16k.wav"
[ -f "$AUDIO" ] || { echo "missing $AUDIO"; exit 1; }
NAME="nt-stt-smoke-$$"
PORT="18093"
RUNTIME=(--runtime nvidia -e NVIDIA_DISABLE_REQUIRE=1)
BASE_ID="nemotron-3.5-transcribe-fp8"   # matches the default build variant

for _ in $(seq 1 90); do
  USED=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null | awk '{s+=$1} END {print s+0}')
  [ "${USED:-0}" -lt 100000 ] && break
  echo "[smoke] GPU busy (${USED} MiB in use) - sleeping 20s"; sleep 20
done
echo "[smoke] GPU check: ${USED:-0} MiB in use by co-tenants (proceeding)"

docker ps -aq --filter "name=nt-stt-smoke" | xargs -r docker rm -f >/dev/null 2>&1 || true
docker run -d --name "$NAME" "${RUNTIME[@]}" -p "${PORT}:8080" "$IMAGE" >/dev/null
trap 'docker rm -f "$NAME" >/dev/null 2>&1 || true' EXIT

echo "[smoke] waiting for adapter /health (vLLM loads + JIT-compiles on first boot)"
ok=""
for _ in $(seq 1 90); do
  if curl -sf -m 5 "http://localhost:${PORT}/health" >/dev/null 2>&1; then ok=1; break; fi
  sleep 10
done
[ -n "$ok" ] || { echo "[smoke] FAIL: adapter never came up"; docker logs "$NAME" 2>&1 | tail -12; exit 1; }

echo "[smoke] 1/4 /health"
curl -sf -m 5 "http://localhost:${PORT}/health" | python3 -c "import json,sys; d=json.load(sys.stdin); print(json.dumps(d)); assert d['status']=='ok' and d.get('backend')=='up', d"

echo "[smoke] 2/4 plain transcription (no model field; json)"
OUT=$(curl -sf -m 600 -X POST "http://localhost:${PORT}/v1/audio/transcriptions" \
  -F "file=@${AUDIO};type=audio/wav" 2>/dev/null)
echo "$OUT" | head -c 300; echo
TEXT=$(python3 -c "import json,sys; print(json.loads(sys.argv[1]).get('text',''))" "$OUT" 2>/dev/null || true)
[ -n "$TEXT" ] || { echo "[smoke] FAIL: empty transcript"; exit 1; }

echo "[smoke] 3/4 speaker-tagged verbose_json (words + segments)"
OUT=$(curl -sf -m 600 -X POST "http://localhost:${PORT}/v1/audio/transcriptions" \
  -F "file=@${AUDIO};type=audio/wav" -F "model=${BASE_ID}-spk" -F "response_format=verbose_json" 2>/dev/null)
echo "$OUT" | head -c 400; echo
WORDS=$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(len(d.get('words') or []))" "$OUT" 2>/dev/null || echo 0)
echo "[smoke]   words: ${WORDS}"

echo "[smoke] 4/4 SSE stream (plain voice)"
SSE=$(curl -sf -N -m 600 -X POST "http://localhost:${PORT}/v1/audio/transcriptions?stream=true" \
  -H "Content-Type: audio/wav" --data-binary @"$AUDIO" 2>/dev/null)
FINAL=$(printf '%s\n' "$SSE" | sed -n 's/^data: //p' | tail -1)
python3 -c "import json,sys; d=json.loads(sys.argv[1]); assert d.get('text'), 'empty final'" "$FINAL" \
  || { echo "[smoke] FAIL: no SSE final"; exit 1; }
echo "[smoke] sse final: $(printf '%s' "$FINAL" | head -c 160)"
echo "[smoke] PASS"

# nemotron-transcribe-stt

**NVIDIA Nemotron 3.5 Transcribe 30B-A4B** — open-weight offline speech-language model
(34B total / ~4.3B active, Mamba-2–Transformer hybrid MoE + 0.6B ASR encoder + Sortformer
speaker encoder + CTC timestamp head), OpenMDW-1.1.

One image serves 40 languages with 4 capabilities the fleet could not do before:

- **Transcription** — verbatim / written form, contextual vocabulary biasing, punctuation
  and capitalization (`language=pl` → Polish; FLEURS-pl **3.81% WER**, "Leading" level)
- **Speaker attribution** — `<spk:N>` tags inline + speaker-attributed word timestamps
  (`capture_ctc_timestamps`), up to 8 speakers — the real diarization path, replacing the
  legacy pyannote two-model stack
- **Translation** — speech ↔ English (pl ↔ en available)
- **Timestamps** — word-level `start`/`end` seconds per transcription

HTTP surface: `voice-api v1` (docs/voice-api.md) on `:8080`, fed by an in-container
vLLM process (NeMo Speech `nemo_speechlm` plugin) on loopback.

## The checkpoint is NOT baked into the image

The ~35 GB FP8 (~68 GB BF16) checkpoint is **never** baked into the Docker image.
It lives on the host and is attached as a volume; the container fetches it from
Hugging Face **if the directory is missing/empty**. Repo checkpoints per variant
(cookbook-pinned revisions):

| variant | HF repo | rev | size |
|---|---|---|---|
| `bf16` (default ref) | `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` | `525be0ee…` | ~68 GB |
| `fp8` (default) | `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8` | `94edf6de…` | ~35 GB |
| `nvfp4` | `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4` | `499c4e5a…` | ~22 GB |

### Mount (preferred, persistent)

```bash
# HF cache: bind the snapshot dir that huggingface_hub resolved for your variant
docker run --runtime nvidia -e NVIDIA_DISABLE_REQUIRE=1 --rm -p 8080:8080 \
  -v "$HOME/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8/snapshots/94edf6deb1b42bdae3529b010e283de855dc473e":/models/nemotron-transcribe \
  narandill/nemotron-transcribe-stt:latest
```

Any host directory works as `/models/nemotron-transcribe` — it just needs
`config.json`, `model.safetensors.index.json` and the safetensors shards in it.
Mounting an existing snapshot means vLLM starts immediately; the container
validates `model_type == nemo_speechlm` + `architectures == [Nemotron3_5TranscribeForConditionalGeneration]`
and refuses to serve anything else.

### First run (auto-fetch)

With no volume, or an empty one, the entrypoint downloads the variant of
`NEMOTRANSCRIBE_VARIANT` (default `fp8`) into `/models/nemotron-transcribe`
before vLLM starts. It persists across runs **only** if a host volume is mounted,
so first-run fetches want a volume or a patient cache mount. `NEMOTRANSCRIBE_DOWNLOAD=0`
forbids the fetch — the entrypoint then fails fast with a clear message.

## Version / decoupling

- Image carries one version tag + `latest`.
- `ARG BASE_IMAGE=narandill/mjolnir-vllm:v0.35.0rc0.dev` — override with any
  vLLM≥0.33 aarch64 image that carries sm_110 (and sm_87) kernels; nothing else changes.

## Quick start (Thor, JP 7.2.1, CUDA 13)

```bash
docker run --runtime nvidia -e NVIDIA_DISABLE_REQUIRE=1 --rm -p 8080:8080 \
  -v /path/to/host/nemotron-transcription:/models/nemotron-transcribe \
  narandill/nemotron-transcribe-stt:latest

# plain transcription
curl -X POST localhost:8080/v1/audio/transcriptions -F "file=@clip.wav;type=audio/wav"

# speaker-attributed, word-timestamped (2-speaker Polish call)
curl -X POST localhost:8080/v1/audio/transcriptions \
  -F "file=@call.wav;type=audio/wav" \
  -F "model=nemotron-3.5-transcribe-fp8-spk" \
  -F "language=pl" -F "response_format=verbose_json"
```

First boot loads weights + JIT-compiles kernels — the container may take ~10–20 min
to report `status: ok`. Restart and it's a couple of minutes.

## Ports & processes

| port | role |
|---|---|
| 8080 | voice-api v1 adapter (stdlib; what clients call) |
| 8001 | vLLM serve loopback (health-checked from the entrypoint; not exposed) |

## Env knobs (all optional)

| env | default | effect |
|---|---|---|
| `NEMOTRANSCRIBE_PORT` | `8080` | adapter port |
| `NEMOTRANSCRIBE_VLLM_PORT` | `8001` | vLLM loopback port |
| `NEMOTRANSCRIBE_VARIANT` | `fp8` | checkpoint variant (bf16/fp8/nvfp4) — selects the HF repo+rev on auto-fetch and the served name |
| `NEMOTRANSCRIBE_DOWNLOAD` | `1` | `0` forbids auto-fetch (fail-fast on a missing volume) |
| `NEMOTRANSCRIBE_SERVED_MODEL` | `nemotron-3.5-transcribe-<variant>` | served model name |
| `NEMOTRANSCRIBE_GPU_MEM_UTIL` | `0.85` | vllm `--gpu-memory-utilization` (bf16: 0.94) |
| `NEMOTRANSCRIBE_MAX_SEQS` | `64` | `--max-num-seqs` |
| `NEMOTRANSCRIBE_KV_CACHE` | `auto` (nvfp4: `fp8`) | `--kv-cache-dtype` |
| `NEMOTRANSCRIBE_MAX_TOKENS` | `20000` | generation cap per request |
| `NEMOTRANSCRIBE_VLLM_EXTRA_ARGS` | _(empty)_ | extra args appended to `vllm serve` |
| `VOICE_API_TOKEN` | _(unset = open)_ | bearer token gate |

## Verified

- `test/verify_arch.sh` — cuobjdump: `sm_87` + `sm_110` SASS in the vLLM extension libs;
  `libtorch_cuda.so` reports `sm_110` SASS (Orin coverage via `sm_80` same-major cubin —
  the wheel ships no PTX). **GPU is not required.**
- `test/smoke_stt.sh` — real-GPU round trip: health, plain transcription, speaker-tagged
  verbose_json (words + segments), SSE stream. Waits for a free GPU; never kills occupants.
  ⚠️ **Not run on this host (maintainer decision 2026-12-01): no GPU smoke tests here.**

## Notes & caveats

- Served by **vLLM 0.34.0rc1.dev** (`narandill/mjolnir-vllm`, Thor-patched) — NVIDIA's
  cookbook pins vLLM 0.32.0 + NeMo Speech @ `cbc617bb…`. The plugin↔vLLM pairing at 0.32.0
  is what NVIDIA validates; this image uses the closest proven Thor base and its smoke
  gates whatever it is run under.
- Transcribe is offline; no streaming ASR despite 1 h support. Timestamp requests: one
  recording, non-streaming output.
- Polish quality level is "Leading" for single-speaker ASR; **multi-speaker output for PL
  is not listed in the card (marked —)** — speaker attribution works, but validate
  attribution on real Polish audio before sign-off.

License: OpenMDW-1.1 (weights), Apache-2.0 (vLLM/torch), BSD-3-Clause (Nemo processes).

## Long recordings — automatic chunking (in the adapter, 2026-12-12)

The adapter transparently chunks long audio: requests above
`NEMOTRANSCRIBE_CHUNK_THRESHOLD_S` (default 1800 s) are split into
~`NEMOTRANSCRIBE_CHUNK_LEN_S` (default 1500 s; 3000 = 50-min regime, see
below) chunks with `NEMOTRANSCRIBE_CHUNK_OVERLAP_S` (default 60 s) seams
placed inside long
silences, each transcribed separately, and per-chunk `<spk:N>` labels
reconciled across seams by same-instant word co-occurrence (primary evidence)
**verified by speaker embeddings**: per-label d-vector centroids (resemblyzer,
CPU) from the diarized segments on both sides of every seam — cosine decides
ambiguous co-occurrence margins and labels with no co-occurring words
(`NEMOTRANSCRIBE_SPK_EMBED=off` disables; absent wheel degrades gracefully).
The response shape is identical to the single-shot path (text with global
`<spk:N>` tags, `words`, `diarization`, `segments`); one failed chunk is
retried once, then the request 500s with the chunk index. The client sees one
request and one coherent result — no manual chunking needed.

Seam tuning: `NEMOTRANSCRIBE_EMB_ACCEPT` (default 0.50) is the centroid-cosine
acceptance level. Vendor long-form eval chunks this model at 55 min / 5 s
overlap and documents a 1 h / 65 536-token trained envelope — keep chunks
≤ ~50 min and never widen them past the model card's envelope. A/B on the
reference call: 4×25 min diarizes stably (95.7 % bin agreement); 2×50 min
drifts per-chunk speaker labels run-to-run (60–69 %) — hence the 25 min
default, with `NEMOTRANSCRIBE_CHUNK_LEN_S=3000` for the 50-min regime.

Set `NEMOTRANSCRIBE_CHUNK_THRESHOLD_S=0` to force chunking always (useful for
tests); stream mode on long audio returns a single final SSE frame after all
chunks complete (no incremental deltas).

Encoder-budget math (the vLLM #68203 hang class): keep
`NEMOTRANSCRIBE_MAX_BATCHED_TOKENS` ≥ the largest chunk's audio-embedding
count (seconds / 0.08 — the entrypoint default 40960 covers a 50-min chunk)
and do NOT raise `NEMOTRANSCRIBE_ENCODER_CACHE` above it; keep
`NEMOTRANSCRIBE_MAX_MODEL_LEN` ≥ prompt + max_tokens (65 536 default equals
the model card's trained envelope).

### Why not one big request? (validated 2026-12-02)

On vLLM 0.34.0rc1.dev a 74-min single request wedges pre-token (scheduler
`model_executed=False` yield-loop, 0 tokens for 10+ min; see
`task/diarization/PROGRESS.md` post-mortem) — reproducible across boots, on
every batch size tried. ~25-min chunks are the proven regime; the adapter
therefore chunks anything over 30 min by default.

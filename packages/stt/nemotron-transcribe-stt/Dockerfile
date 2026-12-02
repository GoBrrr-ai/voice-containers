# syntax=docker/dockerfile:1
# =============================================================================
# nemotron-transcribe-stt 0.1.0 — nvidia NVIDIA-Nemotron-3.5-Transcribe-30B-A4B
# (OpenMDW-1.1) served by vLLM + the NeMo Speech `nemo_speechlm` plugin.
#
#   34B-total MoE (~4.3B active: Nemotron-3.5-Lightning hybrid Mamba2/Transformer
#   + 0.6B ASR encoder + Sortformer speaker encoder + CTC timestamp head).
#   40 languages (Polish = "Leading"), recordings to 1 h, speaker-attributed
#   transcription (<spk:N> tags) and word timestamps via the CTC middleware.
#
# The ~35 GB checkpoint is NOT baked into the image. It is expected to be
# attached from the host (e.g. an HF-cache snapshot) as a volume, or fetched
# automatically by the entrypoint on first start when the volume is empty:
#
#   docker run --runtime nvidia -v <host-models-dir>:/models/nemotron-transcribe \
#     narandill/nemotron-transcribe-stt:latest
#
# Base image: the Thor-validated vLLM build (vllm 0.34.0rc1.dev + torch 2.14
# cu130; vLLM ext libs carry literal sm_87+sm_110 SASS, torch adds sm_110 and
# sm_80 — binary-compatible with Orin's sm_87, same major per CUDA compat).
# DECOUPLING CONTRACT: BASE_IMAGE is the only external artifact reference —
# override it with any vLLM>=0.33 aarch64 image carrying sm_110(+sm_87) kernels.
# =============================================================================
# Pin matrix (task/wiki/sources/vllm-pin-matrix-035rc0-encoder-fixes.md): this dev
# base works (chunks <=25 min proven; 50 min = mnbt>=40960 per #68203 math). The
# sanctioned upgrade is a mjolnir rebuild on PyPI vllm==0.34.0 (aarch64/cu130,
# torch==2.14) + cherry vllm#68204 (1-file, clean) — NOT 0.35.0rc0 (no release/
# PyPI, cu132 dev-alias, #68204 absent); re-evaluate at 0.35.0 final.
ARG BASE_IMAGE=narandill/mjolnir-vllm:v0.35.0rc0.dev

# --- runtime deps: NeMo Speech (plugin entry point + pip-registered deps) ----
# Pinned to the cookbook's post-rename revision. `vllm` itself is deliberately
# NOT reinstalled/replaced — the `vllm` extra of NeMo Speech is omitted so the
# Thor-patched vLLM build stays untouched.
FROM ${BASE_IMAGE}
ARG NEMO_SPEECH_REV=cbc617bb94a31451fe0a3503741e2a8e7568ff22
RUN apt-get update && apt-get install -y --no-install-recommends git gcc ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
# Serving needs the plugin's real import chain (nemo.collections.speechlm2.models
# pulls lightning/lhotse/peft/...) — the `asr`/`core` extras drag in
# nv_one_logger_* packages that are not on PyPI, so the serving env is curated
# here instead of pulled from the lock. The plugin must import cleanly at build
# time or the rest of the image is wasted work.
RUN python3 -m pip install --no-cache-dir \
    "nemo-toolkit @ git+https://github.com/NVIDIA-NeMo/Speech@${NEMO_SPEECH_REV}" \
    "lightning==2.4.0" \
    "hydra-core>=1.3.8,<1.4" \
    "omegaconf>=2.3,<2.4" \
    "lhotse==2.0.0a6" \
    "peft>=0.18.1" \
    "transformers>=5.16.1" \
    "nv-one-logger-core>=2.3.1" \
    "nv-one-logger-training-telemetry>=2.3.1" \
    "sentencepiece<1.0.0" \
    "soundfile" \
    "einops" \
    "librosa>=0.10.1" \
    "scipy>=0.14" \
    "braceexpand" \
    "kaldialign" \
    "sacrebleu" \
    "whisper_normalizer" \
    "packaging" \
    "webdataset>=0.2.86" \
    "datasets>=3.2.0" \
    "wandb>=0.31.2" \
    "pandas" \
    "av==19.0.2" \
    "opencv-python-headless==5.0.0.93"
# Cross-chunk speaker-embedding verification (adapter, NEMOTRANSCRIBE_SPK_EMBED):
# resemblyzer's d-vector encoder ships its weights in the wheel, runs on CPU at
# request time; webrtcvad needs cc (above). Absent wheel -> adapter degrades to
# co-occurrence-only merge, never fatal.
RUN python3 -m pip install --no-cache-dir "resemblyzer==0.1.4"  # latest, weights in wheel
# The integration wheel is pure python; its <3.14 pin is conservative metadata.
# It is required only by the training-side import chain (nemo.lightning.callback_group);
# inference never runs telemetry. Installed for import honesty.
RUN python3 -m pip install --no-cache-dir --ignore-requires-python \
    "nv-one-logger-pytorch-lightning-integration>=2.3.1"
RUN python3 -c "from nemo.collections.speechlm2.vllm.salm import register; print('nemo speechlm plugin import OK')"

# transformers>=5.16 ships nemo_speechlm in its native CONFIG_MAPPING; the plugin's
# register() re-registers unconditionally and dies ("already used") at vLLM CLI
# parse. And vLLM 0.34 renamed the chat parts parser to the public name. Patch both:
# 1) idempotent config registration (same class wins, as the plugin intends)
# 2) runtime_compat falls back to parse_chat_message_content_parts and rebinds it on
#    the defining module + package (vLLM 0.34 renderers call sites keep working)
COPY patch_salm.py /tmp/patch_salm.py
RUN python3 /tmp/patch_salm.py && rm /tmp/patch_salm.py && \
    python3 -c "from nemo.collections.speechlm2.vllm.salm import register; register(); print('plugin register OK on this vLLM')"

LABEL org.opencontainers.image.title="nemotron-transcribe-stt" \
      org.opencontainers.image.description="NVIDIA Nemotron 3.5 Transcribe 30B-A4B (bf16/FP8/NVFP4 via volume-mounted checkpoint) on vLLM + NeMo Speech nemo_speechlm; sm_87+sm_110 (JP 7.2.1, CUDA 13); 40 languages, speaker tags, CTC word timestamps" \
      org.opencontainers.image.licenses="OpenMDW-1.1 AND Apache-2.0" \
      org.opencontainers.image.source="https://github.com/NVIDIA-NeMo/Speech"

COPY rootfs/ /

# House rule: strip the CUDA compat pair (nvidia-container-toolkit 1.19.1
# createContainer hook panics on its ELF notes; see docs/postmortem-cuda-compat-hook.md)
RUN rm -rf /usr/local/cuda/compat /usr/local/cuda/compat_orin \
    && chmod +x /usr/local/bin/nemotron-transcribe-entrypoint.sh /usr/local/bin/voice-server \
    && ldconfig

# Model-card serving env (fp8/nvfp4 Blackwell profile; harmless for bf16).
# 7200 s decode cap: the E.ON call is 4444 s — the 3600 s default hard-rejects it.
# VLLM_USE_V2_MODEL_RUNNER dropped: removed upstream in vLLM 0.34 (V1 gone).
ENV VLLM_PLUGINS=nemo_speechlm \
    VLLM_MAX_AUDIO_DECODE_DURATION_S=7200 \
    VLLM_MAX_AUDIO_DECODE_BYTES=536870912 \
    VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=180 \
    VLLM_DISABLED_KERNELS=FlashInferFP8ScaledMMLinearKernel \
    PATH="/usr/local/cuda/bin:${PATH}" \
    NEMOTRANSCRIBE_PORT=8080 \
    NEMOTRANSCRIBE_VLLM_PORT=8001 \
    NEMOTRANSCRIBE_VARIANT=fp8

EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/nemotron-transcribe-entrypoint.sh"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=1800s --retries=5 \
    CMD bash -c 'exec 3<>/dev/tcp/127.0.0.1/8080' || exit 1

"""Human-readable names for engines, projects and families.

Ground truth is the recorded Docker image (``narandill/<project>:<tag>``) and
the model path — never the cryptic config ids (``parakeet_cpp_0``…). Tables
show the original project + model names; charts get a short ``display`` label.
"""

from __future__ import annotations

# project (from image) -> engine family shown in the README cards
FAMILY_OF_PROJECT = {
    "nemotron-unified-asr": "parakeet.cpp",
    "parakeet-redux-stt": "parakeet.cpp",
    "phonon2-stt": "parakeet.cpp",
    "faster-whisper-stt": "faster-whisper",
    "kokoro-tts": "kokoro",
    "piper1-tts": "piper1-tts",
    "phonon31m-tts": "phonon-31m",
    "paradee-tts": "paradee",
    "moonshine-streaming-stt": "moonshine",
    "canary-flash-stt": "canary",
    "parakeet-tdt-stt": "parakeet-tdt",
    "parakeet-tdt-cpp-stt": "parakeet-tdt",
    "parakeet-tdt-ort-stt": "parakeet-tdt",
    "nemotron-streaming-stt": "nemotron-streaming",
    "nemotron-transcribe-stt": "nemotron-transcribe",
    "pocket-tts": "pocket-tts",
}

# Color = identity, per engine FAMILY, consistent across every chart.
# Real brand colors where they exist; the rest stay on the Okabe-Ito palette.
BRAND_COLORS = {
    "parakeet.cpp": "#76B900",  # NVIDIA green — the runtime carries NVIDIA parakeet models
    "piper1-tts": "#41BDF5",  # assistant-app blue — piper's ecosystem hue
}
# Okabe-Ito identity hues for families without a brand color
DEFAULT_FAMILY_COLORS = {
    "faster-whisper": "#E69F00",  # orange
    "kokoro": "#009E73",  # green
    "phonon-31m": "#CC79A7",  # pink
    "paradee": "#F0E442",  # yellow
    "moonshine": "#009E73",  # green (unused within the STT chart set)
    "canary": "#F0E442",  # yellow — a canary, obviously
    "parakeet-tdt": "#CC79A7",  # pink (unused within the STT chart set)
    "nemotron-streaming": "#0072B2",  # blue
    "nemotron-transcribe": "#00A3E0",  # NVIDIA azure
    "pocket-tts": "#E69F00",  # orange
}
FAMILY_COLORS = {**DEFAULT_FAMILY_COLORS, **BRAND_COLORS}

# Color = identity of the MODEL (the chart label), consistent across every
# chart — the parakeet.cpp runtime carries several distinct models, so the
# family hue would collapse them. The same model in two variants keeps ONE
# hue: variant by marker shape (circle CPU / square GPU) + label.
MODEL_COLORS = {
    # STT
    "nemotron-unified 0.6B q8_0": "#76B900",  # NVIDIA green (brand)
    "nemotron-unified 0.6B q4_k": "#76B900",  # same model — quant variant
    "phonon-2.5 q8_0": "#56B4E9",  # Okabe-Ito sky blue
    "phonon-2.5 q4_k": "#56B4E9",  # same model — quant variant
    "parakeet-redux 178M q8_0": "#D55E00",  # Okabe-Ito vermillion
    "redux packed (CPU)": "#D55E00",  # same model as above — CPU variant
    "faster-whisper tiny int8": "#E69F00",  # Okabe-Ito orange
    # new STT (2026-11) — hues unused within the STT chart set
    "moonshine-streaming medium int8": "#009E73",  # Okabe-Ito green
    "moonshine-streaming medium fp32 (ORT)": "#009E73",  # same family, GPU driver
    "canary-180m-flash int8": "#F0E442",  # Okabe-Ito yellow (canary!)
    "parakeet-tdt 0.6B v3 int8": "#CC79A7",  # Okabe-Ito pink
    "parakeet-tdt 0.6B v3 q4_k (cpp)": "#CC79A7",  # same model — quant variant
    "parakeet-tdt 0.6B v3 int4 (ORT)": "#CC79A7",  # same model — quant variant
    "nemotron-streaming 0.6B int8 (160 ms)": "#0072B2",  # Okabe-Ito blue
    "nemotron-transcribe 30B-A4B fp8": "#00A3E0",  # NVIDIA azure
    # TTS
    "kokoro 82M int8": "#009E73",  # Okabe-Ito green
    "paradee 8M int8 (GPU)": "#F0E442",  # Okabe-Ito yellow
    "paradee 8M int8 (CPU)": "#F0E442",  # same model — backend variant
    "piper1-tts libritts-r medium": "#41BDF5",  # assistant-app blue (brand)
    "phonon-31m (CPU)": "#CC79A7",  # Okabe-Ito pink
    "pocket-tts 100M": "#E69F00",  # Okabe-Ito orange
    "pocket-tts 18M": "#E69F00",  # same family — size variant
    "pocket-tts 7M": "#E69F00",  # same family — size variant
}


def color(row: dict) -> str:
    """Identity color for a benchmark row: per model, fallback to the family
    hue for configs not in MODEL_COLORS."""
    return MODEL_COLORS.get(display(row)) or FAMILY_COLORS.get(family(row), "#0072B2")


EMOJI = {
    "parakeet.cpp": "🦜",
    "faster-whisper": "⚡",
    "kokoro": "🗣️",
    "piper1-tts": "🎺",
    "phonon-31m": "🌊",
    "paradee": "✨",
    "moonshine": "🌙",
    "canary": "🐤",
    "parakeet-tdt": "🦜",
    "nemotron-streaming": "🔊",
    "nemotron-transcribe": "🎙️",
    "pocket-tts": "🎒",
}

# Packages registry for the root README "Packages" tables (bench/readme.py
# fills in image name + version from each package's build.sh, so versions can
# never drift). Key = directory/image name under packages/<task>/; table rows
# sort by (family, name). Golden rule: register every new package here.
PACKAGES = {
    "faster-whisper-stt": {
        "what": "faster-whisper 1.2.1 on our CTranslate2 4.8.4 (sm_87+sm_110)",
        "streaming": "**SSE partials** (per decode window)",
    },
    "nemotron-unified-asr": {
        "what": "nvidia nemotron-unified-asr 0.6B (q8_0 GPU + q4_k Orin-budget) on parakeet.cpp",
        "streaming": "**true buffered** (0.16–2.08 s)",
    },
    "parakeet-redux-stt": {
        "what": "moondream parakeet-redux 178M (q8_0) GPU + packed CPU",
        "streaming": "VAD-chunked (opt-in)",
    },
    "phonon2-stt": {
        "what": "fermion phonon-2.5 (q8_0 GPU + q4_k Orin-budget + packed CPU)",
        "streaming": "VAD-chunked (opt-in)",
    },
    "parakeet-tdt-cpp-stt": {
        "what": "nvidia parakeet-tdt-0.6b-v3 q4_k GGUF (Orin budget) on parakeet.cpp",
        "streaming": "VAD-chunked (opt-in)",
    },
    "parakeet-tdt-ort-stt": {
        "what": "nvidia parakeet-tdt-0.6b-v3 int4 MatMulNBits (391 MB, featurizer incl.) on our onnxruntime-gpu",
        "streaming": "VAD-chunked (opt-in)",
    },
    "piper1-tts": {
        "what": "piper-tts 1.8.0 on our onnxruntime-gpu 1.31.1",
        "streaming": "**per-sentence chunks** (pcm)",
    },
    "kokoro-tts": {
        "what": "Kokoro-82M v1.0 static-QLinear int8 ONNX on onnxruntime-gpu (sm_87+sm_110a)",
        "streaming": "`create_stream()`",
    },
    "phonon31m-tts": {
        "what": "gradium/phonon-31m-en via `ptts` — **CPU-only by design** (307 MB)",
        "streaming": "**true streaming** (TTFA ~76 ms p95)",
    },
    "paradee-tts": {
        "what": "Paradee-8M v1.2 int8 ONNX — a Kokoro distillation (4 voices)",
        "streaming": "sentence-chunked",
    },
    "moonshine-streaming-stt": {
        "what": "Moonshine Streaming Medium 245M via moonshine-voice (official ORT runtime)",
        "streaming": "**native incremental** (live partials)",
    },
    "canary-flash-stt": {
        "what": "NVIDIA Canary-180M-Flash int8 (en/de/es/fr + X↔EN) via sherpa-onnx",
        "streaming": "VAD-chunked (opt-in)",
    },
    "parakeet-tdt-stt": {
        "what": "NVIDIA Parakeet TDT 0.6B v3 int8 (25 languages) via sherpa-onnx",
        "streaming": "VAD-chunked (opt-in)",
    },
    "nemotron-streaming-stt": {
        "what": "NVIDIA Nemotron Speech Streaming EN 0.6B int8 (160 ms lookahead) via sherpa-onnx",
        "streaming": "**true native** (cache-aware, graph-chunked)",
    },
    "pocket-tts": {
        "what": "Kyutai Pocket TTS — 100M flagship + 18M Orin-budget (official pkg), streaming + voice cloning",
        "streaming": "**true streaming** (~200 ms TTFA)",
    },
    "nemotron-transcribe-stt": {
        "what": "NVIDIA Nemotron 3.5 Transcribe 30B-A4B fp8 (40 langs, speaker tags, CTC timestamps) on vLLM + NeMo Speech; adapter chunking >30 min",
        "streaming": "**SSE partial** single-shot; long-audio = single final frame",
    },
}


def project(row: dict) -> str:
    """Original project name, from the recorded image."""
    img = row.get("image") or ""
    name = img.split("/")[-1].split(":")[0]
    return name or row.get("engine", "?")


def family(row: dict) -> str:
    return FAMILY_OF_PROJECT.get(project(row), project(row))


MEDALS = {1: "🥇\u00a0", 2: "🥈\u00a0", 3: "🥉\u00a0"}


def medal(row: dict) -> str:
    """Medal emoji for the composite top 3 — used in tables (GitHub renders them)."""
    return MEDALS.get(row.get("rank"), "")


def _model_base(row: dict) -> str:
    m = str(row.get("model") or "")
    base = m.rsplit("/", 1)[-1]
    return base.removesuffix(".gguf").removesuffix(".onnx")


def display(row: dict) -> str:
    """Short chart label: original engine + model variant."""
    proj = project(row)
    model = str(row.get("model") or "").lower()
    backend = (row.get("requested_backend") or "").lower()
    if proj == "nemotron-unified-asr":
        return (
            "nemotron-unified 0.6B q4_k"
            if "q4_k" in model
            else "nemotron-unified 0.6B q8_0"
        )
    if proj == "phonon2-stt":
        return "phonon-2.5 q4_k" if "q4_k" in model else "phonon-2.5 q8_0"
    if proj == "parakeet-tdt-cpp-stt":
        return "parakeet-tdt 0.6B v3 q4_k (cpp)"
    if proj == "parakeet-tdt-ort-stt":
        return "parakeet-tdt 0.6B v3 int4 (ORT)"
    if proj == "parakeet-redux-stt":
        return "redux packed (CPU)" if "packed" in model else "parakeet-redux 178M q8_0"
    if proj == "faster-whisper-stt":
        return "faster-whisper tiny int8"
    if proj == "kokoro-tts":
        return "kokoro 82M int8"
    if proj == "phonon31m-tts":
        return "phonon-31m (CPU)"
    if proj == "paradee-tts":
        return "paradee 8M int8 (GPU)" if backend == "cuda" else "paradee 8M int8 (CPU)"
    if proj == "piper1-tts":
        return "piper1-tts libritts-r medium"
    if proj == "moonshine-streaming-stt":
        if str(row.get("engine_id") or "").startswith("moonshine_ort"):
            return "moonshine-streaming medium fp32 (ORT)"
        return "moonshine-streaming medium int8"
    if proj == "canary-flash-stt":
        return "canary-180m-flash int8"
    if proj == "parakeet-tdt-stt":
        return "parakeet-tdt 0.6B v3 int8"
    if proj == "nemotron-streaming-stt":
        return "nemotron-streaming 0.6B int8 (160 ms)"
    if proj == "nemotron-transcribe-stt":
        return "nemotron-transcribe 30B-A4B fp8"
    if proj == "pocket-tts":
        lang = str((row.get("opts") or {}).get("language") or "")
        if "18m" in lang:
            return "pocket-tts 18M"
        if "7m" in lang:
            return "pocket-tts 7M"
        return "pocket-tts 100M"
    base = _model_base(row) or proj
    return f"{proj} · {base}"

#!/usr/bin/env bash
# Build nemotron-transcribe-stt for Jetson Thor + Orin (sm_110 + sm_87) on JP 7.2.1.
# Usage: ./build.sh [--push]
# Decoupling overrides: BASE_IMAGE=... NEMOTRANSCRIBE_VARIANT={bf16,fp8,nvfp4}
set -euo pipefail
cd "$(dirname "$0")"
VERSION="${VERSION:-0.1.0}"
REPO="${DOCKER_REPO:-narandill}"

TAGS=(
  -t "${REPO}/nemotron-transcribe-stt:${VERSION}"
  -t "${REPO}/nemotron-transcribe-stt:latest"
)

echo "Building ${REPO}/nemotron-transcribe-stt:${VERSION}"
docker build "${TAGS[@]}" .

if [ "${1:-}" = "--push" ]; then
  docker push "${REPO}/nemotron-transcribe-stt:${VERSION}"
  docker push "${REPO}/nemotron-transcribe-stt:latest"
fi

echo "Done. Run e.g.:"
echo "  docker run --runtime nvidia -e NVIDIA_DISABLE_REQUIRE=1 --rm -p 8080:8080 ${REPO}/nemotron-transcribe-stt:${VERSION}"

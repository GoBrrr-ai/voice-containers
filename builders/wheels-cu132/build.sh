#!/usr/bin/env bash
# Build the shared wheels builder (cu132). Byte-identical instruction stream to
# the original build -> replays from BuildKit cache in seconds when available.
set -euo pipefail
cd "$(dirname "$0")"
TAG="${TAG:-narandill/edge-wheels:cu132}"
# PARALLEL_JOBS=0 -> nproc (default); set lower on shared hosts
# GH_TOKEN_BUILD (optional): github personal token passed to the builder as a
#   BuildKit secret for the git clones; unset => anonymous.
SECRET_ARGS=()
[ -n "${GH_TOKEN_BUILD:-}" ] && SECRET_ARGS=(--secret "id=ghtoken,env=GH_TOKEN_BUILD")
docker build --build-arg PARALLEL_JOBS="${PARALLEL_JOBS:-0}" --target builder -t "$TAG" "${SECRET_ARGS[@]}" .
echo "Done: $TAG"
echo "Wheels:"
docker run --rm --runtime=runc --entrypoint ls "$TAG" /wheels

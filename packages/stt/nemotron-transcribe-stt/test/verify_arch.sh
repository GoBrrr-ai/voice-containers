#!/usr/bin/env bash
# Verify SASS coverage of the CUDA artifacts in a built image (no GPU touched).
# Copies the key shared libs out via docker cp, runs cuobjdump from the devel image.
# Usage: ./verify_arch.sh <image>
set -euo pipefail

IMAGE="${1:?usage: verify_arch.sh <image>}"
DEVEL="nvidia/cuda:13.2.1-devel-ubuntu24.04"
PYVER="${PYVER:-3.14}"
WORK="$(mktemp -d /tmp/verify-arch-nemotron-XXXXXX)"
CID="verify-arch-nemotron-$$"
trap 'docker rm -f "$CID" >/dev/null 2>&1 || true; rm -rf "$WORK"' EXIT

docker create --name "$CID" "$IMAGE" >/dev/null

mkdir -p "$WORK/lib"
for f in \
  "vllm/_moe_C_stable_libtorch.abi3.so" \
  "torch/lib/libtorch_cuda.so" ; do
  docker cp "$CID:/usr/local/lib/python${PYVER}/dist-packages/$f" "$WORK/lib/" 2>/dev/null \
    || docker cp "$CID:/usr/local/lib/python${PYVER}/dist-packages/${f##*/}" "$WORK/lib/" 2>/dev/null \
    || echo "!! could not copy $f (path may differ in $IMAGE)" >&2
done

: > "$WORK/files.txt"
for f in "$WORK"/lib/_moe_C_stable_libtorch.abi3.so; do
  [ -f "$f" ] && echo "REQUIRE /verify/${f#"$WORK"/}" >> "$WORK/files.txt"
done
for f in "$WORK"/lib/libtorch_cuda.so; do
  [ -f "$f" ] && echo "INFO /verify/${f#"$WORK"/}" >> "$WORK/files.txt"
done
if [ ! -s "$WORK/files.txt" ]; then
  echo "no CUDA artifacts found in $IMAGE"; exit 1
fi

docker run --rm --runtime=runc -i -v "$WORK":/verify:ro --entrypoint bash "$DEVEL" \
  < "$(dirname "$0")/_verify_arch_inner.sh"

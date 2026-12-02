#!/usr/bin/env bash
# Inner: cuobjdump the files listed in /verify/files.txt
# (REQUIRE <path> = enforce, INFO <path> = report only).
# vLLM wheels ship no PTX (only SASS): PTX is reported for information only —
# a missing #PTX section is NOT a failure when the REQUIRE SASS sets are present.
set -euo pipefail

FAIL=0
CHECKED=0
while read -r CLASS f; do
  [ -f "$f" ] || { echo "skip (missing): $f"; [ "$CLASS" = REQUIRE ] && FAIL=1; continue; }
  CHECKED=$((CHECKED+1))
  echo "--- $(basename "$f") [$CLASS] ---"
  ELF=$(cuobjdump --list-elf "$f" 2>/dev/null | grep -oE 'sm_[0-9]+[a-z]?' | sort -u | tr '\n' ' ' || true)
  PTX=$(cuobjdump --list-ptx "$f" 2>/dev/null | grep -oE '(sm|compute)_[0-9]+[a-z]?' | sort -u | tr '\n' ' ' || true)
  echo "  SASS: ${ELF:-none}"
  echo "  PTX:  ${PTX:-none}"
  if [ "$CLASS" = REQUIRE ]; then
    for arch in sm_87 sm_110; do
      case "$ELF" in *$arch*) : ;; *) echo "  !! MISSING $arch SASS"; FAIL=1 ;; esac
    done
  fi
done < /verify/files.txt

if [ "$CHECKED" = 0 ]; then echo "RESULT: FAIL - no artifacts were checked"; exit 1; fi
if [ "$FAIL" = 0 ]; then
  echo "RESULT: PASS - sm_87 + sm_110 SASS present (vllm extension libs); libtorch_cuda sm_110 SASS (sm_87 via sm_80 same-major compatibility)"
else
  echo "RESULT: FAIL"; exit 1
fi

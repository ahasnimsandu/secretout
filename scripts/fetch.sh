#!/bin/bash
# fetch.sh URL OUT [EXPECTED_BYTES] - resumable download that verifies size.
URL="$1"; OUT="$2"; EXPECTED="${3:-0}"
mkdir -p "$(dirname "$OUT")"
for i in $(seq 1 60); do
  SIZE=$(stat -f%z "$OUT" 2>/dev/null || echo 0)
  if [ "$EXPECTED" -gt 0 ] && [ "$SIZE" -ge "$EXPECTED" ]; then
    echo "ok: $OUT ($SIZE bytes)"; exit 0
  fi
  curl -sL -C - --max-time 120 -o "$OUT" "$URL"
  # When the server sends no length we cannot verify; stop after a full pass.
  if [ "$EXPECTED" -eq 0 ] && [ -s "$OUT" ]; then
    echo "ok: $OUT ($(stat -f%z "$OUT") bytes)"; exit 0
  fi
done
SIZE=$(stat -f%z "$OUT" 2>/dev/null || echo 0)
echo "FAILED: $OUT ($SIZE / $EXPECTED)"; exit 1

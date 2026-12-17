#!/bin/bash
# Robust resumable download of the VSR model weights.
URL="https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/lipread_ctc.int8.onnx"
OUT="models/lipread_ctc.int8.onnx"
EXPECTED=203357712
for i in $(seq 1 40); do
  SIZE=$(stat -f%z "$OUT" 2>/dev/null || echo 0)
  if [ "$SIZE" -ge "$EXPECTED" ]; then
    echo "done: $SIZE bytes"
    exit 0
  fi
  echo "attempt $i: have $SIZE / $EXPECTED"
  curl -sL -C - --max-time 560 -o "$OUT" "$URL"
done
SIZE=$(stat -f%z "$OUT" 2>/dev/null || echo 0)
echo "final: $SIZE / $EXPECTED"
[ "$SIZE" -ge "$EXPECTED" ]

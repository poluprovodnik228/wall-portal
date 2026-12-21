#!/usr/bin/env bash
# Download the pinned MediaPipe Face Landmarker model into the app's assets.
# The model is intentionally gitignored: only its pinned URL and SHA-256 live
# in the repository.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/app/src/main/assets/face_landmarker.task"
URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
EXPECTED_SHA256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"

mkdir -p "$(dirname "$DEST")"
if [[ -f "$DEST" ]] && echo "$EXPECTED_SHA256  $DEST" | sha256sum -c - >/dev/null 2>&1; then
  echo "Face Landmarker model already present: $DEST"
  exit 0
fi

echo "Downloading pinned Face Landmarker model..."
curl -fsSL "$URL" -o "$DEST.tmp"
echo "$EXPECTED_SHA256  $DEST.tmp" | sha256sum -c -
mv "$DEST.tmp" "$DEST"
echo "Saved: $DEST"

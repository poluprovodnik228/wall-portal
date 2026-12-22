#!/usr/bin/env bash
# Download the pinned MediaPipe Face Landmarker model into the app's assets.
# The model is intentionally gitignored: only its pinned URL and SHA-256 live
# in the repository.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ASSETS="$ROOT/app/src/main/assets"
mkdir -p "$ASSETS"

download_pinned() {
  local dest="$1" url="$2" sha="$3" name="$4"
  if [[ -f "$dest" ]] && echo "$sha  $dest" | sha256sum -c - >/dev/null 2>&1; then
    echo "$name already present: $dest"
    return 0
  fi
  echo "Downloading pinned $name..."
  curl -fsSL "$url" -o "$dest.tmp"
  echo "$sha  $dest.tmp" | sha256sum -c -
  mv "$dest.tmp" "$dest"
  echo "Saved: $dest"
}

download_pinned \
  "$ASSETS/face_landmarker.task" \
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" \
  "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff" \
  "Face Landmarker model"

download_pinned \
  "$ASSETS/blaze_face_full_range.tflite" \
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_full_range/float16/1/blaze_face_full_range.tflite" \
  "3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b" \
  "BlazeFace full-range detector"

download_pinned \
  "$ASSETS/pose_landmarker_lite.task" \
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task" \
  "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a" \
  "Pose Landmarker Lite model"

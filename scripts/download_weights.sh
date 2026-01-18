#!/usr/bin/env bash
set -euo pipefail

mkdir -p weights
if [ -f "weights/yolov3.weights" ]; then
  echo "weights/yolov3.weights already exists"
  exit 0
fi

URL="https://pjreddie.com/media/files/yolov3.weights"
echo "Downloading YOLOv3 weights..."
if command -v curl >/dev/null 2>&1; then
  curl -L "$URL" -o weights/yolov3.weights
elif command -v wget >/dev/null 2>&1; then
  wget "$URL" -O weights/yolov3.weights
else
  echo "Neither curl nor wget found."
  exit 1
fi

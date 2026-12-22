#!/usr/bin/env bash
# Download the pretrained models the service needs into models/ (not committed) and verify their checksums.
set -euo pipefail

mkdir -p models

YUNET_URL="https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
YUNET_SHA256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"

curl -fsSL -o models/face_detection_yunet_2023mar.onnx "$YUNET_URL"
echo "$YUNET_SHA256  models/face_detection_yunet_2023mar.onnx" | shasum -a 256 -c -

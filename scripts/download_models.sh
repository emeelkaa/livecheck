#!/usr/bin/env bash
# Download the pretrained models the service needs into models/ (not committed) and verify their checksums.
#   YuNet face detector (OpenCV Zoo, MIT licence)
#   SFace face embedder (OpenCV Zoo, Apache-2.0 licence)
set -euo pipefail

ZOO="https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
mkdir -p models

download() {
    local url="$1" file="$2" sha256="$3"
    curl -fsSL -o "models/$file" "$url"
    echo "$sha256  models/$file" | shasum -a 256 -c -
}

download "$ZOO/face_detection_yunet/face_detection_yunet_2023mar.onnx" \
    face_detection_yunet_2023mar.onnx 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
download "$ZOO/face_recognition_sface/face_recognition_sface_2021dec.onnx" \
    face_recognition_sface_2021dec.onnx 0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79
EOF
chmod +x scripts/download_models.sh
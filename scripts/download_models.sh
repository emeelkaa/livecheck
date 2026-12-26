#!/usr/bin/env bash
# Download the models the service needs into models/ (not committed) and verify their checksums.
#   YuNet face detector  (OpenCV Zoo, MIT licence)
#   SFace face embedder  (OpenCV Zoo, Apache-2.0 licence)
#   Liveness CNN         (this project, GitHub release v0.1.0; trained within CelebA-Spoof)
set -euo pipefail

ZOO="https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
RELEASE="https://github.com/emeelkaa/livecheck/releases/download/v0.1.0"
mkdir -p models

check_sha256() {
    local sha256="$1" file="$2"
    if command -v sha256sum > /dev/null; then
        echo "$sha256  $file" | sha256sum -c -           # Linux (Docker)
    else
        echo "$sha256  $file" | shasum -a 256 -c -       # macOS
    fi
}

download() {
    local url="$1" file="$2" sha256="$3"
    curl -fsSL -o "models/$file" "$url"
    check_sha256 "$sha256" "models/$file"
}

download "$ZOO/face_detection_yunet/face_detection_yunet_2023mar.onnx" \
    face_detection_yunet_2023mar.onnx 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
download "$ZOO/face_recognition_sface/face_recognition_sface_2021dec.onnx" \
    face_recognition_sface_2021dec.onnx 0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79
download "$RELEASE/liveness_mobilenet_v3_large.onnx" \
    liveness_mobilenet_v3_large.onnx 1924bd30664db57262e1506cdeaba72beee0708186c3662e5203e3bdbd072e61
#!/usr/bin/env bash
# Downloads the MediaPipe models into models/: the hand landmarker, the face detector that
# gives sign locations a reference point, and the body pose landmarker used to draw the signing
# skeleton (the last two are used by the dictionary recognizer).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
BASE="https://storage.googleapis.com/mediapipe-models"
curl -sSfL -o models/hand_landmarker.task "$BASE/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
echo "Saved models/hand_landmarker.task"
curl -sSfL -o models/face_detector.tflite "$BASE/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
echo "Saved models/face_detector.tflite"
curl -sSfL -o models/pose_landmarker.task "$BASE/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
echo "Saved models/pose_landmarker.task"

#!/bin/sh
# Fetch the official MediaPipe models into this folder.
cd "$(dirname "$0")"
B=https://storage.googleapis.com/mediapipe-models
curl -fLO $B/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite
curl -fLO $B/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite
curl -fLO $B/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
curl -fLO $B/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task

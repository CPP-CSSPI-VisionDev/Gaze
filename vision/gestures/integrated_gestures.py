"""GAZE gesture integration.

Switch 1: Ryan's right-arm gesture.
Switch 2: Kevin's left-arm gesture.

Both switches initially start ON.
Commands are printed when gestures activate.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from switch1_detector import Switch1Detector
from switch2.detector import Switch2Detector


MODEL_PATH = (
    Path(__file__).parent
    / "switch2"
    / "models"
    / "pose_landmarker_lite.task"
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)

    args = parser.parse_args()

    if not args.model.is_file():
        raise FileNotFoundError(
            f"Pose model not found: {args.model}"
        )

    # Configure MediaPipe Pose Landmarker
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(args.model)
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # Initialize gesture detectors
    switch1_detector = Switch1Detector()
    switch2_detector = Switch2Detector()

    # Both lights start ON
    switch1_on = True
    switch2_on = True

    # Temporary attention flag
    attention_allowed = True

    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    last_timestamp = -1

    try:
        with vision.PoseLandmarker.create_from_options(options) as pose:

            print("GAZE Gesture Integration Started")
            print("Switch 1: ON")
            print("Switch 2: ON")
            print("Press Q to quit")

            while True:
                ok, frame = cap.read()

                if not ok:
                    break

                # Convert frame to RGB
                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp = max(
                    last_timestamp + 1,
                    time.monotonic_ns() // 1_000_000
                )

                last_timestamp = timestamp

                # Process the frame once
                result = pose.detect_for_video(
                    image,
                    timestamp
                )

                points = (
                    result.pose_landmarks[0]
                    if result.pose_landmarks
                    else None
                )

                now = time.monotonic()

                # Detect both gestures
                switch1_triggered = switch1_detector.update(
                    points,
                    now,
                    attention_allowed
                )

                switch2_triggered = switch2_detector.update(
                    points,
                    now,
                    attention_allowed
                )

                # Switch 1 command
                if switch1_triggered:
                    switch1_on = not switch1_on

                    command = (
                        "switch 1 on"
                        if switch1_on
                        else "switch 1 off"
                    )

                    print(command, flush=True)

                # Switch 2 command
                if switch2_triggered:
                    switch2_on = not switch2_on

                    command = (
                        "switch 2 on"
                        if switch2_on
                        else "switch 2 off"
                    )

                    print(command, flush=True)

                # Display switch states
                cv2.putText(
                    frame,
                    f"Switch 1: {'ON' if switch1_on else 'OFF'}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0) if switch1_on else (0, 0, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Switch 2: {'ON' if switch2_on else 'OFF'}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0) if switch2_on else (0, 0, 255),
                    2
                )

                cv2.imshow("GAZE Integration", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
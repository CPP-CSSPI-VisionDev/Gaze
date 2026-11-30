#!/usr/bin/env python3
"""GAZE - Raspberry Pi runtime.

Combines the team's three pieces into one loop:

  * Head-pose attention gating   - Havish  (vision/gestures/head_gating/)
  * Switch 1, right-arm gesture  - Ryan    (vision/gestures/switch1_detector.py)
  * Switch 2, left-arm gesture   - Kevin   (vision/gestures/switch2/detector.py)
  * The integration loop          - Lahari  (vision/gestures/integrated_gestures.py)

What it does, in order, every frame:

  1. Run MediaPipe FaceMesh and work out whether the head is aimed at the
     camera lens. That is the "attention gate".
  2. ONLY while attention is granted, run the heavier MediaPipe Pose model
     and hand its landmarks to the two gesture detectors. Skipping Pose when
     nobody is looking is what makes this fast enough for a Pi 5, and it is
     the whole idea behind the project.
  3. When a gesture fires, flip that switch's state and tell the ESP32.

Put this file at: vision/gestures/gaze_pi.py
(It imports its neighbours by relative folder, so the location matters.)

Quick start on the Pi:

    # one-time: get both models (they are gitignored, not in the repo)
    mkdir -p vision/gestures/switch2/models
    curl --fail -L 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task' \
      -o vision/gestures/switch2/models/pose_landmarker_lite.task
    curl --fail -L 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task' \
      -o vision/gestures/switch2/models/face_landmarker.task

    # check imports and model without touching the camera
    python vision/gestures/gaze_pi.py --check

    # with a monitor attached, to see what is happening
    python vision/gestures/gaze_pi.py --camera 0

    # headless, talking to the ESP32
    python vision/gestures/gaze_pi.py --no-display \
      --esp-url 'http://192.168.4.1/switch{n}?state={state}'
"""

import argparse
import csv
import queue
import sys
import threading
import time
import urllib.request
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Imports from the team's own folders.
#
# This file sits in vision/gestures/, so we add that folder to Python's
# import path. That makes the sibling modules importable no matter which
# directory you launch the script from.
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from switch1_detector import Switch1Detector          # Ryan, right arm
from switch2.detector import Switch2Detector          # Kevin, left arm
from head_gating.head_pose import (                   # Havish, head pose
    AttentionGate,
    CameraModel,
    estimate_head_pose,
    LANDMARK_IDS,
    FACING,
    NOT_FACING,
    UNKNOWN,
)

# Default locations of Google's model files. Both are in .gitignore, so you
# must download them on the Pi before the first run.
#
# Two models run per frame:
#   face_landmarker  -> head orientation, the attention gate
#   pose_landmarker  -> body landmarks, the two arm gestures
DEFAULT_MODEL      = HERE / "switch2" / "models" / "pose_landmarker_lite.task"
DEFAULT_FACE_MODEL = HERE / "switch2" / "models" / "face_landmarker.task"


# ---------------------------------------------------------------------------
# Talking to the ESP32
# ---------------------------------------------------------------------------

class EspClient:
    """Sends switch commands to the ESP32 without freezing the vision loop.

    A plain HTTP request can take a second or more if the Wi-Fi link is weak.
    If we did that inline, the camera loop would stall and we would drop
    frames. So requests go onto a queue and a background thread sends them.

    url_template uses two placeholders:
        {n}     -> switch number, 1 or 2
        {state} -> the string "on" or "off"
    """

    def __init__(self, url_template, timeout=1.5):
        self.url_template = url_template
        self.timeout = timeout
        self.enabled = bool(url_template)
        self.sent = 0           # how many commands went out successfully
        self.failures = 0       # how many failed
        self.last_error = ""    # short name of the most recent failure
        self.queue = queue.Queue(maxsize=16)

        if self.enabled:
            # daemon=True means this thread will not stop the program exiting.
            threading.Thread(target=self._worker, daemon=True).start()

    def send(self, switch_number, state):
        """Queue one command. Returns immediately."""
        if not self.enabled:
            return
        try:
            self.queue.put_nowait((switch_number, state))
        except queue.Full:
            # The ESP is not keeping up. Drop the command rather than block.
            self.failures += 1
            self.last_error = "queue full"

    def _worker(self):
        """Background loop: pull one command off the queue and send it."""
        while True:
            switch_number, state = self.queue.get()
            url = self.url_template.format(n=switch_number, state=state)
            try:
                with urllib.request.urlopen(url, timeout=self.timeout) as response:
                    response.read(256)   # drain a little so the socket closes cleanly
                self.sent += 1
                self.last_error = ""
            except Exception as exc:
                self.failures += 1
                self.last_error = type(exc).__name__
            finally:
                self.queue.task_done()

    def summary(self):
        """One short line for the on-screen overlay."""
        if not self.enabled:
            return "ESP: off (printing only)"
        text = f"ESP: {self.sent} sent, {self.failures} failed"
        if self.last_error:
            text += f" ({self.last_error})"
        return text


# ---------------------------------------------------------------------------
# Attention hold
# ---------------------------------------------------------------------------

class AttentionHold:
    """Keeps attention granted for a few seconds after the head turns away.

    Why this exists: Kevin's gesture needs the arm raised and held for a full
    second, and people naturally glance at their own arm while doing it. If
    attention switched off the instant the head moved, the gesture would
    reset halfway through and nothing would ever trigger.

    Set seconds=0 to disable the hold and require the head to stay on the
    lens for the whole gesture.
    """

    def __init__(self, seconds):
        self.seconds = max(0.0, float(seconds))
        self.until = 0.0

    def update(self, facing_now, now):
        """Returns (attention_allowed, seconds_of_hold_left)."""
        if facing_now:
            self.until = now + self.seconds
            return True, self.seconds
        remaining = self.until - now
        if remaining > 0:
            return True, remaining
        return False, 0.0

    def reset(self):
        self.until = 0.0


# ---------------------------------------------------------------------------
# Command line options
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        description="GAZE on the Pi: head-pose attention gate + two arm gestures."
    )

    # --- camera ---
    p.add_argument("--camera", type=int, default=0,
                   help="Camera index. The Innomaker USB camera is usually 0.")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--no-mjpg", action="store_true",
                   help="Do not ask the camera for MJPG. Try this if capture fails.")

    # --- models ---
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                   help="Path to pose_landmarker_lite.task (body gestures)")
    p.add_argument("--face-model", type=Path, default=DEFAULT_FACE_MODEL,
                   help="Path to face_landmarker.task (head gate)")
    p.add_argument("--calibration",
                   help="Camera calibration JSON from calibrate_camera.py. "
                        "Without it the head angles are only approximate.")

    # --- head gate tuning (same meanings as Havish's attention_gate.py) ---
    p.add_argument("--enter", type=float, default=16.,
                   help="Degrees off-lens to START counting as facing.")
    p.add_argument("--exit", type=float, default=22.,
                   help="Degrees off-lens to STOP counting as facing. Keep above --enter.")
    p.add_argument("--frames", type=int, default=3,
                   help="Consecutive agreeing frames before the gate flips.")
    p.add_argument("--alpha", type=float, default=0.5,
                   help="Smoothing weight. Lower is smoother but slower.")
    p.add_argument("--min-face", type=int, default=100,
                   help="Smallest face width in pixels to trust. At 3-5 m you "
                        "will probably need to lower this or raise resolution.")
    p.add_argument("--min-blur", type=float, default=30.,
                   help="Reject faces blurrier than this.")
    p.add_argument("--max-error", type=float, default=0.03,
                   help="Max pose fit error relative to face width.")
    p.add_argument("--hold-seconds", type=float, default=3.,
                   help="Keep attention granted this long after the head turns "
                        "away. 0 disables.")

    # --- gestures ---
    p.add_argument("--always-pose", action="store_true",
                   help="Run the Pose model every frame, even when attention is "
                        "off. Slower, but useful while tuning gestures.")

    # --- ESP32 ---
    p.add_argument("--esp-url", default="",
                   help="URL template for switch commands, e.g. "
                        "'http://192.168.4.1/switch{n}?state={state}'. "
                        "Leave empty to only print commands.")
    p.add_argument("--esp-timeout", type=float, default=1.5,
                   help="Seconds to wait for the ESP32 before giving up.")

    # --- running and logging ---
    p.add_argument("--no-display", action="store_true",
                   help="Required when running headless on the Pi.")
    p.add_argument("--mirror", action="store_true",
                   help="Mirror the preview only. Never affects detection.")
    p.add_argument("--csv", help="Log every frame to this CSV for later review.")
    p.add_argument("--max-frames", type=int, default=0,
                   help="Stop after this many frames. 0 means run forever.")
    p.add_argument("--check", action="store_true",
                   help="Check imports, model file and ESP URL, then exit. "
                        "Does not open the camera.")
    return p


def validate(args):
    """Fail early with a clear message instead of crashing mid-run."""
    if not 0 < args.enter < args.exit < 90:
        raise ValueError("Need 0 < --enter < --exit < 90.")
    if args.frames < 1:
        raise ValueError("--frames must be at least 1.")
    if not 0 < args.alpha <= 1:
        raise ValueError("--alpha must be above 0 and at most 1.")
    if min(args.width, args.height, args.min_face) <= 0:
        raise ValueError("Resolution and --min-face must be positive.")
    if args.min_blur < 0 or args.max_error <= 0:
        raise ValueError("--min-blur must be >= 0 and --max-error must be > 0.")
    for label, path, url in (
        ("Pose", args.model,
         "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
         "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"),
        ("Face", args.face_model,
         "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
         "face_landmarker/float16/latest/face_landmarker.task"),
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"{label} model not found: {path}\n"
                "Download it with:\n"
                "  mkdir -p vision/gestures/switch2/models\n"
                f"  curl --fail -L '{url}' -o {path}"
            )
    if args.esp_url:
        # The template must contain both placeholders. Checking for the exact
        # text matters: .format() on a string with no placeholders quietly
        # returns it unchanged, so a typo would otherwise sail through and
        # every switch command would hit the same wrong URL.
        missing = [name for name in ("{n}", "{state}") if name not in args.esp_url]
        if missing:
            raise ValueError(
                f"--esp-url is missing {' and '.join(missing)}. Example: "
                "'http://192.168.4.1/switch{n}?state={state}'"
            )
        try:
            args.esp_url.format(n=1, state="on")
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError(
                "--esp-url has a placeholder I do not understand. Only {n} and "
                "{state} are allowed."
            ) from exc


def open_camera(args):
    """Open the USB camera and ask for settings that matter on a Pi."""
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera {args.camera}. Check it is plugged in and that "
            "nothing else is using it (try: v4l2-ctl --list-devices)."
        )

    # MJPG first. Many USB cameras only give 30 FPS at 720p in MJPG; in raw
    # YUYV the same camera drops to about 10 FPS or less.
    if not args.no_mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    # A small buffer keeps us looking at a recent frame rather than an old one.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


# ---------------------------------------------------------------------------
# The head gate: one frame in, a status out
# ---------------------------------------------------------------------------

def read_head_pose(image, frame, face_landmarker, timestamp_ms, camera, args):
    """Estimate head pose for one frame.

    Returns (pose, box, reason):
        pose   - a HeadPose, or None if we could not trust the frame
        box    - the face bounding box (x1, y1, x2, y2), or None
        reason - short text saying why, for the overlay and the CSV

    These are the same quality checks Havish uses in attention_gate.py. They
    exist because MediaPipe will happily return a confident-looking face that
    is too small, too blurry, half out of frame, or partly hidden.

    Note on the API: Havish's attention_gate.py uses mp.solutions.face_mesh,
    the older MediaPipe interface. That interface was removed in MediaPipe 1.x,
    so this uses FaceLandmarker from the Tasks API instead. Both return the
    same face landmark indices, so head_pose.py works unchanged either way.
    The landmark list here is already flat, where face_mesh wrapped it in a
    .landmark attribute.
    """
    height, width = frame.shape[:2]
    result = face_landmarker.detect_for_video(image, timestamp_ms)
    faces = getattr(result, "face_landmarks", None) or []

    if not faces:
        return None, None, "No face"
    if len(faces) > 1:
        return None, None, "Multiple faces - one person at a time"

    landmarks = faces[0]
    xy = np.array([(p.x * width, p.y * height) for p in landmarks])
    x1, y1 = np.floor(xy.min(axis=0)).astype(int)
    x2, y2 = np.ceil(xy.max(axis=0)).astype(int)
    box = (int(x1), int(y1), int(x2), int(y2))

    if x1 < 2 or y1 < 2 or x2 >= width - 2 or y2 >= height - 2:
        return None, box, "Face clipped by frame edge"
    if x2 - x1 < args.min_face or y2 <= y1:
        return None, box, f"Face too small ({x2 - x1}px, need {args.min_face})"

    # Laplacian variance is a cheap sharpness measure. Low value means blurry.
    crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    blur = cv2.Laplacian(cv2.resize(crop, (128, 128)), cv2.CV_64F).var()
    if blur < args.min_blur:
        return None, box, "Face blurred or low texture"

    pose = estimate_head_pose(landmarks, camera, x2 - x1, args.max_error)
    return pose, box, "Valid pose" if pose is not None else "Pose fit unreliable"


def box_jumped(previous_box, box):
    """True if the face box moved so much it is probably a different person.

    Compares overlap between the old and new boxes. Very little overlap means
    we should clear the gate's history rather than carry it over.
    """
    if previous_box is None or box is None:
        return False
    a, b, c, d = previous_box
    x1, y1, x2, y2 = box
    overlap = max(0, min(c, x2) - max(a, x1)) * max(0, min(d, y2) - max(b, y1))
    union = (c - a) * (d - b) + (x2 - x1) * (y2 - y1) - overlap
    return overlap / max(1, union) < 0.25


# ---------------------------------------------------------------------------
# Drawing the preview
# ---------------------------------------------------------------------------

def draw_overlay(display, camera, pose, box, status, reason, hold_left,
                 switch_state, switch2_status, fps, esp_text, args):
    """Draw boxes and text on the preview. Display only, never detection."""
    colors = {FACING: (0, 220, 0), NOT_FACING: (0, 0, 255), UNKNOWN: (0, 220, 255)}
    color = colors[status]

    if box is not None:
        cv2.rectangle(display, box[:2], box[2:], color, 2)

    # The magenta arrow points the way the head is facing. Handy when you are
    # deciding where to mount the camera.
    if pose is not None:
        rvec, _ = cv2.Rodrigues(pose.rotation)
        arrow, _ = cv2.projectPoints(
            np.array([[0., 0., 0.], [0., 0., -5.]]),
            rvec, pose.translation, camera.matrix, camera.distortion)
        start, end = arrow.reshape(-1, 2).astype(int)
        cv2.arrowedLine(display, tuple(start), tuple(end), (255, 0, 255), 2)

    if args.mirror:
        display = cv2.flip(display, 1)

    gate_line = f"GATE: {status}"
    if hold_left > 0 and status != FACING:
        gate_line += f"  (hold {hold_left:.1f}s)"
    gate_line += f"  |  {reason}"

    angles = "--" if pose is None else (
        f"yaw {pose.yaw:+.1f}  pitch {pose.pitch:+.1f}  "
        f"off-lens {pose.angular_error:.1f} deg"
    )

    lines = [
        gate_line,
        angles,
        f"SWITCH 1: {'ON' if switch_state[1] else 'OFF'}   "
        f"SWITCH 2: {'ON' if switch_state[2] else 'OFF'}",
        f"S2: {switch2_status}",
        f"{fps:.1f} FPS  |  "
        f"{'CALIBRATED' if camera.calibrated else 'APPROXIMATE INTRINSICS'}  |  "
        f"{esp_text}  |  Q: quit",
    ]

    width = display.shape[1]
    cv2.rectangle(display, (0, 0), (width, 28 * len(lines) + 8), (20, 20, 20), -1)
    scale = min(0.6, width / 1200)
    for row, line in enumerate(lines):
        cv2.putText(display, line, (10, 24 + row * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    return display


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = build_parser().parse_args()
    validate(args)

    if args.check:
        print("Imports OK: switch1_detector, switch2.detector, head_gating.head_pose")
        print(f"Pose model found: {args.model}")
        print(f"Face model found: {args.face_model}")
        print(f"Calibration: {args.calibration or 'none (angles will be approximate)'}")
        if args.esp_url:
            print(f"ESP example URL: {args.esp_url.format(n=1, state='on')}")
        else:
            print("ESP: not configured, commands will only be printed")
        return

    # MediaPipe is slow to import, so do it after the cheap checks above.
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    gate = AttentionGate(args.enter, args.exit, args.frames, args.alpha)
    hold = AttentionHold(args.hold_seconds)
    switch1_detector = Switch1Detector()
    switch2_detector = Switch2Detector()
    esp = EspClient(args.esp_url, args.esp_timeout)

    # Both lights start ON, matching Lahari's integration and Kevin's demo.
    switch_state = {1: True, 2: True}

    # The head gate. num_faces=2 so that a second person in frame is detected
    # and rejected, rather than silently gating on whoever was found first.
    face_options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(args.face_model)),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=2,
        min_face_detection_confidence=0.7,
        min_face_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    pose_options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(args.model)),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = open_camera(args)
    camera = None
    previous_box = None
    last_timestamp = -1
    previous_status = None
    frame_number = 0
    fps = 0.0
    previous_time = time.perf_counter()
    last_report = previous_time

    print("GAZE Pi runtime started.")
    print(f"Switch 1: ON   Switch 2: ON   hold={args.hold_seconds}s   "
          f"always_pose={args.always_pose}")
    if not args.no_display:
        print("Press Q in the preview window to quit.")

    try:
        with ExitStack() as stack:
            face_landmarker = stack.enter_context(
                mp_vision.FaceLandmarker.create_from_options(face_options))
            landmarker = stack.enter_context(
                mp_vision.PoseLandmarker.create_from_options(pose_options))

            log = None
            if args.csv:
                log = csv.writer(stack.enter_context(
                    open(args.csv, "w", newline="")))
                log.writerow([
                    "frame", "time_seconds", "gate_status", "reason",
                    "off_lens_degrees", "attention_allowed", "pose_ran",
                    "switch1_triggered", "switch2_triggered",
                    "switch1_state", "switch2_state", "switch2_detector_status",
                    "fps",
                ])
            start_time = time.monotonic()

            while True:
                ok, raw = cap.read()
                if not ok or raw is None:
                    raise RuntimeError(
                        "Camera stopped delivering frames. Check the USB cable "
                        "and whether the Pi browned out.")

                height, width = raw.shape[:2]

                # Build the camera model once we know the real frame size.
                # Cameras often ignore the resolution you asked for.
                if camera is None:
                    camera = CameraModel.load(args.calibration, width, height)
                    print("Calibrated intrinsics" if camera.calibrated else
                          "WARNING: approximate intrinsics. Run "
                          "calibrate_camera.py before you trust the angles.",
                          flush=True)
                if (width, height) != (camera.width, camera.height):
                    raise RuntimeError("Frame size changed mid-run; "
                                       "calibration no longer applies.")

                # Both models run in VIDEO mode, which requires timestamps
                # that always increase. One shared counter per frame satisfies
                # both, even though the pose model only sees some frames.
                timestamp_ms = max(last_timestamp + 1,
                                   time.monotonic_ns() // 1_000_000)
                last_timestamp = timestamp_ms

                # Convert once and reuse for both models.
                rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                # ---- step 1: the head gate ----
                pose, box, reason = read_head_pose(
                    image, raw, face_landmarker, timestamp_ms, camera, args)
                if box_jumped(previous_box, box):
                    gate.reset()
                    hold.reset()
                previous_box = box

                status = gate.update(pose)
                now = time.monotonic()
                attention_allowed, hold_left = hold.update(status == FACING, now)

                # ---- step 2: gestures, only when we are being looked at ----
                points = None
                pose_ran = False
                if attention_allowed or args.always_pose:
                    pose_ran = True
                    pose_result = landmarker.detect_for_video(image, timestamp_ms)
                    if pose_result.pose_landmarks:
                        points = pose_result.pose_landmarks[0]

                # Both detectors are called every frame even when points is
                # None. That is deliberate: passing None is how they clear
                # their history, which is what should happen when attention
                # drops or the body leaves the frame.
                switch1_triggered = switch1_detector.update(
                    points, now, attention_allowed)
                switch2_triggered = switch2_detector.update(
                    points, now, attention_allowed)

                # ---- step 3: act on the gestures ----
                for number, triggered in ((1, switch1_triggered),
                                          (2, switch2_triggered)):
                    if not triggered:
                        continue
                    switch_state[number] = not switch_state[number]
                    state = "on" if switch_state[number] else "off"
                    print(f"switch {number} {state}", flush=True)
                    esp.send(number, state)

                # ---- housekeeping: FPS, logging, preview ----
                current_time = time.perf_counter()
                instant_fps = 1 / max(current_time - previous_time, 1e-6)
                # Smooth the FPS so the number on screen is readable.
                fps = instant_fps if frame_number == 0 else 0.2 * instant_fps + 0.8 * fps
                previous_time = current_time

                switch2_status = getattr(switch2_detector, "status", "")

                if log:
                    log.writerow([
                        frame_number, round(now - start_time, 3), status, reason,
                        "" if pose is None else round(pose.angular_error, 2),
                        int(attention_allowed), int(pose_ran),
                        int(switch1_triggered), int(switch2_triggered),
                        int(switch_state[1]), int(switch_state[2]),
                        switch2_status, round(fps, 2),
                    ])

                # Headless: print only when something changes, plus a slow
                # heartbeat. Printing every frame would flood the log.
                if args.no_display:
                    if status != previous_status:
                        print(f"gate: {status} ({reason})", flush=True)
                    if current_time - last_report >= 5.0:
                        print(f"{fps:.1f} FPS | gate {status} | "
                              f"pose {'on' if pose_ran else 'skipped'} | "
                              f"S1 {'ON' if switch_state[1] else 'OFF'} "
                              f"S2 {'ON' if switch_state[2] else 'OFF'} | "
                              f"{esp.summary()}", flush=True)
                        last_report = current_time
                previous_status = status

                if not args.no_display:
                    display = draw_overlay(
                        raw.copy(), camera, pose, box, status, reason, hold_left,
                        switch_state, switch2_status, fps, esp.summary(), args)
                    cv2.imshow("GAZE - Pi", display)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break

                frame_number += 1
                if args.max_frames and frame_number >= args.max_frames:
                    break

    except KeyboardInterrupt:
        print("\nStopped by Ctrl-C.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"Ran {frame_number} frames at about {fps:.1f} FPS. {esp.summary()}")
        if fps and fps < 8:
            print("NOTE: under 8 FPS. Switch 1 looks at wrist movement over a "
                  "0.2-0.55 second window, so it needs several frames in that "
                  "window to fire. Lower the resolution or loosen the Switch 1 "
                  "thresholds in switch1_detector.py.")


if __name__ == "__main__":
    main()

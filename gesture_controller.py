"""
gesture_controller.py — Main orchestrator for the Hand Gesture Control System.

Architecture:
  - CameraThread: Reads frames, applies lighting normalization, feeds queue.
  - MainThread:   Consumes frames, runs MediaPipe, filters landmarks,
                  detects gestures, executes commands, and renders HUD.

Uses a thread-safe queue (maxsize=2) to decouple camera I/O from
the processing pipeline, preventing frame drops from blocking inference.

NOTE: Uses the MediaPipe Tasks API (0.10.33+) with HandLandmarker
      instead of the deprecated mp.solutions.hands interface.
"""

import os
import queue
import sys
import threading
import time

import cv2
import mediapipe as mp
import numpy as np

import config
from command_executor import CommandExecutor
from filters import LandmarkSmoother
from gesture_detector import GestureDetector
from hud import HUD

# ---- MediaPipe Tasks API aliases ----
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


class GestureController:
    """
    Production-ready hand gesture controller with multi-threaded
    camera ingestion, OneEuroFilter landmark smoothing, and
    a full gesture-to-action pipeline.
    """

    # Path to the MediaPipe hand landmarker model
    MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

    def __init__(self, camera_index=None, debug=False):
        """
        Initialize all subsystems.

        Args:
            camera_index: int — camera device index (default from config).
            debug: bool — if True, enables extra landmark visualization.
        """
        self.camera_index = camera_index if camera_index is not None else config.CAMERA_INDEX
        self.debug = debug

        # ---- Validate model file exists ----
        if not os.path.isfile(self.MODEL_PATH):
            print(f"[ERROR] Model file not found: {self.MODEL_PATH}")
            print("[INFO]  Download it from:")
            print("        https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
            sys.exit(1)

        # ---- MediaPipe HandLandmarker (Tasks API) ----
        # Using VIDEO mode for synchronous per-frame detection.
        # This is better than LIVE_STREAM for our architecture since
        # we already decouple camera I/O via threading + queue.
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.MODEL_PATH),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=config.MAX_NUM_HANDS,
            min_hand_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=config.MIN_TRACKING_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )
        self.landmarker = HandLandmarker.create_from_options(options)

        # ---- Subsystems ----
        self.smoother = LandmarkSmoother()
        self.detector = GestureDetector()
        self.executor = CommandExecutor()
        self.hud = HUD()

        # ---- Threading ----
        self.frame_queue = queue.Queue(maxsize=2)
        self.camera_thread = None
        self.running = False

        # ---- Camera ----
        self.cap = None

        # ---- Performance tracking ----
        self.fps = 0.0
        self._frame_times = []

        # ---- State ----
        self.hand_lost_time = None
        self.HAND_LOST_RESET_DELAY = 0.5  # Seconds before resetting filters

        # ---- Monotonic frame timestamp for MediaPipe (must be increasing) ----
        self._frame_timestamp_ms = 0

    # ──────────────────────────────────────────
    # CAMERA THREAD
    # ──────────────────────────────────────────

    def _camera_worker(self):
        """
        Background thread: continuously reads frames from the camera,
        applies lighting normalization, and pushes them into the queue.
        Non-blocking: drops frames if the queue is full.
        """
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            # Mirror the frame for a natural interaction
            frame = cv2.flip(frame, 1)

            # Lighting normalization for low-light environments
            frame = self._normalize_lighting(frame)

            # Non-blocking put — drop frame if queue is full
            try:
                self.frame_queue.put(frame, block=False)
            except queue.Full:
                pass  # Skip this frame; processing is catching up

    def _normalize_lighting(self, frame):
        """
        Enhance frame for low-light conditions using LAB color space
        normalization and CLAHE (Contrast Limited Adaptive Histogram Equalization).

        Pipeline: BGR -> LAB -> Normalize L channel -> CLAHE -> LAB -> BGR
        """
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        # Apply CLAHE for local contrast enhancement (preserves color)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_channel = clahe.apply(l_channel)

        lab = cv2.merge([l_channel, a_channel, b_channel])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # ──────────────────────────────────────────
    # ROI CHECK
    # ──────────────────────────────────────────

    def _is_in_command_zone(self, landmarks):
        """
        Check if the wrist (landmark 0) is within the Command Zone
        (right ROI_X_RATIO% of the frame).

        Args:
            landmarks: List of (x, y) normalized coordinates.

        Returns:
            bool — True if hand is in the command zone.
        """
        wrist_x = landmarks[0][0]
        return wrist_x >= config.ROI_X_RATIO

    # ──────────────────────────────────────────
    # SMOOTHING DELEGATION
    # ──────────────────────────────────────────

    def smooth_movement(self, raw_landmarks, timestamp):
        """
        Apply OneEuroFilter smoothing to raw MediaPipe landmarks.

        The Tasks API returns landmarks as a list of NormalizedLandmark
        with .x, .y, .z attributes (same interface as the old API).

        Args:
            raw_landmarks: List of NormalizedLandmark objects (21 items).
            timestamp: float — current time in seconds.

        Returns:
            List of 21 smoothed (x, y) tuples.
        """
        return self.smoother.smooth(raw_landmarks, timestamp)

    # ──────────────────────────────────────────
    # GESTURE + COMMAND DELEGATION
    # ──────────────────────────────────────────

    def detect_gesture(self, landmarks, handedness, timestamp):
        """Delegate to GestureDetector."""
        return self.detector.detect_gesture(landmarks, handedness, timestamp)

    def execute_command(self, gesture, metadata):
        """Delegate to CommandExecutor."""
        return self.executor.execute_command(gesture, metadata)

    # ──────────────────────────────────────────
    # MAIN LOOP
    # ──────────────────────────────────────────

    def run(self):
        """
        Main processing loop.
        1. Start the camera thread.
        2. Dequeue frames.
        3. Run MediaPipe -> Filter -> Detect -> Execute -> HUD -> Display.
        4. 'Q' to quit.
        """
        # ---- Open camera ----
        self.cap = cv2.VideoCapture(self.camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

        if not self.cap.isOpened():
            print("[ERROR] Cannot open camera index %d" % self.camera_index)
            sys.exit(1)

        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print("[INFO] Camera opened: %dx%d" % (actual_w, actual_h))
        print("[INFO] Command Zone: right %d%% of frame" % int((1 - config.ROI_X_RATIO) * 100))
        print("[INFO] Detection confidence: %s" % config.MIN_DETECTION_CONFIDENCE)
        print("[INFO] Press 'Q' to quit.")
        print()

        # ---- Start camera thread ----
        self.running = True
        self.camera_thread = threading.Thread(
            target=self._camera_worker,
            name="CameraThread",
            daemon=True
        )
        self.camera_thread.start()

        # ---- Processing loop ----
        window_name = "Hand Gesture Control"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, actual_w, actual_h)

        try:
            while self.running:
                # ---- Get frame from queue ----
                try:
                    frame = self.frame_queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                # ---- Timing ----
                now = time.time()
                self._frame_times.append(now)
                # Keep only the last 30 frame times for FPS calculation
                self._frame_times = self._frame_times[-30:]
                if len(self._frame_times) >= 2:
                    dt = self._frame_times[-1] - self._frame_times[0]
                    self.fps = (len(self._frame_times) - 1) / dt if dt > 0 else 0
                else:
                    self.fps = 0

                h, w = frame.shape[:2]

                # ---- MediaPipe inference (Tasks API) ----
                # Convert BGR frame to MediaPipe Image (RGB)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                # Monotonically increasing timestamp (required by VIDEO mode)
                self._frame_timestamp_ms += 33  # ~30fps step
                results = self.landmarker.detect_for_video(mp_image, self._frame_timestamp_ms)

                hand_detected = False
                in_roi = False
                gesture_feedback = None
                landmarks_px = None
                fingers_up = None

                if results.hand_landmarks and results.handedness:
                    hand_detected = True
                    self.hand_lost_time = None

                    # Use the first detected hand
                    hand_landmarks = results.hand_landmarks[0]   # List of NormalizedLandmark
                    hand_info = results.handedness[0]             # List of Category
                    handedness = hand_info[0].category_name       # 'Left' or 'Right'

                    # ---- Smooth landmarks ----
                    smoothed = self.smooth_movement(hand_landmarks, now)

                    # ---- Check ROI ----
                    in_roi = self._is_in_command_zone(smoothed)

                    # ---- Convert to pixel coords for HUD ----
                    landmarks_px = [(x * w, y * h) for (x, y) in smoothed]

                    # ---- Get finger state for HUD ----
                    is_right = (handedness == "Right")
                    fingers_up = self.detector._fingers_up(smoothed, is_right)

                    # ---- Live debug: show finger state ----
                    finger_labels = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
                    up_fingers = [finger_labels[i] for i, up in enumerate(fingers_up) if up]
                    zone_status = "IN ZONE" if in_roi else "outside"
                    print(f"\r[{zone_status}] Fingers up: {', '.join(up_fingers) if up_fingers else 'FIST'} ({sum(fingers_up)}/5)    ", end="", flush=True)

                    # ---- Gesture detection (only in command zone) ----
                    if in_roi:
                        gesture, metadata = self.detect_gesture(
                            smoothed, handedness, now
                        )

                        # ---- Execute command ----
                        if gesture:
                            display = metadata.get('display', '').encode('ascii', 'replace').decode('ascii')
                            print(f"\n>>> GESTURE: {gesture} | {display}  ")
                            result = self.execute_command(gesture, metadata)
                            if result:
                                gesture_feedback = result

                else:
                    # ---- No hand detected ----
                    if self.hand_lost_time is None:
                        self.hand_lost_time = now
                    elif (now - self.hand_lost_time) > self.HAND_LOST_RESET_DELAY:
                        # Reset filters after the hand has been absent
                        self.smoother.reset()
                        self.hand_lost_time = None

                # ---- Get lingering feedback for HUD ----
                if gesture_feedback is None:
                    feedback = self.executor.get_feedback(max_age=2.0)
                    if feedback:
                        gesture_feedback = feedback

                # ---- Draw HUD ----
                frame = self.hud.draw(
                    frame,
                    gesture_feedback=gesture_feedback,
                    hand_detected=hand_detected,
                    fps=self.fps,
                    in_roi=in_roi,
                    landmarks_px=landmarks_px,
                    fingers_up=fingers_up,
                )

                # ---- Display ----
                cv2.imshow(window_name, frame)

                # ---- Key handling ----
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == ord('Q'):
                    print("[INFO] Quit requested.")
                    break

        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user.")

        finally:
            self.cleanup()

    # ──────────────────────────────────────────
    # CLEANUP
    # ──────────────────────────────────────────

    def cleanup(self):
        """Release all resources."""
        print("[INFO] Cleaning up...")
        self.running = False

        if self.camera_thread and self.camera_thread.is_alive():
            self.camera_thread.join(timeout=2.0)

        if self.cap and self.cap.isOpened():
            self.cap.release()

        self.landmarker.close()
        cv2.destroyAllWindows()
        print("[INFO] Cleanup complete.")

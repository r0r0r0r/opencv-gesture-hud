"""
hud.py — Heads-Up Display overlay for the gesture control camera feed.

Renders visual feedback including:
  - Command Zone indicator (right 30% highlight)
  - Active gesture label with icon
  - Gesture reference menu
  - Hand detection status
  - FPS counter
  - Cooldown progress bar
"""

import time

import cv2
import numpy as np

import config


class HUD:
    """
    Draws all visual overlays onto the camera frame.
    All drawing is non-destructive (uses alpha-blended overlays).
    """

    # Gesture menu entries for the reference panel
    GESTURE_MENU = [
        ("✊ Fist",         "Play/Pause"),
        ("🤏 Pinch",        "Volume"),
        ("👉 Swipe",        "Next/Prev"),
        ("🔄 Roll",         "Fwd/Rwd"),
        ("✌ V-Sign",       "Mute"),
        ("🖐 3-Slide",     "Tab Switch"),
        ("🤙 Thumb-Pinky",  "Scroll"),
    ]

    def __init__(self):
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_alt = cv2.FONT_HERSHEY_DUPLEX
        self._fps_history = []

    def draw(self, frame, gesture_feedback, hand_detected, fps, in_roi,
             landmarks_px=None, fingers_up=None):
        """
        Master draw method. Composes all HUD elements onto the frame.

        Args:
            frame: BGR numpy array from camera.
            gesture_feedback: (gesture_name, display_text) or None.
            hand_detected: bool.
            fps: float — current frames per second.
            in_roi: bool — whether the hand is in the command zone.
            landmarks_px: Optional list of (x, y) pixel coordinates for drawing.
            fingers_up: Optional list of 5 bools.

        Returns:
            Modified frame with HUD overlays.
        """
        h, w = frame.shape[:2]

        # 1. Command Zone highlight
        self._draw_roi_zone(frame, w, h, in_roi)

        # 2. Hand landmarks (if available)
        if landmarks_px and hand_detected:
            self._draw_landmarks(frame, landmarks_px)

        # 3. Active gesture label
        if gesture_feedback:
            self._draw_gesture_label(frame, gesture_feedback, w, h)

        # 4. Hand status indicator
        self._draw_hand_status(frame, hand_detected, in_roi, w, h)

        # 5. FPS counter
        self._draw_fps(frame, fps, w)

        # 6. Gesture reference menu
        self._draw_gesture_menu(frame, h)

        # 7. Finger state debug (small indicators)
        if fingers_up and hand_detected:
            self._draw_finger_state(frame, fingers_up, w, h)

        return frame

    # ──────────────────────────────────────────
    # DRAWING METHODS
    # ──────────────────────────────────────────

    def _draw_roi_zone(self, frame, w, h, in_roi):
        """Draw the Command Zone rectangle on the right side."""
        roi_x = int(w * config.ROI_X_RATIO)

        overlay = frame.copy()
        color = (0, 255, 100) if in_roi else (100, 100, 100)
        alpha = 0.15 if in_roi else 0.08

        cv2.rectangle(overlay, (roi_x, 0), (w, h), color, -1)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        # Border line
        border_color = (0, 255, 100) if in_roi else (80, 80, 80)
        cv2.line(frame, (roi_x, 0), (roi_x, h), border_color, 2)

        # Label
        label = "COMMAND ZONE" if in_roi else "CMD ZONE"
        label_color = (0, 255, 100) if in_roi else (120, 120, 120)
        text_x = roi_x + 10
        text_y = 30
        cv2.putText(frame, label, (text_x, text_y),
                    self.font, config.HUD_FONT_SCALE_SMALL, label_color, 1, cv2.LINE_AA)

    def _draw_landmarks(self, frame, landmarks_px):
        """Draw hand landmark points and connections."""
        # Connection lines
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),         # Thumb
            (0, 5), (5, 6), (6, 7), (7, 8),         # Index
            (0, 9), (9, 10), (10, 11), (11, 12),    # Middle
            (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
            (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
            (5, 9), (9, 13), (13, 17),               # Palm connections
        ]

        for start, end in connections:
            if start < len(landmarks_px) and end < len(landmarks_px):
                pt1 = (int(landmarks_px[start][0]), int(landmarks_px[start][1]))
                pt2 = (int(landmarks_px[end][0]), int(landmarks_px[end][1]))
                cv2.line(frame, pt1, pt2, (50, 205, 50), 2, cv2.LINE_AA)

        # Landmark points
        for i, (x, y) in enumerate(landmarks_px):
            x, y = int(x), int(y)
            # Fingertips get larger, colored dots
            if i in [4, 8, 12, 16, 20]:
                cv2.circle(frame, (x, y), 8, (0, 200, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (x, y), 8, (0, 140, 200), 2, cv2.LINE_AA)
            elif i == 0:
                # Wrist
                cv2.circle(frame, (x, y), 7, (255, 100, 100), -1, cv2.LINE_AA)
            else:
                cv2.circle(frame, (x, y), 4, (100, 255, 100), -1, cv2.LINE_AA)

    def _draw_gesture_label(self, frame, gesture_feedback, w, h):
        """Draw the active gesture label at the top center."""
        _, display_text = gesture_feedback

        # Background panel
        text_size = cv2.getTextSize(display_text, self.font_alt,
                                     config.HUD_FONT_SCALE_LARGE,
                                     config.HUD_FONT_THICKNESS)[0]
        panel_w = text_size[0] + 40
        panel_h = text_size[1] + 30
        panel_x = (w - panel_w) // 2
        panel_y = 10

        overlay = frame.copy()
        cv2.rectangle(overlay,
                      (panel_x, panel_y),
                      (panel_x + panel_w, panel_y + panel_h),
                      (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Border
        cv2.rectangle(frame,
                      (panel_x, panel_y),
                      (panel_x + panel_w, panel_y + panel_h),
                      config.HUD_COLOR_SUCCESS, 2)

        # Text
        text_x = panel_x + 20
        text_y = panel_y + panel_h - 12
        cv2.putText(frame, display_text, (text_x, text_y),
                    self.font_alt, config.HUD_FONT_SCALE_LARGE,
                    config.HUD_COLOR_SUCCESS, config.HUD_FONT_THICKNESS, cv2.LINE_AA)

    def _draw_hand_status(self, frame, hand_detected, in_roi, w, h):
        """Draw hand detection status indicator."""
        if hand_detected:
            if in_roi:
                status = "HAND IN ZONE"
                color = config.HUD_COLOR_SUCCESS
            else:
                status = "HAND DETECTED"
                color = config.HUD_COLOR_INFO
        else:
            status = "NO HAND"
            color = config.HUD_COLOR_ERROR

        # Position: bottom-right
        text_size = cv2.getTextSize(status, self.font,
                                     config.HUD_FONT_SCALE_SMALL, 1)[0]
        x = w - text_size[0] - 20
        y = h - 20

        # Background
        overlay = frame.copy()
        cv2.rectangle(overlay,
                      (x - 10, y - text_size[1] - 8),
                      (x + text_size[0] + 10, y + 8),
                      (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Status dot
        dot_color = (0, 255, 0) if hand_detected else (0, 0, 255)
        cv2.circle(frame, (x - 2, y - text_size[1] // 2), 5, dot_color, -1, cv2.LINE_AA)

        cv2.putText(frame, status, (x + 10, y),
                    self.font, config.HUD_FONT_SCALE_SMALL, color, 1, cv2.LINE_AA)

    def _draw_fps(self, frame, fps, w):
        """Draw FPS counter, top-right."""
        fps_text = f"FPS: {int(fps)}"
        color = config.HUD_COLOR_SUCCESS if fps >= 20 else config.HUD_COLOR_WARNING
        text_size = cv2.getTextSize(fps_text, self.font, 0.5, 1)[0]
        x = w - text_size[0] - 15
        y = 25
        cv2.putText(frame, fps_text, (x, y),
                    self.font, 0.5, color, 1, cv2.LINE_AA)

    def _draw_gesture_menu(self, frame, h):
        """Draw the gesture reference panel, bottom-left."""
        start_x = 15
        start_y = h - len(self.GESTURE_MENU) * 25 - 15
        panel_w = 250
        panel_h = len(self.GESTURE_MENU) * 25 + 25

        # Panel background
        overlay = frame.copy()
        cv2.rectangle(overlay,
                      (start_x - 10, start_y - 20),
                      (start_x + panel_w, start_y + panel_h - 10),
                      (0, 0, 0), -1)
        cv2.addWeighted(overlay, config.HUD_OVERLAY_ALPHA, frame,
                        1 - config.HUD_OVERLAY_ALPHA, 0, frame)

        # Title
        cv2.putText(frame, "GESTURES", (start_x, start_y - 5),
                    self.font, 0.5, config.HUD_COLOR_INFO, 1, cv2.LINE_AA)

        # Entries
        for i, (icon, action) in enumerate(self.GESTURE_MENU):
            y = start_y + 18 + i * 25
            text = f"{icon}  {action}"
            cv2.putText(frame, text, (start_x, y),
                        self.font, config.HUD_FONT_SCALE_SMALL,
                        (200, 200, 200), 1, cv2.LINE_AA)

    def _draw_finger_state(self, frame, fingers_up, w, h):
        """Draw small circles representing finger up/down state."""
        finger_names = ["T", "I", "M", "R", "P"]
        start_x = w - 180
        y = h - 60

        for i, (name, is_up) in enumerate(zip(finger_names, fingers_up)):
            x = start_x + i * 30
            color = (0, 255, 0) if is_up else (80, 80, 80)
            cv2.circle(frame, (x, y), 10, color, -1, cv2.LINE_AA)
            cv2.putText(frame, name, (x - 5, y + 4),
                        self.font, 0.35, (255, 255, 255), 1, cv2.LINE_AA)

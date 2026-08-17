"""
gesture_detector.py — Pure gesture classification from smoothed landmark data.

Implements the full "instruction set" of 8 gestures using geometric
relationships between MediaPipe hand landmarks. No side effects —
this module only classifies; it does not execute actions.

Landmark Reference (MediaPipe Hands):
    0: Wrist
    1-4: Thumb (CMC, MCP, IP, TIP)
    5-8: Index (MCP, PIP, DIP, TIP)
    9-12: Middle (MCP, PIP, DIP, TIP)
    13-16: Ring (MCP, PIP, DIP, TIP)
    17-20: Pinky (MCP, PIP, DIP, TIP)
"""

import math
import time
from collections import deque

import config


class GestureDetector:
    """
    Stateful gesture classifier. Tracks hand landmark history
    to detect transitions (e.g., open palm → fist) and continuous
    gestures (e.g., circular finger roll).
    """

    # Fingertip and PIP joint indices for finger-up detection
    FINGER_TIPS = [8, 12, 16, 20]       # Index, Middle, Ring, Pinky
    FINGER_PIPS = [6, 10, 14, 18]       # Corresponding PIP joints
    THUMB_TIP = 4
    THUMB_IP = 3

    def __init__(self):
        # --- History buffers ---
        self.wrist_history = deque(maxlen=12)        # (x, y, t) for swipe velocity
        self.index_tip_history = deque(maxlen=config.FINGER_ROLL_HISTORY)  # (x, y) for roll

        # --- Play/Pause state ---
        self.prev_fingers_up = None
        self.last_open_palm_time = None

        # --- Mute (V-sign) hold timer ---
        self.mute_hold_start = None

        # --- Scroll mode ---
        self.scroll_mode_active = False
        self.scroll_anchor_y = None       # Y-position when scroll mode activated

        # --- Volume tracking ---
        self.last_volume_pct = None

    # ──────────────────────────────────────────
    # PUBLIC API
    # ──────────────────────────────────────────

    def detect_gesture(self, landmarks, handedness, timestamp=None):
        """
        Master detection method. Evaluates all gesture conditions in priority order.

        Args:
            landmarks: List of 21 (x, y) tuples (smoothed, normalized).
            handedness: 'Left' or 'Right' (from MediaPipe multi_handedness).
            timestamp: Current time in seconds.

        Returns:
            (gesture_name: str, metadata: dict) or (None, None).
            metadata may contain 'volume_pct', 'direction', 'scroll_delta', etc.
        """
        if timestamp is None:
            timestamp = time.time()

        is_right_hand = (handedness == "Right")
        fingers = self._fingers_up(landmarks, is_right_hand)

        # Update wrist history for velocity-based gestures
        wx, wy = landmarks[0]
        self.wrist_history.append((wx, wy, timestamp))

        # Update index tip history for finger roll
        ix, iy = landmarks[8]
        self.index_tip_history.append((ix, iy))

        # ---- Priority-ordered gesture checks ----

        # 1. Scroll Mode (Thumb–Pinky pinch) — continuous
        scroll = self._detect_scroll(landmarks, fingers, timestamp)
        if scroll:
            return scroll

        # 2. Volume Control (Thumb–Index only up, pinch distance)
        volume = self._detect_volume(landmarks, fingers)
        if volume:
            return volume

        # 3. Play/Pause (Open palm → Fist transition)
        play_pause = self._detect_play_pause(fingers, timestamp)
        if play_pause:
            return play_pause

        # 4. Mute (V-sign held for duration)
        mute = self._detect_mute(fingers, timestamp)
        if mute:
            return mute

        # 5. Tab Switch (3-finger horizontal slide)
        tab = self._detect_tab_switch(fingers, timestamp)
        if tab:
            return tab

        # 6. Swipe Next/Prev (horizontal wrist velocity — requires open palm)
        swipe = self._detect_swipe(fingers, timestamp)
        if swipe:
            return swipe

        # 7. Finger Roll — Fast Forward / Rewind (circular motion)
        roll = self._detect_finger_roll()
        if roll:
            return roll

        return (None, None)

    # ──────────────────────────────────────────
    # FINGER STATE HELPERS
    # ──────────────────────────────────────────

    def _fingers_up(self, landmarks, is_right_hand):
        """
        Determine which of the 5 fingers are extended.

        Returns:
            List of 5 bools: [thumb, index, middle, ring, pinky]
        """
        fingers = []

        # Thumb: compare x-coordinates (direction depends on handedness)
        # Note: MediaPipe returns the image as seen by the camera.
        # After cv2.flip(1), the label "Right" means the user's right hand
        # but it appears on the LEFT side of the flipped image.
        # For a "Right" hand in a flipped image, thumb extends LEFT (lower x).
        if is_right_hand:
            fingers.append(landmarks[self.THUMB_TIP][0] < landmarks[self.THUMB_IP][0])
        else:
            fingers.append(landmarks[self.THUMB_TIP][0] > landmarks[self.THUMB_IP][0])

        # Four fingers: compare y-coordinates (tip above PIP = extended)
        # In image coords, lower y = higher position
        for tip, pip in zip(self.FINGER_TIPS, self.FINGER_PIPS):
            fingers.append(landmarks[tip][1] < landmarks[pip][1])

        return fingers

    def _distance(self, landmarks, i, j):
        """Euclidean distance between two landmarks (normalized coords)."""
        dx = landmarks[i][0] - landmarks[j][0]
        dy = landmarks[i][1] - landmarks[j][1]
        return math.sqrt(dx * dx + dy * dy)

    def _wrist_velocity(self):
        """
        Calculate wrist velocity from history buffer.
        Returns (vx, vy) in normalized units per second, or (0, 0).
        """
        if len(self.wrist_history) < 3:
            return (0.0, 0.0)

        # Use the last few frames for a robust velocity estimate
        recent = list(self.wrist_history)
        x0, y0, t0 = recent[-3]
        x1, y1, t1 = recent[-1]

        dt = t1 - t0
        if dt < 1e-6:
            return (0.0, 0.0)

        vx = (x1 - x0) / dt
        vy = (y1 - y0) / dt
        return (vx, vy)

    # ──────────────────────────────────────────
    # GESTURE DETECTORS
    # ──────────────────────────────────────────

    def _detect_play_pause(self, fingers, timestamp):
        """
        Detect Open Palm → Fist transition.
        All 5 fingers up → All 5 fingers down within a time window.
        """
        all_up = all(fingers)
        all_down = not any(fingers)

        if all_up:
            self.last_open_palm_time = timestamp

        if all_down and self.last_open_palm_time is not None:
            elapsed = timestamp - self.last_open_palm_time
            if elapsed < config.PLAY_PAUSE_TRANSITION_WINDOW:
                self.last_open_palm_time = None
                self.prev_fingers_up = fingers
                return ("play_pause", {"display": "⏯ PLAY/PAUSE"})

        self.prev_fingers_up = fingers
        return None

    def _detect_volume(self, landmarks, fingers):
        """
        Detect vertical pinch (Thumb + Index only).
        Maps distance between landmark 4 and 8 to 0-100%.
        Only active when thumb and index are up, other fingers are down.
        """
        # Check: only thumb and index extended
        thumb_up, index_up, middle_up, ring_up, pinky_up = fingers
        if not (thumb_up and index_up and not middle_up and not ring_up and not pinky_up):
            self.last_volume_pct = None
            return None

        dist = self._distance(landmarks, 4, 8)

        # Map distance to percentage
        pct = (dist - config.VOLUME_PINCH_MIN) / (config.VOLUME_PINCH_MAX - config.VOLUME_PINCH_MIN)
        pct = max(0.0, min(1.0, pct))
        volume_pct = int(pct * 100)

        # Determine direction from last known volume
        direction = None
        if self.last_volume_pct is not None:
            delta = volume_pct - self.last_volume_pct
            if delta > 3:
                direction = "up"
            elif delta < -3:
                direction = "down"

        self.last_volume_pct = volume_pct

        if direction:
            return ("volume", {
                "volume_pct": volume_pct,
                "direction": direction,
                "display": f"🔊 VOLUME: {volume_pct}%"
            })

        return None

    def _detect_swipe(self, fingers, timestamp):
        """
        Detect horizontal swipe via wrist velocity.
        Requires open palm (at least 4 fingers up) + fast horizontal motion.
        """
        # Require at least 4 fingers extended (open palm swipe)
        if sum(fingers) < 4:
            return None

        vx, vy = self._wrist_velocity()

        # Must be predominantly horizontal
        if abs(vx) < config.SWIPE_VELOCITY_THRESHOLD:
            return None
        if abs(vy) > abs(vx) * 0.6:
            return None

        if vx > 0:
            return ("next_video", {"direction": "right", "display": "⏭ NEXT VIDEO"})
        else:
            return ("prev_video", {"direction": "left", "display": "⏮ PREV VIDEO"})

    def _detect_finger_roll(self):
        """
        Detect circular motion of index fingertip.
        Accumulates angular change over FINGER_ROLL_HISTORY frames.
        Clockwise = Fast Forward, Counter-clockwise = Rewind.
        """
        history = list(self.index_tip_history)
        if len(history) < config.FINGER_ROLL_HISTORY:
            return None

        # Compute centroid of the trajectory
        cx = sum(p[0] for p in history) / len(history)
        cy = sum(p[1] for p in history) / len(history)

        # Accumulate angular changes
        total_angle = 0.0
        for i in range(1, len(history)):
            angle_prev = math.atan2(history[i - 1][1] - cy, history[i - 1][0] - cx)
            angle_curr = math.atan2(history[i][1] - cy, history[i][0] - cx)

            delta = angle_curr - angle_prev
            # Normalize to [-π, π]
            if delta > math.pi:
                delta -= 2 * math.pi
            elif delta < -math.pi:
                delta += 2 * math.pi

            total_angle += delta

        total_degrees = abs(math.degrees(total_angle))

        if total_degrees >= config.FINGER_ROLL_MIN_ANGLE:
            # Clear history to prevent re-trigger
            self.index_tip_history.clear()

            if total_angle > 0:
                return ("fast_forward", {"display": "⏩ FAST FORWARD +10s"})
            else:
                return ("rewind", {"display": "⏪ REWIND -10s"})

        return None

    def _detect_mute(self, fingers, timestamp):
        """
        Detect V-sign (index + middle up, rest down) held for MUTE_HOLD_DURATION.
        """
        thumb_up, index_up, middle_up, ring_up, pinky_up = fingers
        is_v_sign = (not thumb_up and index_up and middle_up and not ring_up and not pinky_up)

        if is_v_sign:
            if self.mute_hold_start is None:
                self.mute_hold_start = timestamp
            elif (timestamp - self.mute_hold_start) >= config.MUTE_HOLD_DURATION:
                self.mute_hold_start = None
                return ("mute", {"display": "🔇 MUTE TOGGLE"})
        else:
            self.mute_hold_start = None

        return None

    def _detect_tab_switch(self, fingers, timestamp):
        """
        Detect 3-finger slide (index + middle + ring up, thumb + pinky down).
        Requires horizontal wrist velocity.
        """
        thumb_up, index_up, middle_up, ring_up, pinky_up = fingers
        three_up = (not thumb_up and index_up and middle_up and ring_up and not pinky_up)

        if not three_up:
            return None

        vx, vy = self._wrist_velocity()
        if abs(vx) > config.TAB_SWITCH_VELOCITY_THRESHOLD and abs(vy) < abs(vx) * 0.7:
            return ("tab_switch", {
                "direction": "right" if vx > 0 else "left",
                "display": "🔄 TAB SWITCH"
            })

        return None

    def _detect_scroll(self, landmarks, fingers, timestamp):
        """
        Detect scroll mode: Thumb–Pinky pinch activates scroll.
        Vertical hand movement controls scroll direction and speed.
        """
        thumb_pinky_dist = self._distance(landmarks, 4, 20)
        pinch_active = thumb_pinky_dist < config.SCROLL_PINCH_THRESHOLD

        if pinch_active:
            wrist_y = landmarks[0][1]

            if not self.scroll_mode_active:
                # Enter scroll mode
                self.scroll_mode_active = True
                self.scroll_anchor_y = wrist_y
                return ("scroll", {
                    "scroll_delta": 0,
                    "display": "📜 SCROLL MODE ON"
                })
            else:
                # Already scrolling — compute delta from anchor
                delta_y = wrist_y - self.scroll_anchor_y
                scroll_amount = int(delta_y * config.SCROLL_SENSITIVITY * 100)

                if abs(scroll_amount) > 1:
                    # Update anchor for relative scrolling
                    self.scroll_anchor_y = wrist_y
                    return ("scroll", {
                        "scroll_delta": scroll_amount,
                        "display": f"📜 SCROLL: {'↓' if scroll_amount > 0 else '↑'} {abs(scroll_amount)}"
                    })
        else:
            if self.scroll_mode_active:
                self.scroll_mode_active = False
                self.scroll_anchor_y = None

        return None

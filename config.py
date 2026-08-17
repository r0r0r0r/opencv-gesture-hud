"""
config.py — Central configuration for the Hand Gesture Control System.
All tunable constants live here for easy experimentation.
"""

# ──────────────────────────────────────────────
# Camera
# ──────────────────────────────────────────────
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# ──────────────────────────────────────────────
# MediaPipe Hands
# ──────────────────────────────────────────────
MAX_NUM_HANDS = 1
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.6
STATIC_IMAGE_MODE = False

# ──────────────────────────────────────────────
# Region of Interest — "Command Zone"
# Hand must be in the right 30% of the frame
# to activate gesture commands.
# ──────────────────────────────────────────────
ROI_X_RATIO = 0.50  # Command zone starts at 50% of frame width (right half)

# ──────────────────────────────────────────────
# Cooldown timers (seconds)
# Prevents accidental double-triggers.
# ──────────────────────────────────────────────
COOLDOWNS = {
    "play_pause": 1.0,
    "next_video": 1.5,
    "prev_video": 1.5,
    "fast_forward": 0.8,
    "rewind": 0.8,
    "mute": 1.0,
    "tab_switch": 1.5,
    "volume": 0.05,       # Near-continuous for smooth volume
    "scroll": 0.02,       # Near-continuous for smooth scroll
}

# ──────────────────────────────────────────────
# Gesture Detection Thresholds
# ──────────────────────────────────────────────

# Swipe detection (Next/Prev Video)
SWIPE_VELOCITY_THRESHOLD = 1.0     # Normalized units per second (must be a fast deliberate swipe)
SWIPE_MIN_FRAMES = 5               # Minimum consecutive frames of motion

# Volume pinch (Thumb ↔ Index distance in normalized coords)
VOLUME_PINCH_MIN = 0.03
VOLUME_PINCH_MAX = 0.18

# Scroll mode (Thumb ↔ Pinky pinch)
SCROLL_PINCH_THRESHOLD = 0.06
SCROLL_SENSITIVITY = 15            # Scroll pixels per unit of hand movement

# Finger roll (circular motion detection)
FINGER_ROLL_HISTORY = 30           # Frames to accumulate angle
FINGER_ROLL_MIN_ANGLE = 270       # Degrees for a "complete roll"

# Play/Pause transition window
PLAY_PAUSE_TRANSITION_WINDOW = 0.6  # Seconds: open palm → fist

# Mute gesture (V-sign hold duration)
MUTE_HOLD_DURATION = 0.8           # Seconds the V-sign must be held

# Tab switch (3-finger slide)
TAB_SWITCH_VELOCITY_THRESHOLD = 0.8

# ──────────────────────────────────────────────
# OneEuroFilter parameters
# Lower mincutoff = more smoothing (less jitter)
# Higher beta = less lag during fast motion
# ──────────────────────────────────────────────
ONE_EURO_FREQ = 30          # Expected camera FPS
ONE_EURO_MINCUTOFF = 1.0
ONE_EURO_BETA = 0.007
ONE_EURO_DCUTOFF = 1.0

# ──────────────────────────────────────────────
# HUD (Heads-Up Display)
# ──────────────────────────────────────────────
HUD_FONT_SCALE_LARGE = 1.2
HUD_FONT_SCALE_SMALL = 0.55
HUD_FONT_THICKNESS = 2
HUD_COLOR_SUCCESS = (0, 255, 120)      # Bright green (BGR)
HUD_COLOR_WARNING = (0, 180, 255)      # Orange
HUD_COLOR_INFO = (255, 200, 50)        # Cyan-ish
HUD_COLOR_ERROR = (60, 60, 255)        # Red
HUD_COLOR_TEXT = (255, 255, 255)       # White
HUD_OVERLAY_ALPHA = 0.35              # Transparency for overlay panels

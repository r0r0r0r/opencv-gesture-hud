"""
main.py — Entry point for the Hand Gesture Control System.

Usage:
    python main.py              # Run with default settings
    python main.py --debug      # Run with extra landmark visualization
    python main.py --camera 1   # Use camera index 1
    python main.py --low-res    # Use 640x480 for weaker hardware

Controls:
    Q — Quit the application
    Move hand to the right 30% of the screen to enter the Command Zone.

Gesture Reference:
    ✊ Open Palm → Fist    Play/Pause
    🤏 Thumb-Index Pinch   Volume Up/Down
    👉 Horizontal Swipe    Next/Prev Video
    🔄 Index Finger Roll   Fast Forward/Rewind
    ✌  V-Sign (hold 0.8s)  Mute/Unmute
    🖐 3-Finger Slide      Tab Switch (Alt+Tab)
    🤙 Thumb-Pinky Pinch   Precision Scroll
"""

import argparse
import sys

import config
from gesture_controller import GestureController


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Hand Gesture Control System for YouTube & System Navigation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Gesture Reference:
  Open Palm → Fist      Play/Pause (Space)
  Thumb-Index Pinch     Volume Up/Down
  Horizontal Swipe      Next (Shift+N) / Prev (Shift+P)
  Index Finger Roll     Fast Forward (L) / Rewind (J)
  V-Sign (hold 0.8s)   Mute/Unmute (M)
  3-Finger Slide        Tab Switch (Alt+Tab)
  Thumb-Pinky Pinch     Precision Scroll
        """
    )
    parser.add_argument(
        "--camera", type=int, default=config.CAMERA_INDEX,
        help=f"Camera device index (default: {config.CAMERA_INDEX})"
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Enable debug mode with extra visualizations"
    )
    parser.add_argument(
        "--low-res", action="store_true",
        help="Use 640x480 resolution for better performance on weaker hardware"
    )
    return parser.parse_args()


def print_banner():
    """Print a startup banner."""
    banner = """
    +-------------------------------------------------------+
    |     HAND GESTURE CONTROL SYSTEM v1.0                  |
    |     YouTube & System Navigation                       |
    |                                                       |
    |     Engine: OpenCV + MediaPipe Hands                  |
    |     Filter: OneEuroFilter (anti-jitter)               |
    |     Controller: PyAutoGUI                             |
    +-------------------------------------------------------+
    """
    print(banner)


def main():
    """Application entry point."""
    args = parse_args()

    # Apply low-res override if requested
    if args.low_res:
        config.FRAME_WIDTH = 640
        config.FRAME_HEIGHT = 480
        print("[INFO] Low-resolution mode: 640x480")

    print_banner()

    # Create and run the controller
    controller = GestureController(
        camera_index=args.camera,
        debug=args.debug,
    )

    try:
        controller.run()
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"\n[FATAL] Unhandled exception: {e}")
        import traceback
        traceback.print_exc()
    finally:
        controller.cleanup()

    sys.exit(0)


if __name__ == "__main__":
    main()

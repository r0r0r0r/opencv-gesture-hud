"""
command_executor.py — Maps detected gestures to system actions via PyAutoGUI.

Implements cooldown/hysteresis logic to prevent accidental double-triggers
and manages the state needed for continuous gestures (volume, scroll).
"""

import ctypes
import ctypes.wintypes
import time

import pyautogui

import config

# PyAutoGUI safety settings
pyautogui.FAILSAFE = True          # Move mouse to corner to abort
pyautogui.PAUSE = 0.02             # Small pause between actions


class CommandExecutor:
    """
    Receives (gesture_name, metadata) from GestureDetector and
    dispatches the corresponding system action if the cooldown has elapsed.
    """

    def __init__(self):
        # Timestamp of the last execution for each gesture type
        self.last_command_time = {}

        # Track current volume for HUD display
        self.current_volume_pct = 50

        # Track command feedback for HUD
        self.last_executed = None          # (gesture_name, display_text, timestamp)

    def execute_command(self, gesture, metadata):
        """
        Execute the system action for the given gesture if cooldown allows.

        Args:
            gesture: str — gesture name (e.g., 'play_pause', 'volume').
            metadata: dict — additional info (volume_pct, direction, etc.).

        Returns:
            (gesture_name, display_text) if executed, or None if on cooldown.
        """
        if gesture is None:
            return None

        now = time.time()

        # ---- Cooldown check ----
        cooldown = config.COOLDOWNS.get(gesture, 0.8)
        last_time = self.last_command_time.get(gesture, 0)
        if (now - last_time) < cooldown:
            return None   # Still on cooldown

        # ---- Dispatch ----
        result = self._dispatch(gesture, metadata)

        if result:
            self.last_command_time[gesture] = now
            self.last_executed = (gesture, result[1], now)

        return result

    def _focus_browser(self):
        """
        Find and activate the Brave (or Chrome/Edge) browser window
        so keystrokes are sent to the correct target.
        Uses the Windows API directly via ctypes.
        """
        user32 = ctypes.windll.user32

        # Callback type for EnumWindows
        WNDENUMPROC = ctypes.WINFUNCTYPE(
            ctypes.c_bool, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM
        )

        target_hwnd = None

        def enum_callback(hwnd, _lParam):
            nonlocal target_hwnd
            if not user32.IsWindowVisible(hwnd):
                return True  # Skip hidden windows

            length = user32.GetWindowTextLengthW(hwnd)
            if length == 0:
                return True

            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.lower()

            # Match browser windows, skip our own camera window
            browsers = ['brave', 'chrome', 'edge', 'firefox', 'youtube']
            if any(b in title for b in browsers) and 'hand gesture' not in title:
                target_hwnd = hwnd
                return False  # Stop enumeration

            return True

        user32.EnumWindows(WNDENUMPROC(enum_callback), 0)

        if target_hwnd:
            user32.SetForegroundWindow(target_hwnd)
            time.sleep(0.05)  # Brief pause for window to activate

    def _dispatch(self, gesture, metadata):
        """Route to the appropriate PyAutoGUI command."""

        # Focus the browser before sending keyboard commands
        if gesture != "scroll":
            self._focus_browser()

        if gesture == "play_pause":
            return self._play_pause()

        elif gesture == "volume":
            return self._volume(metadata)

        elif gesture == "next_video":
            return self._next_video()

        elif gesture == "prev_video":
            return self._prev_video()

        elif gesture == "fast_forward":
            return self._fast_forward()

        elif gesture == "rewind":
            return self._rewind()

        elif gesture == "mute":
            return self._mute()

        elif gesture == "tab_switch":
            return self._tab_switch()

        elif gesture == "scroll":
            return self._scroll(metadata)

        return None

    # ──────────────────────────────────────────
    # Individual command implementations
    # ──────────────────────────────────────────

    def _play_pause(self):
        """Spacebar — YouTube play/pause."""
        pyautogui.press("space")
        return ("play_pause", "⏯ PLAY / PAUSE")

    def _volume(self, metadata):
        """Incremental volume up/down based on pinch direction."""
        direction = metadata.get("direction")
        volume_pct = metadata.get("volume_pct", 50)

        if direction == "up":
            pyautogui.press("volumeup")
        elif direction == "down":
            pyautogui.press("volumedown")
        else:
            return None

        self.current_volume_pct = volume_pct
        return ("volume", f"🔊 VOLUME: {volume_pct}%")

    def _next_video(self):
        """Shift+N — YouTube next video."""
        pyautogui.hotkey("shift", "n")
        return ("next_video", "⏭ NEXT VIDEO")

    def _prev_video(self):
        """Shift+P — YouTube previous video (in playlist)."""
        pyautogui.hotkey("shift", "p")
        return ("prev_video", "⏮ PREV VIDEO")

    def _fast_forward(self):
        """L — YouTube skip forward 10 seconds."""
        pyautogui.press("l")
        return ("fast_forward", "⏩ +10 SECONDS")

    def _rewind(self):
        """J — YouTube skip backward 10 seconds."""
        pyautogui.press("j")
        return ("rewind", "⏪ -10 SECONDS")

    def _mute(self):
        """M — YouTube mute toggle."""
        pyautogui.press("m")
        return ("mute", "🔇 MUTE TOGGLE")

    def _tab_switch(self):
        """Alt+Tab — Windows/macOS window switcher."""
        pyautogui.hotkey("alt", "tab")
        return ("tab_switch", "🔄 TAB SWITCH")

    def _scroll(self, metadata):
        """Scroll the page by the detected delta."""
        scroll_delta = metadata.get("scroll_delta", 0)
        if scroll_delta == 0:
            return ("scroll", "📜 SCROLL MODE ON")

        # PyAutoGUI scroll: positive = up, negative = down
        # Our delta: positive = hand moved down = scroll down
        pyautogui.scroll(-scroll_delta)
        direction = "↓ DOWN" if scroll_delta > 0 else "↑ UP"
        return ("scroll", f"📜 SCROLL {direction}")

    def get_feedback(self, max_age=2.0):
        """
        Get the last executed command for HUD display.
        Returns (gesture, display_text) if recent, else None.
        """
        if self.last_executed is None:
            return None

        gesture, display, ts = self.last_executed
        if (time.time() - ts) < max_age:
            return (gesture, display)

        return None

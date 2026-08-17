"""
filters.py — OneEuroFilter wrapper for smoothing MediaPipe hand landmarks.

Wraps 21 landmarks × 2 coordinates (x, y) in independent OneEuroFilter
instances to eliminate cursor jitter while preserving responsiveness
during fast hand movements.
"""

import time
from OneEuroFilter import OneEuroFilter
import config


class LandmarkSmoother:
    """
    Applies per-coordinate OneEuroFiltering to all 21 hand landmarks.

    The OneEuroFilter is adaptive:
      - Slow movements → heavy smoothing (removes jitter)
      - Fast movements → light smoothing (reduces lag)
    """

    NUM_LANDMARKS = 21

    def __init__(self):
        """Initialize 42 filter instances (21 landmarks × x,y)."""
        self._filters = []
        self._create_filters()
        self._last_timestamp = None

    def _create_filters(self):
        """Create a fresh set of OneEuroFilter instances."""
        self._filters = []
        for _ in range(self.NUM_LANDMARKS):
            fx = OneEuroFilter(
                freq=config.ONE_EURO_FREQ,
                mincutoff=config.ONE_EURO_MINCUTOFF,
                beta=config.ONE_EURO_BETA,
                dcutoff=config.ONE_EURO_DCUTOFF,
            )
            fy = OneEuroFilter(
                freq=config.ONE_EURO_FREQ,
                mincutoff=config.ONE_EURO_MINCUTOFF,
                beta=config.ONE_EURO_BETA,
                dcutoff=config.ONE_EURO_DCUTOFF,
            )
            self._filters.append((fx, fy))

    def smooth(self, landmarks, timestamp=None):
        """
        Apply OneEuroFilter to each landmark coordinate.

        Args:
            landmarks: List of MediaPipe NormalizedLandmark objects (21 items).
            timestamp: Current time in seconds (float). If None, uses time.time().

        Returns:
            List of 21 (x, y) tuples with smoothed normalized coordinates.
        """
        if timestamp is None:
            timestamp = time.time()

        smoothed = []
        for i, lm in enumerate(landmarks):
            fx, fy = self._filters[i]
            sx = fx(lm.x, timestamp)
            sy = fy(lm.y, timestamp)
            smoothed.append((sx, sy))

        self._last_timestamp = timestamp
        return smoothed

    def reset(self):
        """
        Reset all filters. Call this when hand tracking is lost
        to avoid filtering artifacts when the hand reappears.
        """
        self._create_filters()
        self._last_timestamp = None

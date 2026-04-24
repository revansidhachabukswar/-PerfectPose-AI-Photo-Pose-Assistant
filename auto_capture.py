"""
modules/auto_capture.py
========================
Handles both auto-capture (when pose match ≥ threshold)
and manual saves triggered from main.py.
"""

import cv2
import os
import time
import numpy as np
from datetime import datetime


class AutoCapture:
    def __init__(self, cfg, output_dir: str = "output"):
        self.cfg = cfg
        self.output_dir = output_dir
        self._last_auto = 0.0
        self._countdown_start = 0.0
        self._counting = False

        os.makedirs(output_dir, exist_ok=True)

    # Public 

    def check_and_capture(self, frame: np.ndarray, match_score: float) -> str | None:
        """
        Call every frame. Returns saved path if a capture happened, else None.
        """
        now = time.time()
        threshold = self.cfg.AUTO_CAPTURE_THRESHOLD
        cooldown = self.cfg.AUTO_CAPTURE_COOLDOWN

        print(f"[DEBUG] Score: {match_score:.2f}")

        # ❌ Don't reset countdown aggressively
        if match_score < threshold:
            print("[DEBUG] Below threshold")
            return None

        # Cooldown check
        if now - self._last_auto < cooldown:
            print("[DEBUG] Cooldown active")
            return None

        # Start countdown only once
        if not self._counting:
            print("[DEBUG] Starting countdown")
            self._counting = True
            self._countdown_start = now
            return None

        # Continue countdown
        elapsed = now - self._countdown_start
        remaining = self.cfg.COUNTDOWN_SECONDS - elapsed
        print(f"[DEBUG] Countdown running: {remaining:.2f}s left")

        if elapsed >= self.cfg.COUNTDOWN_SECONDS:
            print("[DEBUG] Capturing image")
            self._counting = False
            self._last_auto = now
            return self.save(frame, reason="auto")

        return None

    def save(self, frame: np.ndarray, reason: str = "manual") -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"photo_{reason}_{ts}.jpg"
        path = os.path.join(self.output_dir, name)

        # Add watermark
        out = frame.copy()
        cv2.putText(
            out,
            "AI Camera Assistant",
            (10, frame.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1,
            cv2.LINE_AA
        )

        cv2.imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"[CAPTURE] {reason.upper()} → {path}")
        return path

    @property
    def countdown_remaining(self) -> float | None:
        """Returns seconds remaining in countdown, or None if not counting."""
        if not self._counting:
            return None

        elapsed = time.time() - self._countdown_start
        return max(0.0, self.cfg.COUNTDOWN_SECONDS - elapsed)
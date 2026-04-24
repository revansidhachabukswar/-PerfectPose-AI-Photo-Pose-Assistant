"""
config.py — Central configuration for AI Camera Assistant
"""

import os


class Config:
    # ── Anthropic API ─────────────────────────────────────────────────────────
    ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
    ANTHROPIC_MODEL   = "claude-opus-4-5"          # vision-capable model

    # ── MediaPipe Pose ────────────────────────────────────────────────────────
    POSE_MIN_DETECTION_CONFIDENCE = 0.6
    POSE_MIN_TRACKING_CONFIDENCE  = 0.5
    POSE_MODEL_COMPLEXITY         = 1   # 0=lite, 1=full, 2=heavy

    # ── Outfit Analysis ───────────────────────────────────────────────────────
    OUTFIT_STYLES = ["formal", "casual", "traditional", "athletic", "streetwear", "business"]
    COLOR_PALETTE_CLUSTERS = 5          # k-means clusters for dominant colors

    # ── Scene Analysis ────────────────────────────────────────────────────────
    SCENE_TYPES = [
        "indoor_plain_wall", "indoor_room", "indoor_office",
        "outdoor_nature", "outdoor_urban", "outdoor_beach",
        "outdoor_garden", "studio"
    ]

    # ── Overlay UI ────────────────────────────────────────────────────────────
    # Colors (BGR)
    COLOR_GREEN        = (50, 220, 100)
    COLOR_YELLOW       = (0, 220, 220)
    COLOR_RED          = (60, 60, 240)
    COLOR_WHITE        = (255, 255, 255)
    COLOR_BLACK        = (0, 0, 0)
    COLOR_ACCENT       = (255, 165, 0)        # orange
    COLOR_SKELETON     = (0, 200, 255)        # cyan-blue
    COLOR_IDEAL_POSE   = (180, 105, 255)      # purple

    # Panel styling
    PANEL_ALPHA        = 0.72
    FONT               = 0                    # cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE_SM      = 0.48
    FONT_SCALE_MD      = 0.62
    FONT_SCALE_LG      = 0.85
    FONT_THICKNESS     = 1

    # ── Auto Capture ──────────────────────────────────────────────────────────
    AUTO_CAPTURE_THRESHOLD = 0.70       # 70 % match triggers auto-capture
    AUTO_CAPTURE_COOLDOWN  = 2.0        # seconds between auto-captures
    COUNTDOWN_SECONDS      = 2          # countdown before capture

    # ── Performance ───────────────────────────────────────────────────────────
    API_ANALYSIS_JPEG_QUALITY = 60      # compress before sending to API
    API_RESIZE_MAX_DIM        = 640     # longest side limit for API image

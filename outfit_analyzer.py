"""
modules/outfit_analyzer.py
===========================
Analyzes the user's outfit from the camera frame.

Two modes:
  1. CV-only  — dominant color extraction (k-means) + HSV-based style heuristics
  2. API mode — sends a cropped upper-body image to Claude for detailed description
"""

import cv2
import numpy as np
import base64
import json
import time
import urllib.request
import urllib.error


# ── Color name mapping (HSV hue ranges) ──────────────────────────────────────
COLOR_NAMES = [
    ((0,   10),  "Red"),
    ((10,  25),  "Orange"),
    ((25,  35),  "Yellow"),
    ((35,  85),  "Green"),
    ((85,  130), "Blue"),
    ((130, 160), "Purple"),
    ((160, 180), "Red"),   # wrap
    ((0,   0),   "Red"),
]
NEUTRAL_SAT_THRESHOLD = 30   # below this saturation → achromatic


def _hue_to_color_name(h: int, s: int, v: int) -> str:
    if s < NEUTRAL_SAT_THRESHOLD:
        if v > 200:
            return "White"
        elif v < 60:
            return "Black"
        else:
            return "Gray"
    for (lo, hi), name in COLOR_NAMES:
        if lo <= h < hi:
            return name
    return "Red"


class OutfitAnalyzer:
    def __init__(self, cfg, use_api: bool = True):
        self.cfg     = cfg
        self.use_api = use_api and bool(cfg.ANTHROPIC_API_KEY)

        self._last_api_call = 0
        self._api_cooldown  = 5.0   # seconds between API calls

    # ── Public ────────────────────────────────────────────────────────────────

    def analyze(self, frame: np.ndarray, pose_result: dict) -> dict:
        """
        Returns:
            style         : str  e.g. "formal", "casual", "traditional"
            dominant_color: str  e.g. "Blue", "White"
            palette       : list[str]  top 3 colors
            formality     : float 0.0–1.0
            description   : str  human-readable summary
        """
        crop = self._crop_torso(frame, pose_result)

        cv_result = self._analyze_cv(crop if crop is not None else frame)

        if self.use_api and self._api_ready():
            api_result = self._analyze_api(crop if crop is not None else frame)
            if api_result:
                return {**cv_result, **api_result}   # API overrides CV

        return cv_result

    # ── Cropping ──────────────────────────────────────────────────────────────

    def _crop_torso(self, frame: np.ndarray, pose_result: dict):
        """Crop the upper-body region using shoulder & hip landmarks."""
        lms = pose_result.get("landmarks", {})
        ls  = lms.get("left_shoulder")
        rs  = lms.get("right_shoulder")
        lh  = lms.get("left_hip")
        rh  = lms.get("right_hip")

        if not all([ls, rs, lh, rh]):
            return None

        h, w = frame.shape[:2]
        x1 = max(0, min(ls[0], rs[0]) - 40)
        y1 = max(0, min(ls[1], rs[1]) - 40)
        x2 = min(w, max(ls[0], rs[0]) + 40)
        y2 = min(h, max(lh[1], rh[1]) + 30)

        if x2 <= x1 or y2 <= y1:
            return None

        return frame[y1:y2, x1:x2]

    # ── CV Analysis ───────────────────────────────────────────────────────────

    def _analyze_cv(self, img: np.ndarray) -> dict:
        palette = self._dominant_colors(img, k=self.cfg.COLOR_PALETTE_CLUSTERS)
        dominant = palette[0] if palette else "Unknown"

        # Heuristic style from color+texture
        style, formality = self._heuristic_style(img, palette)

        return {
            "style":         style,
            "dominant_color": dominant,
            "palette":       palette[:3],
            "formality":     formality,
            "description":   f"{dominant} {style} outfit",
        }

    def _dominant_colors(self, img: np.ndarray, k: int = 5) -> list:
        """K-means color clustering → top color names."""
        small = cv2.resize(img, (80, 80))
        pixels = small.reshape(-1, 3).astype(np.float32)

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, centers = cv2.kmeans(
            pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
        )
        counts = np.bincount(labels.flatten(), minlength=k)
        order  = counts.argsort()[::-1]

        names = []
        for i in order:
            bgr = centers[i].astype(np.uint8)
            hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0][0]
            name = _hue_to_color_name(int(hsv[0]), int(hsv[1]), int(hsv[2]))
            if name not in names:
                names.append(name)

        return names

    def _heuristic_style(self, img: np.ndarray, palette: list) -> tuple:
        """
        Very rough heuristic: formality score based on achromatic dominance
        and texture variance.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        texture_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        achromatic = sum(1 for c in palette if c in ("Black", "White", "Gray"))
        formality = min(1.0, achromatic * 0.35 + (1 / (1 + texture_var / 200)) * 0.35)

        if formality > 0.6:
            style = "formal"
        elif formality > 0.35:
            style = "business"
        elif "Orange" in palette or "Yellow" in palette:
            style = "casual"
        else:
            style = "casual"

        return style, round(formality, 2)

    # ── Anthropic API Analysis ────────────────────────────────────────────────

    def _api_ready(self) -> bool:
        return (time.time() - self._last_api_call) > self._api_cooldown

    def _analyze_api(self, img: np.ndarray) -> dict | None:
        """
        Send image to Claude claude-opus-4-5 for outfit analysis.
        Returns dict or None on failure.
        """
        self._last_api_call = time.time()

        try:
            b64 = self._encode_image(img)
            prompt = (
                "Analyze the outfit visible in this image. "
                "Respond ONLY with a JSON object (no markdown) with keys: "
                "style (one of: formal/casual/traditional/athletic/streetwear/business), "
                "dominant_color (single color name), "
                "palette (array of up to 3 color names), "
                "formality (float 0.0–1.0), "
                "description (one sentence). "
                "Example: {\"style\":\"casual\",\"dominant_color\":\"Blue\","
                "\"palette\":[\"Blue\",\"White\"],\"formality\":0.2,"
                "\"description\":\"Light blue denim jacket over white t-shirt.\"}"
            )

            payload = json.dumps({
                "model": self.cfg.ANTHROPIC_MODEL,
                "max_tokens": 256,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": b64,
                        }},
                        {"type": "text", "text": prompt},
                    ]
                }]
            }).encode()

            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": self.cfg.ANTHROPIC_API_KEY,
                    "anthropic-version": "2023-06-01",
                },
                method="POST",
            )

            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read())

            text = data["content"][0]["text"].strip()
            # Strip any markdown fences if model includes them
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            return json.loads(text)

        except Exception as e:
            print(f"[WARN] Outfit API call failed: {e}")
            return None

    def _encode_image(self, img: np.ndarray) -> str:
        """Resize + JPEG-encode → base64 string."""
        h, w = img.shape[:2]
        max_dim = self.cfg.API_RESIZE_MAX_DIM
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)))

        _, buf = cv2.imencode(
            ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.API_ANALYSIS_JPEG_QUALITY]
        )
        return base64.b64encode(buf).decode()

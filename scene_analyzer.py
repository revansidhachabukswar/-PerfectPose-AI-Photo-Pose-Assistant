"""
modules/scene_analyzer.py
==========================
Classifies the background scene using:
  • CV heuristics (color statistics, edge density)
  • Optional Claude Vision API for richer classification
"""

import cv2
import numpy as np
import base64
import json
import time
import urllib.request


class SceneAnalyzer:
    def __init__(self, cfg, use_api: bool = True):
        self.cfg     = cfg
        self.use_api = use_api and bool(cfg.ANTHROPIC_API_KEY)

        self._last_api_call = 0
        self._api_cooldown  = 8.0   # scene changes less often than outfit

    # ── Public ────────────────────────────────────────────────────────────────

    def analyze(self, frame: np.ndarray) -> dict:
        """
        Returns:
            scene_type    : str   e.g. "outdoor_nature"
            lighting      : str   "bright" | "dim" | "mixed" | "backlit"
            background_color: str dominant background color
            tips          : list[str]  lighting/framing tips
            description   : str
        """
        bg = self._extract_background(frame)
        cv_result = self._analyze_cv(frame, bg)

        if self.use_api and self._api_ready():
            api_result = self._analyze_api(frame)
            if api_result:
                merged = {**cv_result, **api_result}
                # Always keep CV lighting analysis (faster & accurate)
                merged["lighting"] = cv_result["lighting"]
                merged["tips"]     = self._lighting_tips(cv_result["lighting"],
                                                         merged.get("scene_type", ""))
                return merged

        return cv_result

    # ── Background extraction ─────────────────────────────────────────────────

    def _extract_background(self, frame: np.ndarray) -> np.ndarray:
        """
        Rough background: take left 20% and right 20% strips,
        plus top 15% strip (usually free of person).
        """
        h, w = frame.shape[:2]
        left  = frame[:, :int(w * 0.20)]
        right = frame[:, int(w * 0.80):]
        top   = frame[:int(h * 0.15), :]
        return np.vstack([
            left.reshape(-1, 3),
            right.reshape(-1, 3),
            top.reshape(-1, 3),
        ])

    # ── CV Analysis ───────────────────────────────────────────────────────────

    def _analyze_cv(self, frame: np.ndarray, bg_pixels: np.ndarray) -> dict:
        # ── Dominant BG color ─────────────────────────────────────────────────
        bg_mean = bg_pixels.mean(axis=0).astype(int)  # BGR
        bg_hsv  = cv2.cvtColor(np.uint8([[bg_mean]]), cv2.COLOR_BGR2HSV)[0][0]
        bg_color = self._hsv_to_name(bg_hsv)

        # ── Lighting analysis ─────────────────────────────────────────────────
        gray       = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_lum   = float(gray.mean())
        lighting   = self._classify_lighting(frame, gray, mean_lum)

        # ── Scene heuristic ───────────────────────────────────────────────────
        scene_type = self._heuristic_scene(frame, bg_hsv, mean_lum)

        tips = self._lighting_tips(lighting, scene_type)

        return {
            "scene_type":        scene_type,
            "lighting":          lighting,
            "background_color":  bg_color,
            "mean_luminance":    round(mean_lum, 1),
            "tips":              tips,
            "description":       f"{scene_type.replace('_', ' ').title()} with {lighting} lighting",
        }

    def _classify_lighting(self, frame: np.ndarray, gray: np.ndarray, mean_lum: float) -> str:
        if mean_lum > 180:
            return "bright"
        elif mean_lum < 60:
            return "dim"

        # Check for backlighting: person center is darker than background edges
        h, w = gray.shape
        center = gray[h//4:3*h//4, w//4:3*w//4].mean()
        border = (gray[:h//4, :].mean() + gray[3*h//4:, :].mean() +
                  gray[:, :w//4].mean() + gray[:, 3*w//4:].mean()) / 4
        if border > center + 40:
            return "backlit"

        return "mixed"

    def _heuristic_scene(self, frame: np.ndarray, bg_hsv: np.ndarray, mean_lum: float) -> str:
        h_val, s_val, v_val = int(bg_hsv[0]), int(bg_hsv[1]), int(bg_hsv[2])

        # Green dominant → nature
        if 35 < h_val < 85 and s_val > 40:
            return "outdoor_nature"

        # Blue-sky tones
        if 85 < h_val < 130 and s_val > 30 and v_val > 100:
            return "outdoor_urban"

        # Near-neutral, low saturation → indoor wall
        if s_val < 30:
            if v_val > 150:
                return "indoor_plain_wall"
            else:
                return "indoor_room"

        # Bright warm → beach / sunny outdoor
        if h_val < 30 and s_val > 40 and v_val > 150:
            return "outdoor_beach"

        return "indoor_room"

    def _hsv_to_name(self, hsv) -> str:
        h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
        if s < 30:
            if v > 200:   return "White"
            elif v < 60:  return "Dark"
            else:         return "Gray"
        if h < 15 or h >= 165:  return "Red"
        if h < 30:  return "Orange"
        if h < 45:  return "Yellow"
        if h < 85:  return "Green"
        if h < 130: return "Blue"
        return "Purple"

    def _lighting_tips(self, lighting: str, scene_type: str) -> list:
        tips = []
        if lighting == "dim":
            tips.append(" Move closer to a light source")
            tips.append("Face a window for natural fill light")
        elif lighting == "backlit":
            tips.append("Strong light behind you — turn around or use fill flash")
            tips.append("Try facing the light source")
        elif lighting == "bright" and "outdoor" in scene_type:
            tips.append("Harsh sunlight — look for open shade")
            tips.append("Golden hour (1h after sunrise/before sunset) is ideal")
        if not tips:
            tips.append("Lighting looks good!")
        return tips

    # ── Anthropic API ─────────────────────────────────────────────────────────

    def _api_ready(self) -> bool:
        return (time.time() - self._last_api_call) > self._api_cooldown

    def _analyze_api(self, frame: np.ndarray) -> dict | None:
        self._last_api_call = time.time()
        try:
            b64 = self._encode_image(frame)
            prompt = (
                "Analyze the background/scene in this image. "
                "Respond ONLY with a JSON object (no markdown, no code fences) with keys: "
                "scene_type (one of: indoor_plain_wall/indoor_room/indoor_office/"
                "outdoor_nature/outdoor_urban/outdoor_beach/outdoor_garden/studio), "
                "description (one sentence about the background). "
                "Example: {\"scene_type\":\"outdoor_nature\","
                "\"description\":\"Lush green park with trees in the background.\"}"
            )

            payload = json.dumps({
                "model": self.cfg.ANTHROPIC_MODEL,
                "max_tokens": 128,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {
                            "type": "base64", "media_type": "image/jpeg", "data": b64,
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
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            return json.loads(text)

        except Exception as e:
            print(f"[WARN] Scene API call failed: {e}")
            return None

    def _encode_image(self, img: np.ndarray) -> str:
        h, w = img.shape[:2]
        max_dim = self.cfg.API_RESIZE_MAX_DIM
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)))
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY,
                                            self.cfg.API_ANALYSIS_JPEG_QUALITY])
        return base64.b64encode(buf).decode()

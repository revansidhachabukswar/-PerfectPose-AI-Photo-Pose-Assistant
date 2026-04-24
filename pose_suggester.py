"""
modules/pose_suggester.py
==========================
Takes pose + outfit + scene → outputs a rich suggestion dict.

Pose rules are stored as a lookup table so they are easy to extend.
A "match score" engine compares the user's current pose to the suggestion.
"""

import numpy as np
import math
from modules.pose_detector import SKELETON_CONNECTIONS


# ─────────────────────────────────────────────────────────────────────────────
# SUGGESTION RULE TABLE
# Keys: (posture, scene_type_prefix, formality_bucket)
#       formality_bucket: "high" (≥0.6), "mid" (0.3–0.6), "low" (<0.3)
# ─────────────────────────────────────────────────────────────────────────────
POSE_RULES = {
    # Formal / indoor ─────────────────────────────────────────────────────────
    ("standing", "indoor", "high"): {
        "pose":         "Power stance — weight evenly balanced, shoulders back",
        "camera_angle": "Eye-level or slightly above",
        "face_dir":     "Look 30° to one side for a confident gaze",
        "hand_place":   "One hand in pocket, other relaxed at side",
        "frame_border": "Clean white border — portrait crop",
        "icon":         "",
    },
    ("sitting", "indoor", "high"): {
        "pose":         "Sit upright, lean forward slightly — shows engagement",
        "camera_angle": "Eye-level",
        "face_dir":     "Face camera directly",
        "hand_place":   "Hands clasped on lap or on desk",
        "frame_border": "Minimal dark frame — editorial look",
        "icon":         "",
    },
    # Casual / indoor ─────────────────────────────────────────────────────────
    ("standing", "indoor", "low"): {
        "pose":         "Lean against a wall — relaxed, candid feel",
        "camera_angle": "Low angle — shoot from hip height up",
        "face_dir":     "Look away from camera for candid shot",
        "hand_place":   "Thumbs in waistband or arms loosely crossed",
        "frame_border": "Rounded corners, retro polaroid style",
        "icon":         "",
    },
    ("sitting", "indoor", "low"): {
        "pose":         "Sit cross-legged or perch on edge of seat",
        "camera_angle": "Slightly above eye-level",
        "face_dir":     "Slight smile, look toward natural light",
        "hand_place":   "One hand supporting chin",
        "frame_border": "Warm film border",
        "icon":         "",
    },
    # Outdoor nature ──────────────────────────────────────────────────────────
    ("standing", "outdoor_nature", "low"): {
        "pose":         "Arms open wide — embrace the landscape",
        "camera_angle": "Wide angle, shoot at sunset for golden tones",
        "face_dir":     "Look toward horizon or close eyes peacefully",
        "hand_place":   "Arms spread wide or reach toward sky",
        "frame_border": "No border — let the scene breathe",
        "icon":         "",
    },
    ("standing", "outdoor_nature", "mid"): {
        "pose":         "Walking pose — mid-stride with natural arm swing",
        "camera_angle": "Eye-level, portrait orientation",
        "face_dir":     "Look back over one shoulder",
        "hand_place":   "Natural swing — one forward, one back",
        "frame_border": "Thin film grain border",
        "icon":         "",
    },
    # Outdoor urban ───────────────────────────────────────────────────────────
    ("standing", "outdoor_urban", "low"): {
        "pose":         "Street style — hands in jacket, chin slightly down",
        "camera_angle": "Low angle looking up — makes you look taller",
        "face_dir":     "Direct eye contact with lens",
        "hand_place":   "Hands in jacket pockets or holding bag strap",
        "frame_border": "Black & white preset border",
        "icon":         "",
    },
    ("standing", "outdoor_urban", "high"): {
        "pose":         "Confident walk — in motion toward camera",
        "camera_angle": "Eye-level, use leading lines (road/path) as guide",
        "face_dir":     "Look past camera — aspirational gaze",
        "hand_place":   "Natural walk, briefcase or bag optional",
        "frame_border": "Clean magazine border",
        "icon":         "",
    },
    # Beach / outdoor nature ──────────────────────────────────────────────────
    ("standing", "outdoor_beach", "low"): {
        "pose":         "Casual beach walk — ankle-deep in waves",
        "camera_angle": "Shoot from sand level (very low angle)",
        "face_dir":     "Look at the ocean or laugh naturally",
        "hand_place":   "Holding shoes or splashing water",
        "frame_border": "Warm analog border with light leak",
        "icon":         "",
    },
    # Lying ───────────────────────────────────────────────────────────────────
    ("lying", "outdoor_nature", "low"): {
        "pose":         "Lay in grass/flowers — flat-lay portrait",
        "camera_angle": "Directly above (bird's eye view)",
        "face_dir":     "Eyes up toward camera, natural smile",
        "hand_place":   "Arms resting naturally by side or behind head",
        "frame_border": "Round circular crop — dreamy effect",
        "icon":         "",
    },
}

# Fallback suggestion for unmatched combinations
DEFAULT_SUGGESTION = {
    "pose":         "Stand tall — feet shoulder-width, slight weight shift",
    "camera_angle": "Eye-level — always a safe choice",
    "face_dir":     "Slight 3/4 turn — shows depth and structure",
    "hand_place":   "Relax hands — shake them out before the shot",
    "frame_border": "Simple clean border",
    "icon":         "",
}


class PoseSuggester:
    def __init__(self, cfg):
        self.cfg = cfg

    # ── Public ────────────────────────────────────────────────────────────────

    def suggest(self, pose_result: dict, outfit: dict, scene: dict) -> dict:
        """Return the best suggestion dict for the current context."""
        posture   = pose_result.get("posture", "standing") or "standing"
        scene_t   = scene.get("scene_type", "indoor_room")
        formality = outfit.get("formality", 0.3)
        formality_bucket = "high" if formality >= 0.6 else ("mid" if formality >= 0.3 else "low")

        # Try most-specific → less-specific keys
        scene_prefix = scene_t  # full match first
        suggestion = POSE_RULES.get((posture, scene_prefix, formality_bucket))

        if not suggestion:
            # Try scene prefix (e.g. "outdoor")
            for key in POSE_RULES:
                if key[0] == posture and scene_t.startswith(key[1]) and key[2] == formality_bucket:
                    suggestion = POSE_RULES[key]
                    break

        if not suggestion:
            # Ignore formality bucket
            for key in POSE_RULES:
                if key[0] == posture and scene_t.startswith(key[1]):
                    suggestion = POSE_RULES[key]
                    break

        if not suggestion:
            suggestion = DEFAULT_SUGGESTION

        # Enrich with context-specific additions
        suggestion = dict(suggestion)  # shallow copy
        suggestion["lighting_tips"] = scene.get("tips", [])
        suggestion["posture_label"] = posture.capitalize()
        suggestion["scene_label"]   = scene_t.replace("_", " ").title()
        suggestion["outfit_label"]  = outfit.get("description", "")
        suggestion["ideal_keypoints"] = self._ideal_keypoints(posture)

        return suggestion

    def compute_match_score(self, pose_result: dict, suggestion: dict) -> float:
        """
        Compare current pose against the ideal keypoints in the suggestion.
        Returns float 0.0–1.0.
        """
        ideal = suggestion.get("ideal_keypoints")
        if not ideal:
            return 0.0

        lms = pose_result.get("landmarks", {})
        scores = []

        for part, target_rel in ideal.items():
            actual = lms.get(part)
            if not actual or actual[2] < 0.4:
                continue

            # Compare the *relative* shoulder-width-normalised position
            ls = lms.get("left_shoulder")
            rs = lms.get("right_shoulder")
            if not ls or not rs:
                continue

            ref_dist = max(abs(rs[0] - ls[0]), 1)
            actual_rel = ((actual[0] - ls[0]) / ref_dist,
                          (actual[1] - ls[1]) / ref_dist)

            dist = math.sqrt((actual_rel[0] - target_rel[0])**2 +
                             (actual_rel[1] - target_rel[1])**2)
            score = max(0.0, 1.0 - dist / 2.0)
            scores.append(score)

        return round(sum(scores) / len(scores), 3) if scores else 0.0

    # ── Ideal keypoints (relative to shoulder width) ──────────────────────────

    def _ideal_keypoints(self, posture: str) -> dict:
        """
        Normalised coordinates relative to left_shoulder.
        x: 0=left shoulder, 1=right shoulder
        y: positive = downward
        """
        if posture == "standing":
            return {
                "left_wrist":  (-0.3, 1.5),
                "right_wrist": (1.3,  1.5),
                "left_hip":    (0.1,  1.8),
                "right_hip":   (0.9,  1.8),
                "left_knee":   (0.1,  3.2),
                "right_knee":  (0.9,  3.2),
            }
        elif posture == "sitting":
            return {
                "left_wrist":  (0.2,  1.4),
                "right_wrist": (0.8,  1.4),
                "left_hip":    (0.1,  1.5),
                "right_hip":   (0.9,  1.5),
            }
        elif posture == "lying":
            return {
                "left_wrist":  (0.0,  0.5),
                "right_wrist": (1.0,  0.5),
                "left_hip":    (0.1,  1.0),
                "right_hip":   (0.9,  1.0),
            }
        return {}

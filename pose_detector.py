"""
modules/pose_detector.py
========================
Wraps MediaPipe Pose to return a clean, structured pose result dict every frame.

Keypoint indices follow the MediaPipe 33-landmark schema:
https://developers.google.com/mediapipe/solutions/vision/pose_landmarker
"""

import cv2
import numpy as np
import mediapipe as mp


# ── MediaPipe landmark indices ────────────────────────────────────────────────
LM = {
    "nose":           0,
    "left_eye":       1,  "right_eye":       2,
    "left_ear":       3,  "right_ear":        4,
    "left_shoulder":  11, "right_shoulder":  12,
    "left_elbow":     13, "right_elbow":     14,
    "left_wrist":     15, "right_wrist":     16,
    "left_hip":       23, "right_hip":       24,
    "left_knee":      25, "right_knee":      26,
    "left_ankle":     27, "right_ankle":     28,
}

# Skeleton connections for drawing (pairs of LM keys)
SKELETON_CONNECTIONS = [
    ("left_shoulder",  "right_shoulder"),
    ("left_shoulder",  "left_elbow"),
    ("left_elbow",     "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow",    "right_wrist"),
    ("left_shoulder",  "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip",       "right_hip"),
    ("left_hip",       "left_knee"),
    ("left_knee",      "left_ankle"),
    ("right_hip",      "right_knee"),
    ("right_knee",     "right_ankle"),
    ("nose",           "left_shoulder"),
    ("nose",           "right_shoulder"),
]


class PoseDetector:
    def __init__(self, cfg):
        self.cfg = cfg
        self._mp_pose = mp.solutions.pose
        self.pose = self._mp_pose.Pose(
            static_image_mode=False,
            model_complexity=cfg.POSE_MODEL_COMPLEXITY,
            smooth_landmarks=True,
            min_detection_confidence=cfg.POSE_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=cfg.POSE_MIN_TRACKING_CONFIDENCE,
        )

    def detect(self, frame: np.ndarray) -> dict:
        """
        Runs MediaPipe pose estimation on a BGR frame.

        Returns
        -------
        dict with keys:
            detected    : bool
            landmarks   : dict[name -> (px, py, visibility)]
            raw         : MediaPipe pose_landmarks object (or None)
            body_bbox   : (x1,y1,x2,y2) bounding box of detected body (pixels)
            posture     : rough posture class: 'standing' | 'sitting' | 'lying'
            torso_angle : degrees, 0=vertical, 90=horizontal
        """
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)

        if not result.pose_landmarks:
            return {"detected": False, "landmarks": {}, "raw": None,
                    "body_bbox": None, "posture": None, "torso_angle": None}

        lms = result.pose_landmarks.landmark

        # ── Convert to pixel coords ───────────────────────────────────────────
        landmarks = {}
        xs, ys = [], []
        for name, idx in LM.items():
            lm = lms[idx]
            px = int(lm.x * w)
            py = int(lm.y * h)
            landmarks[name] = (px, py, lm.visibility)
            if lm.visibility > 0.5:
                xs.append(px)
                ys.append(py)

        body_bbox = (min(xs), min(ys), max(xs), max(ys)) if xs else None

        # ── Posture classification ────────────────────────────────────────────
        posture = self._classify_posture(landmarks, h)

        # ── Torso angle ───────────────────────────────────────────────────────
        torso_angle = self._torso_angle(landmarks)

        return {
            "detected":    True,
            "landmarks":   landmarks,
            "raw":         result.pose_landmarks,
            "body_bbox":   body_bbox,
            "posture":     posture,
            "torso_angle": torso_angle,
        }

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _classify_posture(self, landmarks: dict, frame_height: int) -> str:
        """
        Heuristic posture detection based on hip/knee/shoulder positions.
        """
        ls = landmarks.get("left_shoulder")
        rs = landmarks.get("right_shoulder")
        lh = landmarks.get("left_hip")
        rh = landmarks.get("right_hip")
        lk = landmarks.get("left_knee")
        rk = landmarks.get("right_knee")
        la = landmarks.get("left_ankle")
        ra = landmarks.get("right_ankle")

        if not all([ls, rs, lh, rh]):
            return "unknown"

        sh_y  = (ls[1] + rs[1]) / 2
        hip_y = (lh[1] + rh[1]) / 2

        if lk and rk:
            knee_y = (lk[1] + rk[1]) / 2
            # If knee is close to hip level → sitting
            if abs(knee_y - hip_y) < (frame_height * 0.10):
                return "sitting"
            # If knee is above hip → lying
            if knee_y < hip_y:
                return "lying"

        if la and ra:
            ankle_y = (la[1] + ra[1]) / 2
            # Typical standing: tall span between shoulder and ankle
            span = ankle_y - sh_y
            if span > frame_height * 0.35:
                return "standing"

        return "standing"  # default

    def _torso_angle(self, landmarks: dict) -> float:
        """
        Angle of the spine vector (mid-shoulder → mid-hip) from vertical.
        0° = perfectly upright, 90° = horizontal.
        """
        ls = landmarks.get("left_shoulder")
        rs = landmarks.get("right_shoulder")
        lh = landmarks.get("left_hip")
        rh = landmarks.get("right_hip")

        if not all([ls, rs, lh, rh]):
            return 0.0

        sh_x  = (ls[0] + rs[0]) / 2
        sh_y  = (ls[1] + rs[1]) / 2
        hip_x = (lh[0] + rh[0]) / 2
        hip_y = (lh[1] + rh[1]) / 2

        dx = hip_x - sh_x
        dy = hip_y - sh_y

        if dy == 0:
            return 90.0

        angle = abs(np.degrees(np.arctan(dx / dy)))
        return round(angle, 1)

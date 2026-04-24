"""
modules/overlay_renderer.py
============================
Renders all visual overlays onto the camera frame using OpenCV.

Layers (bottom → top):
  1. Raw camera frame
  2. Skeleton / pose guide (MediaPipe landmarks)
  3. Ideal pose outline (ghost silhouette)
  4. Directional arrows (hand/face guidance)
  5. HUD panels (suggestion text, match score, FPS, etc.)
  6. Capture flash / countdown effect
"""

import cv2
import numpy as np
import time
import math

from modules.pose_detector import LM, SKELETON_CONNECTIONS


# ── Panel layout constants ────────────────────────────────────────────────────
PANEL_LEFT_W   = 300
PANEL_RIGHT_W  = 300
SCORE_BAR_H    = 12


class OverlayRenderer:
    def __init__(self, cfg, frame_w: int, frame_h: int):
        self.cfg     = cfg
        self.W       = frame_w
        self.H       = frame_h

        self._show_skeleton   = True
        self._show_ideal_pose = True
        self._show_help       = False

        self._flash_until = 0.0   # timestamp until which to show capture flash

    # ── Public toggles ────────────────────────────────────────────────────────
    def toggle_skeleton(self):   self._show_skeleton   = not self._show_skeleton
    def toggle_ideal_pose(self): self._show_ideal_pose = not self._show_ideal_pose
    def toggle_help(self):       self._show_help       = not self._show_help
    def trigger_flash(self):     self._flash_until     = time.time() + 0.25

    # ── Main render ───────────────────────────────────────────────────────────

    def render(self, frame: np.ndarray, *, pose_result: dict, outfit_result: dict,
               scene_result: dict, suggestion: dict, match_score: float,
               fps: float, captured_path: str | None) -> np.ndarray:

        if captured_path:
            self.trigger_flash()

        # ── Pose overlays ─────────────────────────────────────────────────────
        if pose_result.get("detected"):
            if self._show_ideal_pose and suggestion:
                self._draw_ideal_pose(frame, pose_result, suggestion)
            if self._show_skeleton:
                self._draw_skeleton(frame, pose_result)
            if suggestion:
                self._draw_arrows(frame, pose_result, suggestion)

        # ── HUD panels ────────────────────────────────────────────────────────
        self._draw_left_panel(frame, suggestion, scene_result, outfit_result)
        self._draw_right_panel(frame, suggestion, match_score)
        self._draw_top_bar(frame, fps, pose_result, outfit_result, scene_result)
        self._draw_match_bar(frame, match_score)

        # ── Help overlay ─────────────────────────────────────────────────────
        if self._show_help:
            self._draw_help(frame)

        # ── Capture flash ─────────────────────────────────────────────────────
        if time.time() < self._flash_until:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (self.W, self.H), (255, 255, 255), -1)
            cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
            self._text(frame, "CAPTURED!", (self.W // 2 - 90, self.H // 2),
                       scale=1.4, color=self.cfg.COLOR_GREEN, thickness=2)

        return frame

    # ── Skeleton ──────────────────────────────────────────────────────────────

    def _draw_skeleton(self, frame: np.ndarray, pose_result: dict):
        lms = pose_result["landmarks"]
        color = self.cfg.COLOR_SKELETON

        for a_name, b_name in SKELETON_CONNECTIONS:
            a = lms.get(a_name)
            b = lms.get(b_name)
            if a and b and a[2] > 0.4 and b[2] > 0.4:
                cv2.line(frame, (a[0], a[1]), (b[0], b[1]), color, 2, cv2.LINE_AA)

        for name, (px, py, vis) in lms.items():
            if vis > 0.5:
                cv2.circle(frame, (px, py), 5, color, -1, cv2.LINE_AA)
                cv2.circle(frame, (px, py), 5, self.cfg.COLOR_WHITE, 1, cv2.LINE_AA)

    # ── Ideal pose ghost ──────────────────────────────────────────────────────

    def _draw_ideal_pose(self, frame: np.ndarray, pose_result: dict, suggestion: dict):
        """
        Draw a semi-transparent ghost skeleton at the ideal positions.
        """
        ideal_rel = suggestion.get("ideal_keypoints", {})
        if not ideal_rel:
            return

        lms = pose_result["landmarks"]
        ls  = lms.get("left_shoulder")
        rs  = lms.get("right_shoulder")
        if not ls or not rs:
            return

        ref_x    = ls[0]
        ref_y    = ls[1]
        ref_dist = max(abs(rs[0] - ls[0]), 1)

        # Compute pixel positions for ideal keypoints
        ideal_px = {}
        for name, (rx, ry) in ideal_rel.items():
            ideal_px[name] = (
                int(ref_x + rx * ref_dist),
                int(ref_y + ry * ref_dist),
            )

        # Draw ghost connections
        overlay = frame.copy()
        ghost_color = self.cfg.COLOR_IDEAL_POSE

        ideal_connections = [
            ("left_wrist",  "left_hip"),
            ("right_wrist", "right_hip"),
            ("left_hip",    "right_hip"),
            ("left_hip",    "left_knee"),
            ("right_hip",   "right_knee"),
        ]
        for a, b in ideal_connections:
            pa = ideal_px.get(a)
            pb = ideal_px.get(b)
            if pa and pb:
                cv2.line(overlay, pa, pb, ghost_color, 3, cv2.LINE_AA)

        for pt in ideal_px.values():
            cv2.circle(overlay, pt, 7, ghost_color, -1, cv2.LINE_AA)
            cv2.circle(overlay, pt, 7, self.cfg.COLOR_WHITE, 1, cv2.LINE_AA)

        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

    # ── Direction arrows ──────────────────────────────────────────────────────

    def _draw_arrows(self, frame: np.ndarray, pose_result: dict, suggestion: dict):
        """
        Draw arrows nudging the user's hands toward their ideal positions.
        """
        ideal_rel = suggestion.get("ideal_keypoints", {})
        lms       = pose_result["landmarks"]
        ls = lms.get("left_shoulder")
        rs = lms.get("right_shoulder")
        if not ls or not rs:
            return

        ref_x    = ls[0]
        ref_y    = ls[1]
        ref_dist = max(abs(rs[0] - ls[0]), 1)

        for part in ("left_wrist", "right_wrist"):
            actual = lms.get(part)
            target_rel = ideal_rel.get(part)
            if not actual or not target_rel or actual[2] < 0.4:
                continue

            tx = int(ref_x + target_rel[0] * ref_dist)
            ty = int(ref_y + target_rel[1] * ref_dist)
            ax, ay = actual[0], actual[1]

            dist = math.sqrt((tx - ax)**2 + (ty - ay)**2)
            if dist < ref_dist * 0.25:   # close enough — no arrow
                continue

            self._draw_arrow(frame, (ax, ay), (tx, ty), self.cfg.COLOR_YELLOW)

    @staticmethod
    def _draw_arrow(frame, start, end, color, thickness=2):
        cv2.arrowedLine(frame, start, end, color, thickness,
                        tipLength=0.25, line_type=cv2.LINE_AA)

    # ── Left panel — suggestion ───────────────────────────────────────────────

    def _draw_left_panel(self, frame, suggestion, scene_result, outfit_result):
        if not suggestion:
            return

        W, H = PANEL_LEFT_W, self.H
        panel = np.zeros((H, W, 3), dtype=np.uint8)
        panel[:] = (20, 20, 25)

        # Header
        cv2.rectangle(panel, (0, 0), (W, 52), (35, 35, 45), -1)
        self._text(panel, "POSE GUIDE", (10, 32), scale=0.7,
                   color=self.cfg.COLOR_ACCENT, thickness=2)

        y = 70
        icon = suggestion.get("icon", "📸")
        items = [
            ("Pose",    suggestion.get("pose", "")),
            ("Angle",   suggestion.get("camera_angle", "")),
            ("Face",    suggestion.get("face_dir", "")),
            ("Hands",   suggestion.get("hand_place", "")),
            ("Frame",   suggestion.get("frame_border", "")),
        ]

        for label, value in items:
            self._text(panel, label.upper(), (10, y), scale=0.42,
                       color=self.cfg.COLOR_ACCENT, thickness=1)
            y += 18
            for line in self._wrap(value, max_chars=34):
                self._text(panel, line, (12, y), scale=0.46,
                           color=self.cfg.COLOR_WHITE, thickness=1)
                y += 18
            y += 6
            cv2.line(panel, (10, y), (W - 10, y), (50, 50, 60), 1)
            y += 10

        # Scene & outfit tags
        y = max(y, H - 140)
        scene = scene_result.get("scene_label", scene_result.get("scene_type", ""))
        outfit = outfit_result.get("description", "")
        self._text(panel, " " + scene[:35],  (10, y + 16), scale=0.43,
                   color=(160, 200, 160))
        self._text(panel, " " + outfit[:35], (10, y + 38), scale=0.43,
                   color=(200, 170, 220))

        # Lighting tips
        tips = suggestion.get("lighting_tips", [])
        ty = y + 60
        for tip in tips[:2]:
            self._text(panel, tip[:40], (10, ty), scale=0.40,
                       color=self.cfg.COLOR_YELLOW)
            ty += 20

        # Blend panel onto frame
        alpha = self.cfg.PANEL_ALPHA
        roi = frame[:, :W]
        cv2.addWeighted(panel, alpha, roi, 1 - alpha, 0, roi)

    # ── Right panel — score ───────────────────────────────────────────────────

    def _draw_right_panel(self, frame, suggestion, match_score: float):
        W = PANEL_RIGHT_W
        H = self.H
        panel = np.zeros((H, W, 3), dtype=np.uint8)
        panel[:] = (20, 20, 25)

        cv2.rectangle(panel, (0, 0), (W, 52), (35, 35, 45), -1)
        self._text(panel, "MATCH SCORE", (10, 32), scale=0.7,
                   color=self.cfg.COLOR_ACCENT, thickness=2)

        # Circular score dial
        cx, cy, r = W // 2, 140, 70
        pct = match_score
        angle = int(pct * 360)

        # Background circle
        cv2.circle(panel, (cx, cy), r, (50, 50, 60), 8)
        # Score arc (approximated with lines)
        for deg in range(0, angle, 3):
            rad = math.radians(deg - 90)
            x1 = int(cx + (r - 4) * math.cos(rad))
            y1 = int(cy + (r - 4) * math.sin(rad))
            x2 = int(cx + (r + 4) * math.cos(rad))
            y2 = int(cy + (r + 4) * math.sin(rad))
            col = self._score_color(pct)
            cv2.line(panel, (x1, y1), (x2, y2), col, 2)

        # Score text
        score_str = f"{int(pct * 100)}%"
        (tw, th), _ = cv2.getTextSize(score_str, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.putText(panel, score_str, (cx - tw // 2, cy + th // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, self._score_color(pct), 2, cv2.LINE_AA)

        # Status label
        label = "Perfect! " if pct >= 0.8 else ("Almost there!" if pct >= 0.5 else "Adjust pose")
        self._text(panel, label, (W // 2 - 60, cy + r + 20), scale=0.5,
                   color=self._score_color(pct))

        # Auto-capture progress
        if match_score >= self.cfg.AUTO_CAPTURE_THRESHOLD:
            self._text(panel, "⏱ Auto-capture ready!", (10, cy + r + 50),
                       scale=0.48, color=self.cfg.COLOR_GREEN)

        # Posture info
        if suggestion:
            y = cy + r + 80
            self._text(panel, "POSTURE", (10, y), scale=0.42,
                       color=self.cfg.COLOR_ACCENT)
            self._text(panel, suggestion.get("posture_label", ""), (10, y + 20),
                       scale=0.55, color=self.cfg.COLOR_WHITE)

            y += 55
            self._text(panel, "SUGGESTED", (10, y), scale=0.42,
                       color=self.cfg.COLOR_ACCENT)
            pose_text = suggestion.get("pose", "")
            for line in self._wrap(pose_text, 32):
                self._text(panel, line, (10, y + 18), scale=0.43,
                           color=self.cfg.COLOR_WHITE)
                y += 18

        # Controls reminder
        controls = ["[Q] Quit", "[S] Save", "[G] Skeleton", "[I] Ideal pose", "[H] Help"]
        cy2 = H - (len(controls) * 20) - 10
        for ctrl in controls:
            self._text(panel, ctrl, (10, cy2), scale=0.40, color=(120, 120, 140))
            cy2 += 20

        # Blend onto frame right side
        alpha = self.cfg.PANEL_ALPHA
        roi = frame[:, self.W - W:]
        cv2.addWeighted(panel, alpha, roi, 1 - alpha, 0, roi)

    # ── Top bar ───────────────────────────────────────────────────────────────

    def _draw_top_bar(self, frame, fps, pose_result, outfit_result, scene_result):
        bar = np.zeros((44, self.W, 3), dtype=np.uint8)
        bar[:] = (15, 15, 20)

        self._text(bar, "AI CAMERA ASSISTANT", (PANEL_LEFT_W + 10, 28),
                   scale=0.65, color=self.cfg.COLOR_WHITE, thickness=2)

        fps_str = f"FPS: {fps:.0f}"
        self._text(bar, fps_str, (self.W - PANEL_RIGHT_W - 100, 28),
                   scale=0.55, color=self.cfg.COLOR_GREEN)

        detected_str = "Pose detected" if pose_result.get("detected") else "No pose"
        col = self.cfg.COLOR_GREEN if pose_result.get("detected") else self.cfg.COLOR_RED
        self._text(bar, detected_str, (self.W - PANEL_RIGHT_W - 230, 28),
                   scale=0.48, color=col)

        alpha = 0.85
        roi = frame[:44, :]
        cv2.addWeighted(bar, alpha, roi, 1 - alpha, 0, roi)

    # ── Bottom match bar ──────────────────────────────────────────────────────

    def _draw_match_bar(self, frame, match_score: float):
        y0 = self.H - SCORE_BAR_H - 4
        bw = self.W - PANEL_LEFT_W - PANEL_RIGHT_W
        x0 = PANEL_LEFT_W

        # Background track
        cv2.rectangle(frame, (x0, y0), (x0 + bw, y0 + SCORE_BAR_H), (40, 40, 50), -1)
        # Fill
        fill_w = int(bw * match_score)
        if fill_w > 0:
            cv2.rectangle(frame, (x0, y0), (x0 + fill_w, y0 + SCORE_BAR_H),
                          self._score_color(match_score), -1)
        # Threshold line
        thr_x = x0 + int(bw * self.cfg.AUTO_CAPTURE_THRESHOLD)
        cv2.line(frame, (thr_x, y0 - 4), (thr_x, y0 + SCORE_BAR_H + 4),
                 self.cfg.COLOR_WHITE, 1)
        self._text(frame, "capture", (thr_x - 30, y0 - 8), scale=0.35,
                   color=self.cfg.COLOR_WHITE)

    # ── Help overlay ──────────────────────────────────────────────────────────

    def _draw_help(self, frame: np.ndarray):
        lines = [
            "KEYBOARD SHORTCUTS",
            "",
            "  Q / ESC  → Quit",
            "  S        → Manual save photo",
            "  G        → Toggle skeleton overlay",
            "  I        → Toggle ideal pose guide",
            "  H        → Toggle this help",
            "",
            "AUTO-CAPTURE fires when match score ≥ 70 %",
        ]
        panel = np.zeros((len(lines) * 26 + 30, 370, 3), dtype=np.uint8)
        panel[:] = (20, 20, 25)
        cv2.rectangle(panel, (0, 0), (370, panel.shape[0]), (60, 60, 80), 2)

        for i, line in enumerate(lines):
            col = self.cfg.COLOR_ACCENT if i == 0 else self.cfg.COLOR_WHITE
            self._text(panel, line, (15, 20 + i * 26), scale=0.52,
                       color=col, thickness=1 if i > 0 else 2)

        x = (self.W - 370) // 2
        y = (self.H - panel.shape[0]) // 2
        roi = frame[y:y + panel.shape[0], x:x + 370]
        cv2.addWeighted(panel, 0.88, roi, 0.12, 0, roi)

    # ── Utilities ─────────────────────────────────────────────────────────────

    def _score_color(self, score: float) -> tuple:
        if score >= 0.8:
            return self.cfg.COLOR_GREEN
        elif score >= 0.5:
            return self.cfg.COLOR_YELLOW
        else:
            return self.cfg.COLOR_RED

    @staticmethod
    def _text(img, text, pos, scale=0.5, color=(255, 255, 255), thickness=1):
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thickness, cv2.LINE_AA)

    @staticmethod
    def _wrap(text: str, max_chars: int) -> list:
        words = text.split()
        lines, cur = [], ""
        for w in words:
            if len(cur) + len(w) + 1 <= max_chars:
                cur = (cur + " " + w).strip()
            else:
                if cur:
                    lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines or [""]

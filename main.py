"""
AI Camera Assistant — Main Entry Point
=======================================
Real-time pose guidance, outfit analysis, and smart photo suggestions.

Usage:
    python main.py                  # Webcam mode
    python main.py --source 1       # External camera
    python main.py --source video.mp4  # Video file (for testing)
    python main.py --no-api         # Run without Anthropic API (CV-only mode)
"""

import cv2
import argparse
import time
import sys
from modules.pose_detector import PoseDetector
from modules.outfit_analyzer import OutfitAnalyzer
from modules.scene_analyzer import SceneAnalyzer
from modules.pose_suggester import PoseSuggester
from modules.overlay_renderer import OverlayRenderer
from modules.auto_capture import AutoCapture
from config import Config


def parse_args():
    parser = argparse.ArgumentParser(description="AI Camera Assistant")
    parser.add_argument("--source", default=0, help="Camera index or video path")
    parser.add_argument("--width", type=int, default=1680)
    parser.add_argument("--height", type=int, default=1320)
    parser.add_argument("--no-api", action="store_true", help="Disable Anthropic API (CV-only mode)")
    parser.add_argument("--output-dir", default="output", help="Directory to save captured photos")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config()

 #  Try to convert source to int (camera index) 
    try:
        source = int(args.source)
    except ValueError:
        source = args.source  # video file path

    # ── Camera setup ──────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera/source: {source}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Camera opened: {actual_w}x{actual_h}")

    # ── Module initialization ─────────────────────────────────────────────────
    use_api = not args.no_api
    pose_detector  = PoseDetector(cfg)
    outfit_analyzer = OutfitAnalyzer(cfg, use_api=use_api)
    scene_analyzer  = SceneAnalyzer(cfg, use_api=use_api)
    pose_suggester  = PoseSuggester(cfg)
    overlay_renderer = OverlayRenderer(cfg, actual_w, actual_h)
    auto_capture    = AutoCapture(cfg, args.output_dir)

    # ── State ─────────────────────────────────────────────────────────────────
    fps_timer = time.time()
    frame_count = 0
    fps = 0

    # AI analysis runs every N frames (expensive operations)
    ANALYSIS_INTERVAL = 30          # outfit + scene — every 30 frames (~1s)
    analysis_frame_count = 0
    last_outfit_result  = {}
    last_scene_result   = {}
    last_suggestion     = {}
    pose_match_score    = 0.0

    print("[INFO] Starting AI Camera Assistant. Press 'q' to quit, 's' to save, 'h' for help.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame read failed — end of stream or camera error.")
            break

        frame_count += 1
        analysis_frame_count += 1

        # ── FPS calculation ───────────────────────────────────────────────────
        if frame_count % 15 == 0:
            now = time.time()
            fps = 15 / (now - fps_timer)
            fps_timer = now

        # ── 1. Pose Detection (every frame) ───────────────────────────────────
        pose_result = pose_detector.detect(frame)

        # ── 2. Outfit + Scene Analysis (every N frames) ───────────────────────
        if analysis_frame_count >= ANALYSIS_INTERVAL:
            analysis_frame_count = 0

            if pose_result["detected"]:
                last_outfit_result = outfit_analyzer.analyze(frame, pose_result)
                last_scene_result  = scene_analyzer.analyze(frame)

                # ── 3. Pose Suggestion ────────────────────────────────────────
                last_suggestion = pose_suggester.suggest(
                    pose_result, last_outfit_result, last_scene_result
                )

        # ── 4. Pose Match Score ───────────────────────────────────────────────
        if pose_result["detected"] and last_suggestion:
            pose_match_score = pose_suggester.compute_match_score(
                pose_result, last_suggestion
            )

        # ── 5. Auto Capture ───────────────────────────────────────────────────
        # ── 5. Auto Capture ───────────────────────────────────────────
        captured_path = None

        if pose_result["detected"] and last_suggestion:
            captured_path = auto_capture.check_and_capture(frame, pose_match_score)

            if captured_path:
                print(f"[AUTO CAPTURED] {captured_path}")

        # ── 6. Render Overlays ────────────────────────────────────────
        output_frame = overlay_renderer.render(
            frame.copy(),
            pose_result=pose_result,
            outfit_result=last_outfit_result,
            scene_result=last_scene_result,
            suggestion=last_suggestion,
            match_score=pose_match_score,
            fps=fps,
            captured_path=captured_path,
        )

        cv2.imshow("AI Camera Assistant", output_frame)

        # ── Key Handling (INSIDE LOOP) ────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:
            break

        elif key == ord('s'):
            path = auto_capture.save(frame, reason="manual")
            print(f"[SAVED] {path}")

        elif key == ord('h'):
            overlay_renderer.toggle_help()

        elif key == ord('g'):
            overlay_renderer.toggle_skeleton()

        elif key == ord('i'):
            overlay_renderer.toggle_ideal_pose()

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Session ended.")


if __name__ == "__main__":
    main()

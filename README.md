# 🎥 AI Camera Assistant

A real-time, AI-powered camera assistant that detects your pose, analyzes your outfit and background,
and overlays visual guides to help you take the perfect photo — all from a webcam.

---

## ✨ Features

| Feature | Technology |
|---|---|
| Real-time pose detection (33 keypoints) | MediaPipe Pose |
| Skeleton + ideal pose overlay | OpenCV drawing |
| Direction arrows for hands | OpenCV arrowedLine |
| Outfit color & style analysis | K-means + Claude Vision API |
| Background scene classification | HSV heuristics + Claude Vision API |
| Smart pose suggestions (pose/angle/face/hands) | Rule engine + pose context |
| Match score dial (0–100 %) | Geometric keypoint comparison |
| Auto-capture when pose matches suggestion | Threshold + countdown logic |
| Lighting improvement tips | Luminance + backlight detection |

---

## 🏗 Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                        main.py (Orchestrator)                  │
│  ┌──────────┐  ┌──────────────┐  ┌─────────────┐             │
│  │   Camera │→ │PoseDetector  │→ │PoseSuggester│             │
│  │ (OpenCV) │  │(MediaPipe 33 │  │(Rule engine)│             │
│  │          │  │  landmarks)  │  └──────┬──────┘             │
│  └──────────┘  └──────────────┘         │                     │
│       │                                 │                     │
│       ├──→ OutfitAnalyzer ──────────────┤                     │
│       │    (K-means + Claude API)        │                     │
│       │                                 ▼                     │
│       └──→ SceneAnalyzer ──→  OverlayRenderer (OpenCV)        │
│            (HSV + Claude API)    │                             │
│                                  ├─ Skeleton                  │
│                                  ├─ Ideal pose ghost           │
│                                  ├─ Direction arrows           │
│                                  ├─ HUD panels                │
│                                  └─ Match score bar            │
│                                        │                      │
│                                  AutoCapture                  │
│                                  (save to output/)            │
└────────────────────────────────────────────────────────────────┘
```

### Data flow per frame

```
Camera Frame
    │
    ├─► [Every frame]   PoseDetector.detect()
    │       → 33 landmarks (x,y,visibility)
    │       → posture class (standing/sitting/lying)
    │       → torso angle
    │
    ├─► [Every 30 frames] OutfitAnalyzer.analyze()
    │       → dominant_color, palette, style, formality
    │       → (uses Claude claude-opus-4-5 Vision API if key set)
    │
    ├─► [Every 30 frames] SceneAnalyzer.analyze()
    │       → scene_type, lighting, tips
    │       → (uses Claude claude-opus-4-5 Vision API if key set)
    │
    ├─► [Every 30 frames] PoseSuggester.suggest()
    │       → pose, camera_angle, face_dir, hand_place
    │       → ideal_keypoints (normalised)
    │
    ├─► [Every frame]   PoseSuggester.compute_match_score()
    │       → float 0.0–1.0
    │
    ├─► [Every frame]   AutoCapture.check_and_capture()
    │       → triggers save if score ≥ 0.80
    │
    └─► [Every frame]   OverlayRenderer.render()
            → Final displayable BGR frame
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Anthropic API key (optional but recommended)

```bash
# macOS / Linux
export ANTHROPIC_API_KEY="sk-ant-..."

# Windows
set ANTHROPIC_API_KEY=sk-ant-...
```

Without the API key the app runs in **CV-only mode** — all features still work,
outfit/scene analysis is less detailed.

### 3. Run

```bash
# Default webcam
python main.py

# External camera
python main.py --source 1

# Test with video file
python main.py --source test_video.mp4

# CV-only mode (no API calls)
python main.py --no-api
```

---

## ⌨️ Controls

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `S` | Manually save photo |
| `G` | Toggle skeleton overlay |
| `I` | Toggle ideal pose guide |
| `H` | Toggle help overlay |

---

## 📁 Project Structure

```
ai_camera_assistant/
├── main.py                   # Entry point & camera loop
├── config.py                 # All tunable settings
├── requirements.txt
├── modules/
│   ├── pose_detector.py      # MediaPipe wrapper
│   ├── outfit_analyzer.py    # Color + style analysis
│   ├── scene_analyzer.py     # Background classification
│   ├── pose_suggester.py     # Suggestion rule engine
│   ├── overlay_renderer.py   # All OpenCV drawing
│   └── auto_capture.py       # Save + countdown logic
└── output/                   # Captured photos land here
```

---

## ⚙️ Configuration (config.py)

| Setting | Default | Description |
|---|---|---|
| `POSE_MODEL_COMPLEXITY` | 1 | 0=fastest, 2=most accurate |
| `ANTHROPIC_MODEL` | `claude-opus-4-5` | Vision model |
| `AUTO_CAPTURE_THRESHOLD` | 0.80 | Match % to trigger auto-save |
| `AUTO_CAPTURE_COOLDOWN` | 5.0 s | Min gap between auto-saves |
| `COUNTDOWN_SECONDS` | 3 | Countdown before capture |
| `API_ANALYSIS_JPEG_QUALITY` | 60 | Compress before API upload |
| `API_RESIZE_MAX_DIM` | 640 px | Max API image size |

---

## 🔌 Extending with Cloud APIs

### Replace CV scene analysis with a dedicated model

```python
# In scene_analyzer.py — replace _analyze_api() body:
import anthropic

client = anthropic.Anthropic()
response = client.messages.create(
    model="claude-opus-4-5",
    max_tokens=128,
    messages=[{
        "role": "user",
        "content": [
            {"type": "image", "source": {"type": "base64",
             "media_type": "image/jpeg", "data": b64_image}},
            {"type": "text", "text": "Classify scene as JSON: {scene_type, description}"}
        ]
    }]
)
return json.loads(response.content[0].text)
```

### Add Google Vision API for outfit labels

```python
from google.cloud import vision
client = vision.ImageAnnotatorClient()
image  = vision.Image(content=image_bytes)
labels = client.label_detection(image=image).label_annotations
```

### Add AWS Rekognition

```python
import boto3
client = boto3.client("rekognition")
resp   = client.detect_labels(Image={"Bytes": image_bytes})
```

---

## 📈 Improving Accuracy

1. **Better pose matching** — Replace geometric heuristic with a trained classifier
   (e.g. fine-tune a MobileNet on pose images with labels).

2. **Outfit style** — Fine-tune CLIP on a fashion dataset (DeepFashion) for style tokens.

3. **Scene depth** — Add MiDaS depth estimation to understand foreground/background
   separation and suggest composition improvements.

4. **Face direction** — Add MediaPipe FaceMesh for precise face angle (yaw/pitch/roll).

5. **Lighting estimation** — Use HDR panorama estimation or a dedicated lighting model
   to suggest studio-light positions.

6. **Multi-person** — Enable MediaPipe multi-pose to guide group photos.

---

## 🛠 Troubleshooting

| Problem | Fix |
|---|---|
| Camera not opening | Try `--source 1` (external cam) or check permissions |
| Low FPS | Set `POSE_MODEL_COMPLEXITY = 0` in config.py |
| API timeout | Check internet/firewall; app falls back to CV mode gracefully |
| mediapipe install fails | Use Python 3.9–3.11; mediapipe has limited 3.12+ support |
| `putText` error | Always pass all 7 args: `cv2.putText(img, text, org, font, fontScale, color, thickness)` |

---

## 📄 License

MIT — free to use, modify, and distribute.

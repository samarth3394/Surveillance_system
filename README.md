# 🛡 Intelligent Defence Surveillance System

> **Academic / simulation project only — not connected to any real government or law-enforcement system.**

A real-time AI surveillance system built in Python using YOLOv8, DeepFace, OpenCV, and Flask.

---

## ✨ Features

| Feature | Technology |
|---|---|
| Live video capture | OpenCV VideoCapture |
| Weapon & vehicle detection | YOLOv8 (yolov8n.pt) |
| Face recognition | DeepFace (VGG-Face) + MTCNN |
| Loitering detection | Custom zone dwell-time tracker |
| Restricted zone violation | cv2.pointPolygonTest |
| Motion anomaly detection | Lucas-Kanade Optical Flow |
| Multi-object tracking | OpenCV CSRT + IoU re-ID |
| Threat scoring | Weighted AI scoring engine |
| Real-time alerts | Console + pygame sound + SQLite |
| Web dashboard | Flask + MJPEG streaming |
| Heatmap | Float32 accumulator + COLORMAP_JET |
| Night vision | CLAHE + Gamma correction |

---

## 📁 Project Structure

```
surveillance_system/
├── main.py                        ← Entry point
├── app.py                         ← Flask web server
├── config.json                    ← All settings
├── requirements.txt               ← pip dependencies
├── test_modules.py                ← Smoke tests (no GPU needed)
├── generate_assets.py             ← Creates static assets
├── modules/
│   ├── video_capture.py
│   ├── object_detection.py
│   ├── face_recognition_module.py
│   ├── activity_detection.py
│   ├── tracker.py
│   ├── threat_classifier.py
│   ├── alert_system.py
│   └── advanced_features.py
├── templates/
│   └── dashboard.html
├── static/
│   └── style.css
├── database/                      ← Auto-created
├── known_persons/                 ← Add face images here
├── output/heatmaps/               ← Auto-created
└── encodings.json                 ← Auto-generated
```

---

## 🚀 Quick Start

### 1 — Clone / extract the project

```bash
cd surveillance_system
```

### 2 — Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** TensorFlow or PyTorch is required as DeepFace's backend.
> Install one of them first if not already installed:
> ```bash
> pip install tensorflow        # recommended — CPU build
> # or
> pip install torch torchvision  # PyTorch alternative
> ```

### 4 — Add known faces (optional)

Drop JPEG/PNG images into `known_persons/`.
Name each file after the person, e.g. `john_smith.jpg`.
The system encodes them automatically on first run.

### 5 — Run smoke tests (no webcam needed)

```bash
python test_modules.py
```

All 14 tests should pass ✓.

### 6 — Start the system

```bash
python main.py
```

The system will:
- Open your default webcam (source `0`)
- Start a local OpenCV preview window
- Launch the dashboard at **http://localhost:5000**

Press **Q** in the OpenCV window to quit cleanly.

---

## ⚙️ Configuration

Edit `config.json` to customise everything:

| Key | Default | Description |
|---|---|---|
| `camera_source` | `0` | Webcam index or video file path |
| `fps` | `10` | Target processing frame rate |
| `detection_confidence` | `0.5` | YOLOv8 minimum confidence |
| `face_similarity_threshold` | `0.80` | Cosine similarity to count as Known |
| `loitering_timeout_seconds` | `60` | Seconds before loitering alert |
| `motion_score_threshold` | `70` | Motion score (0-100) for alert |
| `restricted_zones` | *see file* | Polygon coordinates for no-go zones |
| `flask_port` | `5000` | Dashboard HTTP port |

### Using a video file instead of a webcam

```json
"camera_source": "path/to/your/video.mp4"
```

---

## 🌡 Threat Scoring

| Signal | Points |
|---|---|
| Weapon detected | +60 |
| Unknown face | +25 |
| Restricted zone violation | +30 |
| Loitering > threshold | +15 |
| High motion anomaly | +10 |
| Vehicle in restricted zone | +5 |

| Score | Level | Colour |
|---|---|---|
| 0 – 30 | **LOW** | 🟢 Green |
| 31 – 60 | **MEDIUM** | 🟡 Yellow |
| 61 – 100 | **HIGH** | 🔴 Red |

---

## 🖥️ Dashboard

Open **http://localhost:5000** after launching `main.py`.

- **Live annotated video** with bounding boxes and threat badge
- **Stat cards**: total alerts / HIGH / MEDIUM / unknown persons
- **Alerts table**: auto-refreshes every 5 seconds, colour-coded badges
- Fully dark themed, responsive layout

---

## 🗄️ Database

Alerts are saved to `database/surveillance.db` (SQLite, auto-created).

Schema:
```sql
CREATE TABLE alerts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp    TEXT,
    threat_level TEXT,
    threat_score INTEGER,
    person_id    INTEGER,
    reasons      TEXT,
    frame_path   TEXT
);
```

Query manually:
```bash
sqlite3 database/surveillance.db "SELECT * FROM alerts ORDER BY id DESC LIMIT 10;"
```

---

## 🔧 Troubleshooting

| Problem | Solution |
|---|---|
| `Cannot open source: 0` | No webcam found — set `camera_source` to a video file path in config.json |
| DeepFace errors on startup | Install `tensorflow` before `deepface` |
| MTCNN not available | `pip install mtcnn` — face recognition degrades gracefully without it |
| No sound alerts | `pip install pygame` and ensure an audio device is present |
| Flask port conflict | Change `flask_port` in config.json |
| Low detection accuracy | Lower `detection_confidence` to 0.35 in config.json |

---

## 📦 Key Dependencies

| Package | Purpose |
|---|---|
| `ultralytics` | YOLOv8 object detection |
| `opencv-python` | Video capture, tracking, optical flow |
| `deepface` | VGG-Face embeddings |
| `mtcnn` | Fast face detection |
| `flask` | Web dashboard + MJPEG stream |
| `pygame` | Sound alerts |
| `colorama` | Coloured console output |
| `numpy` | Array maths |
| `scipy` | Cosine similarity |

---

## ⚖️ Disclaimer

This project is built for **academic, educational, and portfolio demonstration purposes only**.
It is not intended for deployment in any real surveillance, law-enforcement, or government context.
The author assumes no responsibility for misuse.

---

*Built with Python 3.x | YOLOv8 | DeepFace | OpenCV | Flask*

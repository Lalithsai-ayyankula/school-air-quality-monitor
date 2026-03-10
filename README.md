# 🏫 School Air Quality Monitor
### *Real-time Smog & Vehicle Density Detection using Computer Vision*

---

## 📌 Project Overview

This system monitors outdoor air quality near school gates using live CCTV footage or a webcam. It combines two computer-vision pipelines:

1. **Vehicle Detection** – YOLOv8 counts cars, buses, trucks, and motorcycles and estimates traffic density.
2. **Smog Detection** – Image-analysis techniques (Laplacian variance, HSV saturation, brightness, contrast) produce a smog score without requiring any external sensor.

Both signals feed a **Pollution Index** formula and are displayed on a **Streamlit dashboard** with live video, real-time charts, and an alert system.

---

## 🎯 Key Features

| Feature | Details |
|---|---|
| Vehicle detection | YOLOv8 (car / bus / truck / motorcycle) |
| Smog estimation | Visibility index, HSV, contrast, brightness |
| Pollution formula | `(vehicles × 0.6) + (smog × 0.4)` |
| Risk levels | 🟢 Low / 🟡 Moderate / 🔴 High |
| Dashboard | Live video feed + metrics + line chart |
| Alerts | Banner + screenshot save + optional beep |
| Demo mode | Works without a camera for testing |

---

## 🗂 Folder Structure

```
project/
│
├── app.py                 ← Streamlit dashboard (main entry point)
├── vehicle_detection.py   ← YOLOv8 vehicle detector class
├── smog_detection.py      ← Smog / haze analysis functions
├── utils.py               ← Shared helpers (index, alerts, overlays)
├── requirements.txt       ← Python dependencies
├── README.md              ← You are here
│
├── screenshots/           ← Auto-created; alert screenshots saved here
└── sample.mp4             ← (Optional) place a test video here
```

---

## ⚙️ Installation

### 1 · Prerequisites
- Python 3.9 or later
- pip
- (Optional) A webcam or RTSP camera

### 2 · Clone / download the project
```bash
# If using git:
git clone https://github.com/yourname/school-air-quality.git
cd school-air-quality

# Or just place all files in a folder called project/ and cd into it.
```

### 3 · Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate.bat       # Windows
```

### 4 · Install dependencies
```bash
pip install -r requirements.txt
```

> YOLOv8 weights (`yolov8n.pt`) are downloaded automatically on first run (~6 MB).

---

## ▶️ How to Run

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

### Choosing a video source (sidebar)
| Option | Description |
|---|---|
| **Webcam (0)** | Default system camera |
| **Video File** | Enter path e.g. `sample.mp4` |
| **RTSP Stream** | e.g. `rtsp://user:pass@192.168.1.10:554/stream` |
| **Demo Mode** | Synthetic frames – no camera needed |

Click **▶ Start Monitoring** to begin.

---

## 🧮 Pollution Formula

```
Pollution Index = (Vehicle Count × 0.6) + (Smog Score × 0.4)

Risk Level:
  0–30   → 🟢 Low
  31–60  → 🟡 Moderate
  61+    → 🔴 High
```

---

## 🌫 Smog Detection – How it Works

The smog score is derived from four image metrics, each sensitive to haze:

| Metric | Clear air | Smoggy air |
|---|---|---|
| Laplacian variance | High (sharp edges) | Low (blurry) |
| HSV saturation mean | High (vivid colours) | Low (washed out) |
| Brightness | Moderate | Too bright / milky |
| Pixel contrast (std) | High | Low |

A weighted combination produces a **Clarity Index (0–100)**; smog score = 100 − clarity.

---

## 📦 Sample Dataset Suggestions

| Source | URL |
|---|---|
| VIRAT Video Dataset | https://viratdata.org |
| UA-DETRAC | https://detrac-db.rit.albany.edu |
| Cityscapes (urban) | https://www.cityscapes-dataset.com |
| Foggy Cityscapes | Part of Cityscapes |
| YouTube traffic cams | Search "live traffic CCTV" |
| Kaggle traffic datasets | https://www.kaggle.com/datasets?search=traffic |

---

## 🚀 Future Improvements

1. **AQI API integration** – Pull real AQI data (OpenWeatherMap, IQAir) and blend with visual estimates.
2. **DeepLab / SegFormer** – Semantic segmentation to measure sky visibility area more precisely.
3. **Edge deployment** – Run on Raspberry Pi + Coral TPU or Jetson Nano at the school gate.
4. **Parent notification** – Send SMS/email via Twilio or SendGrid when risk is High.
5. **Historical database** – Store readings in SQLite / InfluxDB for weekly/monthly reports.
6. **Wind direction overlay** – Use weather API to show likely pollution source direction.
7. **Multiple cameras** – Support a camera grid with per-feed scoring.
8. **Night mode** – Switch to thermal/IR camera feed analysis after dark.
9. **Flask REST API** – Expose `/status` endpoint so other school systems can query air quality.
10. **Mobile app** – React Native wrapper that pulls from the Flask API.

---

## 🛠 Tech Stack

| Tool | Role |
|---|---|
| Python 3.9+ | Language |
| OpenCV | Frame capture, image analysis |
| Ultralytics YOLOv8 | Vehicle detection |
| Streamlit | Dashboard UI |
| NumPy | Numerical operations |
| Matplotlib | History chart |
| Pandas | Vehicle breakdown table |

---

## 📄 License

MIT – free for educational and non-commercial use.

---

*Built as a computer-vision prototype for monitoring school outdoor air quality.*

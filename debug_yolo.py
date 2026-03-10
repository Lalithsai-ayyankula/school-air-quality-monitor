"""
debug_yolo.py
-------------
Run this FIRST to diagnose why vehicles are not being detected.

Usage:
    python debug_yolo.py sample.mp4
    python debug_yolo.py                  (uses webcam)
"""

import sys
import cv2
import numpy as np

print("\n" + "="*60)
print("  YOLO VEHICLE DETECTION DEBUGGER")
print("="*60)

# ── Step 1: Check ultralytics ─────────────────────────────────────────────
print("\n[1/5] Checking ultralytics installation...")
try:
    from ultralytics import YOLO
    import ultralytics
    print(f"      OK  ultralytics version: {ultralytics.__version__}")
except ImportError as e:
    print(f"      FAIL  ultralytics not installed!")
    print(f"      Run:  pip install ultralytics")
    sys.exit(1)

# ── Step 2: Check OpenCV ──────────────────────────────────────────────────
print("\n[2/5] Checking OpenCV...")
print(f"      OK  OpenCV version: {cv2.__version__}")

# ── Step 3: Load model ────────────────────────────────────────────────────
print("\n[3/5] Loading YOLOv8s model (downloads if not cached)...")
try:
    model = YOLO("yolov8s.pt")
    print("      OK  Model loaded successfully")
except Exception as e:
    print(f"      FAIL  Could not load model: {e}")
    sys.exit(1)

# ── Step 4: Open video ────────────────────────────────────────────────────
print("\n[4/5] Opening video source...")
src = sys.argv[1] if len(sys.argv) > 1 else 0
cap = cv2.VideoCapture(src)

if not cap.isOpened():
    print(f"      FAIL  Cannot open: {src!r}")
    print("      Try:  python debug_yolo.py path/to/video.mp4")
    sys.exit(1)

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps          = cap.get(cv2.CAP_PROP_FPS)
width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"      OK  Opened: {src!r}")
print(f"          Resolution : {width} x {height}")
print(f"          FPS        : {fps:.1f}")
print(f"          Frames     : {total_frames}")

# ── Step 5: Run detection on 10 frames ───────────────────────────────────
print("\n[5/5] Running detection on 10 sample frames...")
print("-"*60)
print(f"{'Frame':<8} {'All Objects Found':<25} {'Vehicles Only'}")
print("-"*60)

VEHICLE_IDS = {1:"Bicycle", 2:"Car", 3:"Motorcycle", 5:"Bus", 6:"Train", 7:"Truck"}

# Jump to middle of video for better sample
if total_frames > 100:
    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 4)

found_any = False

for i in range(10):
    ret, frame = cap.read()
    if not ret:
        print(f"  Frame {i+1}: Could not read")
        continue

    # Run with very low confidence to see EVERYTHING
    results = model(frame, conf=0.10, verbose=False)[0]

    all_detections  = []
    vehicle_detections = []

    for box in results.boxes:
        cls_id   = int(box.cls[0])
        conf     = float(box.conf[0])
        cls_name = model.names[cls_id]
        all_detections.append(f"{cls_name}({conf:.0%})")
        if cls_id in VEHICLE_IDS:
            vehicle_detections.append(f"{VEHICLE_IDS[cls_id]}({conf:.0%})")
            found_any = True

    all_str     = ", ".join(all_detections[:5]) if all_detections else "NOTHING"
    vehicle_str = ", ".join(vehicle_detections) if vehicle_detections else "0"
    print(f"  {i+1:<6} {all_str:<45} {vehicle_str}")

cap.release()
print("-"*60)

# ── Summary ───────────────────────────────────────────────────────────────
print("\n" + "="*60)
if found_any:
    print("  RESULT: Vehicles ARE being detected!")
    print("  The issue may be in how app.py calls the detector.")
    print("  Make sure vehicle_detection.py is the UPDATED version.")
else:
    print("  RESULT: NO vehicles detected at conf=0.10")
    print("\n  Possible reasons:")
    print("  1. Video has no recognisable vehicles (aerial/fisheye angle)")
    print("  2. Video resolution too low")
    print("  3. YOLOv8 checkbox is OFF in Streamlit sidebar")
    print("  4. Wrong video file being used")
    print("\n  Try with a different video from pexels.com")
    print('  Search: "traffic road" and download 1080p')
print("="*60 + "\n")
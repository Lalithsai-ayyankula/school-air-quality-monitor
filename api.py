"""
api.py
------
Flask REST API backend for School Air Quality Monitor.
Updated to use VehicleCounter (sliding window cumulative counting).

Start with:
    python api.py

Endpoints:
    GET  /api/status   -> current readings
    POST /api/upload   -> upload a video file
    GET  /api/frame    -> latest annotated frame as base64 JPEG
    GET  /api/history  -> last N readings
    POST /api/start    -> start processing
    POST /api/stop     -> stop processing
"""

import os
import cv2
import time
import base64
import threading
import tempfile
import datetime
import collections

import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS

from smog_detection import compute_smog_score
from vehicle_detection import VehicleDetector
from vehicle_counter import VehicleCounter          # NEW
from utils import (
    compute_pollution_index,
    get_risk_level,
    annotate_frame_overlay,
    save_screenshot,
    should_trigger_alert,
)

# ── Flask setup ───────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

# ── Shared state ──────────────────────────────────────────────────────────────
state = {
    "running":          False,
    "vehicle_count":    0,       # vehicles visible in current frame
    "total_vehicles":   0,       # cumulative total since monitoring started
    "window_avg":       0.0,     # average vehicles over last 5 minutes
    "vehicle_score":    0.0,     # smooth pollution score from counter (0-100)
    "smog_score":       0.0,
    "smog_label":       "Clear",
    "pollution_index":  0.0,
    "risk_level":       "Low",
    "density_score":    0.0,
    "class_counts":     {},
    "frame_b64":        "",
    "fps":              0.0,
    "frame_idx":        0,
    "source":           "none",
    "alerts":           [],
    "last_updated":     "",
    "session_duration": "00:00",
    "peak_vehicles":    0,
}

history     = collections.deque(maxlen=120)
_thread     = None
_cap        = None
_tmp_path   = None
_lock       = threading.Lock()

# ── Load YOLO once at startup ─────────────────────────────────────────────────
detector = None
try:
    detector = VehicleDetector("yolov8s.pt")
    print("[API] YOLOv8s loaded OK")
except Exception as e:
    print(f"[API] WARNING: YOLOv8 not available: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Processing thread
# ─────────────────────────────────────────────────────────────────────────────
def _processing_loop(cap, source_name: str):
    """
    Reads frames, runs detection, updates shared state.
    Now uses VehicleCounter for cumulative/sliding-window vehicle tracking.
    """
    global state, history

    # One counter per monitoring session
    counter   = VehicleCounter(window_minutes=5)

    frame_idx = 0
    fps_timer = time.time()
    fps_count = 0
    fps       = 0.0

    while state["running"]:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
            if not ret:
                break

        frame_idx += 1
        fps_count += 1

        # Process every 2nd frame for performance
        if frame_idx % 2 != 0:
            continue

        # ── Vehicle detection ─────────────────────────────────────────────────
        vehicle_count = 0
        class_counts  = {}
        annotated     = frame.copy()

        if detector:
            try:
                result        = detector.detect(frame)
                annotated     = result["annotated_frame"]
                vehicle_count = result["vehicle_count"]
                class_counts  = result["class_counts"]
            except Exception as e:
                print(f"[Detection error] {e}")

        # ── Cumulative counter update ─────────────────────────────────────────
        counter_stats = counter.update(vehicle_count)
        vehicle_score    = counter_stats["pollution_score"]   # smooth 0-100
        total_vehicles   = counter_stats["total_ever"]
        window_avg       = counter_stats["window_avg"]
        session_duration = counter_stats["session_duration"]
        peak_vehicles    = counter_stats["peak_count"]

        # ── Smog detection ────────────────────────────────────────────────────
        smog_score, smog_label = compute_smog_score(frame)

        # ── Pollution index — uses smooth vehicle_score not raw frame count ───
        pollution_index = compute_pollution_index(vehicle_score, smog_score)
        risk_level      = get_risk_level(pollution_index)

        # ── Annotate frame ────────────────────────────────────────────────────
        annotated = annotate_frame_overlay(
            annotated,
            vehicle_count,
            smog_score,
            smog_label,
            pollution_index,
            risk_level,
            total_vehicles=total_vehicles,
            window_avg=window_avg,
        )

        # ── Encode frame to base64 JPEG ───────────────────────────────────────
        _, buf    = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
        frame_b64 = base64.b64encode(buf).decode("utf-8")

        # ── FPS ───────────────────────────────────────────────────────────────
        now = time.time()
        if now - fps_timer >= 1.0:
            fps       = fps_count / (now - fps_timer)
            fps_timer = now
            fps_count = 0

        # ── Alerts ───────────────────────────────────────────────────────────
        alerts = list(state["alerts"])
        if should_trigger_alert(risk_level):
            save_screenshot(annotated, "high_pollution")
            msg = (f"🚨 {datetime.datetime.now().strftime('%H:%M:%S')} "
                   f"HIGH ALERT — Pollution={pollution_index:.1f}")
            alerts.insert(0, msg)
            alerts = alerts[:20]

        # ── Update shared state ───────────────────────────────────────────────
        with _lock:
            state.update({
                # Per-frame
                "vehicle_count":    vehicle_count,
                "class_counts":     class_counts,

                # Cumulative / sliding window (NEW)
                "total_vehicles":   total_vehicles,
                "window_avg":       window_avg,
                "vehicle_score":    round(vehicle_score, 1),
                "session_duration": session_duration,
                "peak_vehicles":    peak_vehicles,

                # Pollution
                "smog_score":       round(smog_score, 1),
                "smog_label":       smog_label,
                "pollution_index":  round(pollution_index, 1),
                "risk_level":       risk_level,

                # Meta
                "frame_b64":        frame_b64,
                "fps":              round(fps, 1),
                "frame_idx":        frame_idx,
                "source":           source_name,
                "alerts":           alerts,
                "last_updated":     datetime.datetime.now().strftime("%H:%M:%S"),
            })

        # ── History (for chart) ───────────────────────────────────────────────
        history.append({
            "time":           datetime.datetime.now().strftime("%H:%M:%S"),
            "pollution":      round(pollution_index, 1),
            "smog":           round(smog_score, 1),
            "vehicles_frame": vehicle_count,
            "vehicles_total": total_vehicles,
            "vehicle_score":  round(vehicle_score, 1),
        })

        time.sleep(0.03)

    state["running"] = False
    cap.release()
    print("[API] Processing stopped.")


# ─────────────────────────────────────────────────────────────────────────────
# Demo loop (no camera)
# ─────────────────────────────────────────────────────────────────────────────
def _demo_loop():
    """Synthetic frames for demo mode — also uses VehicleCounter."""
    counter   = VehicleCounter(window_minutes=5)
    t0        = time.time()
    frame_idx = 0
    fps       = 25.0

    while state["running"]:
        t = time.time() - t0

        # Synthetic frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        for y in range(480):
            val = int(80 + 100 * np.sin(t * 0.3 + y * 0.01))
            frame[y] = [val, val + 20, min(val + 40, 255)]
        haze  = int(80 + 60 * np.sin(t * 0.1))
        frame = cv2.addWeighted(frame, 0.7, np.full_like(frame, haze), 0.3, 0)
        cv2.putText(frame, "DEMO MODE", (180, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200, 200, 0), 2)

        # Simulate oscillating vehicle count
        vehicle_count = int(5 + 8 * abs(np.sin(t * 0.2)))
        class_counts  = {"Car": vehicle_count}

        # Counter update
        counter_stats    = counter.update(vehicle_count)
        vehicle_score    = counter_stats["pollution_score"]
        total_vehicles   = counter_stats["total_ever"]
        window_avg       = counter_stats["window_avg"]
        session_duration = counter_stats["session_duration"]
        peak_vehicles    = counter_stats["peak_count"]

        smog_score, smog_label = compute_smog_score(frame)
        pollution_index        = compute_pollution_index(vehicle_score, smog_score)
        risk_level             = get_risk_level(pollution_index)

        annotated = annotate_frame_overlay(
            frame.copy(), vehicle_count, smog_score, smog_label,
            pollution_index, risk_level,
            total_vehicles=total_vehicles,
            window_avg=window_avg,
        )

        _, buf    = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
        frame_b64 = base64.b64encode(buf).decode("utf-8")

        frame_idx += 1

        with _lock:
            state.update({
                "vehicle_count":    vehicle_count,
                "class_counts":     class_counts,
                "total_vehicles":   total_vehicles,
                "window_avg":       window_avg,
                "vehicle_score":    round(vehicle_score, 1),
                "session_duration": session_duration,
                "peak_vehicles":    peak_vehicles,
                "smog_score":       round(smog_score, 1),
                "smog_label":       smog_label,
                "pollution_index":  round(pollution_index, 1),
                "risk_level":       risk_level,
                "frame_b64":        frame_b64,
                "fps":              fps,
                "frame_idx":        frame_idx,
                "last_updated":     datetime.datetime.now().strftime("%H:%M:%S"),
            })

        history.append({
            "time":           datetime.datetime.now().strftime("%H:%M:%S"),
            "pollution":      round(pollution_index, 1),
            "smog":           round(smog_score, 1),
            "vehicles_frame": vehicle_count,
            "vehicles_total": total_vehicles,
            "vehicle_score":  round(vehicle_score, 1),
        })

        time.sleep(0.04)


# ─────────────────────────────────────────────────────────────────────────────
# API Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/status")
def api_status():
    with _lock:
        data = {k: v for k, v in state.items() if k != "frame_b64"}
    return jsonify(data)


@app.route("/api/frame")
def api_frame():
    with _lock:
        b64 = state["frame_b64"]
    return jsonify({"frame": b64})


@app.route("/api/history")
def api_history():
    n    = int(request.args.get("n", 60))
    data = list(history)[-n:]
    return jsonify(data)


@app.route("/api/start", methods=["POST"])
def api_start():
    global _thread, _cap, state

    if state["running"]:
        return jsonify({"ok": False, "error": "Already running"}), 400

    data   = request.get_json(silent=True) or {}
    source = data.get("source", "demo")

    if source == "demo":
        state["running"] = True
        state["source"]  = "Demo Mode"
        _thread = threading.Thread(target=_demo_loop, daemon=True)
        _thread.start()
        return jsonify({"ok": True, "source": "Demo"})

    cap = cv2.VideoCapture(0 if source == "webcam" else source)
    if not cap.isOpened():
        return jsonify({"ok": False, "error": f"Cannot open: {source}"}), 400

    state["running"] = True
    _cap    = cap
    src_name = "Webcam" if source == "webcam" else os.path.basename(source)
    _thread = threading.Thread(
        target=_processing_loop, args=(cap, src_name), daemon=True
    )
    _thread.start()
    return jsonify({"ok": True, "source": src_name})


@app.route("/api/upload", methods=["POST"])
def api_upload():
    global _thread, _cap, _tmp_path, state

    if state["running"]:
        return jsonify({"ok": False, "error": "Already running. Stop first."}), 400

    if "video" not in request.files:
        return jsonify({"ok": False, "error": "No file uploaded"}), 400

    f      = request.files["video"]
    suffix = os.path.splitext(f.filename)[1] or ".mp4"
    tmp    = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    f.save(tmp.name)
    tmp.close()
    _tmp_path = tmp.name

    cap = cv2.VideoCapture(_tmp_path)
    if not cap.isOpened():
        os.unlink(_tmp_path)
        return jsonify({"ok": False, "error": "Cannot open uploaded video"}), 400

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_val      = cap.get(cv2.CAP_PROP_FPS) or 25
    duration     = round(total_frames / fps_val, 1)

    state["running"] = True
    _cap    = cap
    _thread = threading.Thread(
        target=_processing_loop, args=(cap, f.filename), daemon=True
    )
    _thread.start()

    return jsonify({
        "ok":       True,
        "filename": f.filename,
        "frames":   total_frames,
        "duration": duration,
        "fps":      fps_val,
    })


@app.route("/api/stop", methods=["POST"])
def api_stop():
    global _tmp_path
    state["running"] = False
    time.sleep(0.3)
    if _tmp_path and os.path.exists(_tmp_path):
        try:
            os.unlink(_tmp_path)
        except Exception:
            pass
        _tmp_path = None
    return jsonify({"ok": True})


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*55)
    print("  School Air Quality Monitor — Flask API")
    print("  Running at:  http://localhost:5000")
    print("  Open:        index.html  in your browser")
    print("="*55 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
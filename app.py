"""
app.py
------
Main Streamlit dashboard for:
  "Monitoring Air Quality in Schools Using Computer Vision"

Run with:
    python -m streamlit run app.py
"""

import time
import collections
import tempfile
import os
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import datetime

from smog_detection import compute_smog_score
from vehicle_counter import VehicleCounter
from utils import (
    compute_pollution_index,
    get_risk_level,
    risk_color_hex,
    risk_emoji,
    annotate_frame_overlay,
    save_screenshot,
    play_alert_sound,
    should_trigger_alert,
    now_str,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="School Air Quality Monitor",
    page_icon="🏫",
    layout="wide",
)

st.markdown("""
<style>
    .metric-card {
        background: #1e1e2e;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        border: 1px solid #333;
    }
    .metric-value { font-size: 2rem; font-weight: 700; }
    .metric-label { font-size: 0.85rem; color: #aaa; margin-top: 4px; }
    .alert-box {
        background: #3b0000;
        border: 2px solid #dc3545;
        border-radius: 8px;
        padding: 12px 20px;
        color: #ff6b6b;
        font-size: 1.1rem;
        font-weight: 600;
        text-align: center;
    }
    .info-box {
        background: #001e3c;
        border: 1px solid #0d6efd;
        border-radius: 8px;
        padding: 10px 16px;
        color: #90caf9;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/school.png", width=60)
    st.title("⚙️ Configuration")

    source_type = st.selectbox(
        "Video Source",
        ["Upload Video", "Webcam (0)", "Video File (path)", "RTSP Stream", "Demo Mode (no camera)"],
    )

    video_path    = ""
    uploaded_file = None

    if source_type == "Upload Video":
        uploaded_file = st.file_uploader(
            "Upload a video file",
            type=["mp4", "avi", "mov", "mkv", "wmv", "flv"],
        )
        if uploaded_file is not None:
            st.success(f"✅ {uploaded_file.name} ({uploaded_file.size/1024/1024:.1f} MB)")
        else:
            st.info("📂 Please upload a video file.")

    elif source_type == "Video File (path)":
        video_path = st.text_input("Path to video file", "sample.mp4")
    elif source_type == "RTSP Stream":
        video_path = st.text_input("RTSP URL", "rtsp://user:pass@ip:port/stream")

    st.markdown("---")

    # ── YOLOv8 settings ───────────────────────────────────────────────────────
    use_yolo = st.checkbox("Enable YOLOv8 Vehicle Detection", value=True)

    yolo_model = st.selectbox(
        "YOLOv8 Model",
        ["yolov8s.pt", "yolov8n.pt", "yolov8m.pt"],
        help="s=recommended, n=fastest, m=most accurate",
    )

    conf_threshold = st.slider(
        "Detection Confidence", 0.05, 0.90, 0.15, 0.05,
        help="Lower = detect more vehicles (may include false positives)"
    )

    st.markdown("---")
    frame_skip  = st.slider("Process every N-th frame", 1, 5, 1,
                            help="1 = every frame (most accurate)")
    max_history = st.slider("Chart history (frames)", 20, 200, 60)

    st.markdown("---")
    st.markdown("### 📊 Risk Thresholds")
    st.markdown("🟢 Low → 0–30")
    st.markdown("🟡 Moderate → 31–60")
    st.markdown("🔴 High → 61+")

    st.markdown("---")
    start_btn = st.button("▶ Start Monitoring", type="primary", use_container_width=True)
    stop_btn  = st.button("⏹ Stop",             use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# Main layout
# ─────────────────────────────────────────────────────────────────────────────
st.title("🏫 School Air Quality Monitor")
st.caption("Real-time smog & vehicle density analysis · Powered by YOLOv8 + OpenCV")

col1, col2, col3, col4 = st.columns(4)
vehicle_placeholder   = col1.empty()
smog_placeholder      = col2.empty()
pollution_placeholder = col3.empty()
risk_placeholder      = col4.empty()

alert_placeholder = st.empty()

vid_col, chart_col = st.columns([3, 2])
with vid_col:
    st.subheader("📹 Live Feed")
    frame_placeholder = st.empty()

with chart_col:
    st.subheader("📈 Pollution History")
    chart_placeholder = st.empty()

st.markdown("---")
class_col, log_col = st.columns([2, 3])
with class_col:
    st.subheader("🚗 Vehicle Breakdown")
    class_placeholder = st.empty()

with log_col:
    st.subheader("📋 Event Log")
    log_placeholder = st.empty()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def render_metric(placeholder, label, value, color="#fff"):
    placeholder.markdown(
        f"""<div class="metric-card">
            <div class="metric-value" style="color:{color}">{value}</div>
            <div class="metric-label">{label}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def draw_chart(history, placeholder):
    if len(history["time"]) < 2:
        return
    fig, ax = plt.subplots(figsize=(5, 3), facecolor="#0e1117")
    ax.set_facecolor("#0e1117")
    times = list(history["time"])
    ax.plot(times, list(history["pollution"]), color="#ff4b4b", label="Pollution Index", linewidth=2)
    ax.plot(times, list(history["smog"]),      color="#ff8c00", label="Smog Score",      linewidth=1.5, linestyle="--")
    ax.plot(times, list(history["vehicles"]),  color="#00d4ff", label="Vehicle Count",   linewidth=1.5, linestyle=":")
    ax.axhline(30, color="#28a745", linewidth=0.8, linestyle=":")
    ax.axhline(60, color="#ffc107", linewidth=0.8, linestyle=":")
    ax.set_ylim(0, 105)
    ax.set_xlabel("Time", color="#aaa", fontsize=8)
    ax.set_ylabel("Score", color="#aaa", fontsize=8)
    ax.tick_params(colors="#aaa", labelsize=7)
    ax.spines[:].set_color("#333")
    ax.legend(facecolor="#1e1e2e", edgecolor="#333", labelcolor="#ddd", fontsize=7)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    fig.autofmt_xdate(rotation=30)
    plt.tight_layout()
    placeholder.pyplot(fig)
    plt.close(fig)


def make_demo_frame(t):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for y in range(480):
        val = int(80 + 100 * np.sin(t * 0.3 + y * 0.01))
        frame[y] = [val, val + 20, min(val + 40, 255)]
    haze = int(80 + 60 * np.sin(t * 0.1))
    frame = cv2.addWeighted(frame, 0.7, np.full_like(frame, haze), 0.3, 0)
    cv2.putText(frame, "DEMO MODE - No Camera",
                (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 0), 2)
    return frame


# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
if "running" not in st.session_state:
    st.session_state.running = False
if "log" not in st.session_state:
    st.session_state.log = collections.deque(maxlen=30)

if start_btn:
    st.session_state.running = True
if stop_btn:
    st.session_state.running = False

# ─────────────────────────────────────────────────────────────────────────────
# Idle state
# ─────────────────────────────────────────────────────────────────────────────
if not st.session_state.running:
    render_metric(vehicle_placeholder,   "Vehicles Detected", "--")
    render_metric(smog_placeholder,      "Smog Score",        "--")
    render_metric(pollution_placeholder, "Pollution Index",   "--")
    render_metric(risk_placeholder,      "Risk Level",        "--")
    if source_type == "Upload Video" and uploaded_file is None:
        frame_placeholder.markdown(
            '<div class="info-box">📂 Upload a video in the sidebar, then press <b>▶ Start Monitoring</b>.</div>',
            unsafe_allow_html=True,
        )
    else:
        frame_placeholder.markdown(
            '<div class="info-box">Press <b>▶ Start Monitoring</b> in the sidebar to begin.</div>',
            unsafe_allow_html=True,
        )
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Load YOLOv8  — pass conf_threshold from sidebar into the detector
# ─────────────────────────────────────────────────────────────────────────────
detector = None
if use_yolo:
    try:
        # Import here so Streamlit doesn't crash if ultralytics is missing
        from vehicle_detection import VehicleDetector, VEHICLE_CLASS_IDS

        @st.cache_resource
        def load_detector(model_name):
            return VehicleDetector(model_name)

        detector = load_detector(yolo_model)

        # Override threshold from sidebar at runtime (no restart needed)
        import vehicle_detection as _vd
        _vd.CONF_THRESHOLD = conf_threshold

        st.sidebar.success(f"✅ YOLOv8 loaded: {yolo_model}  |  conf={conf_threshold}")

    except Exception as e:
        st.sidebar.warning(f"⚠️ YOLOv8 error: {e}")
        st.sidebar.info("Running smog-only mode.")

# ─────────────────────────────────────────────────────────────────────────────
# Open video source
# ─────────────────────────────────────────────────────────────────────────────
cap           = None
tmp_file_path = None
demo_mode     = (source_type == "Demo Mode (no camera)")

if not demo_mode:
    if source_type == "Upload Video":
        if uploaded_file is None:
            st.error("❌ Please upload a video file first.")
            st.stop()
        suffix = Path(uploaded_file.name).suffix or ".mp4"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(uploaded_file.read())
        tmp.flush()
        tmp.close()
        tmp_file_path = tmp.name
        src = tmp_file_path
    elif source_type == "Webcam (0)":
        src = 0
    else:
        src = video_path

    cap = cv2.VideoCapture(src)

    if not cap.isOpened():
        st.error(f"❌ Cannot open: {src!r}  →  switching to Demo Mode.")
        demo_mode = True
        cap = None
    else:
        if source_type in ("Upload Video", "Video File (path)"):
            total_f  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps_val  = cap.get(cv2.CAP_PROP_FPS) or 25
            dur      = total_f / fps_val
            vid_w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            vid_h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            st.sidebar.markdown(
                f"**Video info**  \n"
                f"🎞 Frames: `{total_f}`  |  ⏱ `{dur:.1f}s`  \n"
                f"📐 `{vid_w}×{vid_h}`  |  FPS: `{fps_val:.1f}`"
            )

# ─────────────────────────────────────────────────────────────────────────────
# History buffers
# ─────────────────────────────────────────────────────────────────────────────
history = {
    "time":      collections.deque(maxlen=max_history),
    "pollution": collections.deque(maxlen=max_history),
    "smog":      collections.deque(maxlen=max_history),
    "vehicles":  collections.deque(maxlen=max_history),
}

# ── Vehicle counter (cumulative / sliding window) ─────────────────────────
counter = VehicleCounter(window_minutes=5)

progress_bar = st.sidebar.empty()

# ─────────────────────────────────────────────────────────────────────────────
# Main processing loop
# ─────────────────────────────────────────────────────────────────────────────
frame_idx = 0
t0        = time.time()

try:
    while st.session_state.running:
        frame_idx += 1

        # ── Read frame ────────────────────────────────────────────────────────
        if demo_mode:
            frame = make_demo_frame(time.time() - t0)
        else:
            ret, frame = cap.read()
            if not ret:
                if cap is not None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()
                if not ret:
                    st.warning("Video ended.")
                    break

        # ── Frame skip ────────────────────────────────────────────────────────
        if frame_idx % frame_skip != 0:
            continue

        # ── Progress bar for uploaded video ───────────────────────────────────
        if source_type == "Upload Video" and cap is not None:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cur   = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            if total > 0:
                progress_bar.progress(
                    min(cur / total, 1.0),
                    text=f"Frame {cur} / {total}"
                )

        # ── Vehicle detection ─────────────────────────────────────────────────
        vehicle_count = 0
        class_counts  = {}
        annotated     = frame.copy()

        if detector is not None:
            try:
                result        = detector.detect(frame)
                annotated     = result["annotated_frame"]
                vehicle_count = result["vehicle_count"]
                class_counts  = result["class_counts"]
            except Exception as e:
                st.sidebar.error(f"Detection error: {e}")

        # ── Smog detection ────────────────────────────────────────────────────
        smog_score, smog_label = compute_smog_score(frame)

        # ── Cumulative vehicle counter (sliding window) ───────────────────────
        counter_stats   = counter.update(vehicle_count)
        vehicle_score   = counter_stats["pollution_score"]   # smooth 0-100 score
        total_vehicles  = counter_stats["total_ever"]
        window_avg      = counter_stats["window_avg"]

        # ── Pollution index (uses smooth vehicle score, not raw frame count) ──
        pollution_index = compute_pollution_index(vehicle_score, smog_score)
        risk_level      = get_risk_level(pollution_index)
        risk_color      = risk_color_hex(risk_level)

        # ── History ───────────────────────────────────────────────────────────
        now_dt = datetime.datetime.now()
        history["time"].append(now_dt)
        history["pollution"].append(pollution_index)
        history["smog"].append(smog_score)
        history["vehicles"].append(vehicle_count)

        # ── Overlay HUD ───────────────────────────────────────────────────────
        annotated = annotate_frame_overlay(
            annotated, vehicle_count, smog_score, smog_label,
            pollution_index, risk_level,
            total_vehicles=total_vehicles,
            window_avg=window_avg,
        )

        # ── Alert system ──────────────────────────────────────────────────────
        if should_trigger_alert(risk_level):
            path = save_screenshot(annotated, "high_pollution")
            play_alert_sound()
            st.session_state.log.appendleft(
                f"🚨 {now_str()}  HIGH ALERT! Screenshot → {path}"
            )
        elif frame_idx % max(frame_skip * 10, 10) == 0:
            st.session_state.log.appendleft(
                f"ℹ️ {now_str()}  "
                f"Vehicles={vehicle_count}  Smog={smog_score:.1f}  "
                f"Index={pollution_index:.1f}  Risk={risk_level}"
            )

        # ── Metrics ───────────────────────────────────────────────────────────
        render_metric(vehicle_placeholder,   "🚗 Vehicles (frame/total)",
                      f"{vehicle_count} / {total_vehicles}", "#00d4ff")
        render_metric(smog_placeholder,      f"🌫 Smog ({smog_label})", f"{smog_score:.1f}", "#ff8c00")
        render_metric(pollution_placeholder, "📊 Pollution Index",      f"{pollution_index:.1f}", risk_color)
        render_metric(risk_placeholder,      "⚠️ Risk Level",
                      f"{risk_emoji(risk_level)} {risk_level}", risk_color)

        # ── Alert banner ──────────────────────────────────────────────────────
        if risk_level == "High":
            alert_placeholder.markdown(
                "🚨 <div class='alert-box'>HIGH POLLUTION ALERT! "
                "Ventilation recommended. Parents notified.</div>",
                unsafe_allow_html=True,
            )
        else:
            alert_placeholder.empty()

        # ── Video frame ───────────────────────────────────────────────────────
        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(rgb, channels="RGB", use_container_width=True)

        # ── Chart ─────────────────────────────────────────────────────────────
        draw_chart(history, chart_placeholder)

        # ── Vehicle breakdown ─────────────────────────────────────────────────
        import pandas as pd
        if class_counts:
            df = pd.DataFrame(
                list(class_counts.items()),
                columns=["Vehicle Type", "Count"]
            ).sort_values("Count", ascending=False)
            class_placeholder.dataframe(df, use_container_width=True, hide_index=True)
        else:
            class_placeholder.info("No vehicles detected in this frame.")

        # ── Event log ─────────────────────────────────────────────────────────
        log_text = "\n".join(list(st.session_state.log))
        log_placeholder.text_area("", log_text, height=200, key=f"log_{frame_idx}")

        time.sleep(0.03)

finally:
    if cap is not None:
        cap.release()
    counter.reset()
    if tmp_file_path and os.path.exists(tmp_file_path):
        try:
            os.unlink(tmp_file_path)
        except Exception:
            pass
    st.session_state.running = False
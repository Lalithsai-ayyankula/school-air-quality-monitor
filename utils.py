"""
utils.py
--------
Shared helper functions:
  - Pollution index calculation (updated to use cumulative vehicle score)
  - Risk level classification
  - Alert logic
  - Frame annotation overlay
"""

import os
import time
import datetime
import numpy as np
import cv2

# ── Weights ───────────────────────────────────────────────────────────────────
VEHICLE_WEIGHT = 0.6
SMOG_WEIGHT    = 0.4

# ── Risk thresholds ───────────────────────────────────────────────────────────
RISK_LOW      = 30
RISK_MODERATE = 60

SCREENSHOTS_DIR = "screenshots"


def compute_pollution_index(vehicle_score: float, smog_score: float) -> float:
    """
    Pollution Index = (vehicle_score × 0.6) + (smog_score × 0.4)

    vehicle_score can be:
      - Raw frame count  (old method — jumpy)
      - VehicleCounter.pollution_score  (new method — smooth & cumulative)
    """
    index = (vehicle_score * VEHICLE_WEIGHT) + (smog_score * SMOG_WEIGHT)
    return round(min(index, 100.0), 2)


def get_risk_level(pollution_index: float) -> str:
    if pollution_index <= RISK_LOW:
        return "Low"
    elif pollution_index <= RISK_MODERATE:
        return "Moderate"
    else:
        return "High"


def risk_color_hex(risk_level: str) -> str:
    return {"Low": "#28a745", "Moderate": "#ffc107", "High": "#dc3545"}.get(
        risk_level, "#6c757d"
    )


def risk_emoji(risk_level: str) -> str:
    return {"Low": "🟢", "Moderate": "🟡", "High": "🔴"}.get(risk_level, "⚪")


# ── Alert system ──────────────────────────────────────────────────────────────

def save_screenshot(frame: np.ndarray, reason: str = "high_pollution") -> str:
    os.makedirs(SCREENSHOTS_DIR, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{SCREENSHOTS_DIR}/alert_{reason}_{ts}.jpg"
    cv2.imwrite(filename, frame)
    return filename


def play_alert_sound():
    try:
        import sys
        if sys.platform == "win32":
            import winsound
            winsound.Beep(1000, 500)
        else:
            os.system("beep -f 1000 -l 500 2>/dev/null || true")
    except Exception:
        pass


_last_alert_time: float = 0.0
ALERT_COOLDOWN_SECONDS = 10


def should_trigger_alert(risk_level: str) -> bool:
    global _last_alert_time
    if risk_level != "High":
        return False
    now = time.time()
    if now - _last_alert_time >= ALERT_COOLDOWN_SECONDS:
        _last_alert_time = now
        return True
    return False


def now_str() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


# ── Frame overlay ─────────────────────────────────────────────────────────────

def annotate_frame_overlay(
    frame: np.ndarray,
    vehicle_count: int,
    smog_score: float,
    smog_label: str,
    pollution_index: float,
    risk_level: str,
    total_vehicles: int = 0,        # NEW: cumulative total
    window_avg: float = 0.0,        # NEW: sliding window average
) -> np.ndarray:
    """
    Draw HUD panel on frame. Now shows both per-frame AND cumulative counts.
    """
    h, w = frame.shape[:2]

    overlay = frame.copy()
    panel_w, panel_h = 340, 155
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    risk_bgr = {
        "Low":      (0, 200, 0),
        "Moderate": (0, 165, 255),
        "High":     (0, 0, 220),
    }.get(risk_level, (255, 255, 255))

    lines = [
        f"Vehicles (frame)  : {vehicle_count}",
        f"Vehicles (total)  : {total_vehicles}",
        f"Vehicles (5min avg): {window_avg:.1f}",
        f"Smog Score        : {smog_score:.1f}  ({smog_label})",
        f"Poll. Index       : {pollution_index:.1f}",
        f"Risk Level        : {risk_level}",
        f"Time              : {now_str()}",
    ]

    for i, line in enumerate(lines):
        color = risk_bgr if "Risk" in line else (220, 220, 220)
        cv2.putText(
            frame, line, (16, 30 + i * 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA
        )

    if risk_level == "High":
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 220), 4)

    return frame
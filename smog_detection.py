"""
smog_detection.py
-----------------
Detects smog/haze levels from a video frame using:
  1. Laplacian variance (sharpness / visibility index)
  2. HSV saturation analysis (haze lowers saturation)
  3. Brightness estimation (haze causes bright, washed-out look)
  4. Contrast reduction metric

Returns a smog score (0–100) and a human-readable label.
"""

import cv2
import numpy as np


def compute_laplacian_variance(gray: np.ndarray) -> float:
    """
    Measure image sharpness using Laplacian variance.
    Lower variance = blurrier image = more haze/smog.
    """
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    variance = laplacian.var()
    return float(variance)


def compute_saturation_mean(frame: np.ndarray) -> float:
    """
    Convert to HSV and measure average saturation.
    Smoggy air desaturates colors → lower saturation mean.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    saturation_channel = hsv[:, :, 1]
    return float(np.mean(saturation_channel))


def compute_brightness_mean(gray: np.ndarray) -> float:
    """
    Measure average brightness of the grayscale frame.
    Haze often creates a bright, washed-out appearance.
    High brightness + low sharpness is a smog signature.
    """
    return float(np.mean(gray))


def compute_contrast(gray: np.ndarray) -> float:
    """
    Estimate contrast as the standard deviation of pixel intensities.
    Lower contrast → more uniform, hazy image.
    """
    return float(np.std(gray))


def compute_smog_score(frame: np.ndarray) -> tuple[float, str]:
    """
    Combine multiple metrics into a single smog score (0–100).

    Returns:
        smog_score (float): 0 = clear, 100 = very heavy smog
        label      (str)  : 'Clear' / 'Moderate Smog' / 'Heavy Smog'
    """
    if frame is None or frame.size == 0:
        return 0.0, "Clear"

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # --- Raw metrics ---
    lap_var    = compute_laplacian_variance(gray)   # higher = clearer
    saturation = compute_saturation_mean(frame)     # higher = clearer
    brightness = compute_brightness_mean(gray)      # moderate = clearer
    contrast   = compute_contrast(gray)             # higher = clearer

    # --- Normalise each metric to a 0-100 "clarity" score ---
    # Laplacian: cap at 500 for normalisation purposes
    clarity_sharpness   = min(lap_var / 500.0, 1.0) * 100
    # Saturation: scale 0-255 → 0-100
    clarity_saturation  = (saturation / 255.0) * 100
    # Brightness penalty: ideal ~120; deviations (too bright = hazy)
    brightness_penalty  = max(0, brightness - 120) / 135.0 * 100   # 0-100
    # Contrast: cap at 80 std-dev
    clarity_contrast    = min(contrast / 80.0, 1.0) * 100

    # --- Weighted clarity index (higher = clearer) ---
    clarity_index = (
        clarity_sharpness  * 0.35 +
        clarity_saturation * 0.30 +
        clarity_contrast   * 0.25 -
        brightness_penalty * 0.10      # penalty for over-brightness
    )
    clarity_index = max(0.0, min(clarity_index, 100.0))

    # Smog score is the inverse of clarity
    smog_score = 100.0 - clarity_index

    # --- Label ---
    if smog_score < 30:
        label = "Clear"
    elif smog_score < 60:
        label = "Moderate Smog"
    else:
        label = "Heavy Smog"

    return round(smog_score, 2), label


def get_smog_color(label: str) -> tuple[int, int, int]:
    """Return a BGR color for overlaying the smog label on a frame."""
    colors = {
        "Clear":         (0, 200, 0),    # green
        "Moderate Smog": (0, 165, 255),  # orange
        "Heavy Smog":    (0, 0, 220),    # red
    }
    return colors.get(label, (255, 255, 255))

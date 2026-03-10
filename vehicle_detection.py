"""
vehicle_detection.py
--------------------
Detects vehicles in a video frame using YOLOv8 (pretrained on COCO).

Fixes applied:
  - Lower confidence threshold (0.15) for better detection
  - Frame upscaling for small/distant vehicles
  - More vehicle class IDs included
  - Larger default model (yolov8s.pt)
  - NMS (Non-Max Suppression) tuning
  - Better bounding box drawing

Detected COCO classes:
  1  -> Bicycle
  2  -> Car
  3  -> Motorcycle
  5  -> Bus
  6  -> Train
  7  -> Truck

Returns:
  - Annotated frame with bounding boxes
  - Vehicle count
  - Density score (0-100)
  - Per-class breakdown
"""

import cv2
import numpy as np

# YOLOv8 imported lazily so app can load even without ultralytics
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

# ── COCO class IDs counted as "vehicles" ─────────────────────────────────────
VEHICLE_CLASS_IDS = {
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    6: "Train",
    7: "Truck",
}

# ── Detection settings ────────────────────────────────────────────────────────
CONF_THRESHOLD  = 0.15    # Lower = more sensitive (was 0.40, now 0.15)
IOU_THRESHOLD   = 0.45    # NMS overlap threshold (lower = fewer duplicate boxes)
MAX_VEHICLES    = 30      # Used for density score normalisation
INPUT_WIDTH     = 1280    # Upscale frames smaller than this before inference

# ── Colour per vehicle type (BGR) ─────────────────────────────────────────────
CLASS_COLORS = {
    "Car":        (0,   220,  0),
    "Motorcycle": (0,   165, 255),
    "Bus":        (0,   0,   255),
    "Truck":      (128, 0,   255),
    "Bicycle":    (255, 215,  0),
    "Train":      (0,   255, 255),
}


class VehicleDetector:
    """Wraps a YOLOv8 model for robust vehicle detection."""

    def __init__(self, model_name: str = "yolov8s.pt"):
        """
        Args:
            model_name: YOLOv8 variant.
                'yolov8n.pt' -- nano  (fastest, least accurate)
                'yolov8s.pt' -- small (good balance) <- DEFAULT
                'yolov8m.pt' -- medium (slower, more accurate)
                'yolov8l.pt' -- large
                'yolov8x.pt' -- extra-large (most accurate)

        Weights are auto-downloaded from Ultralytics on first use.
        """
        if not YOLO_AVAILABLE:
            raise RuntimeError(
                "ultralytics is not installed.\n"
                "Run:  pip install ultralytics"
            )
        print(f"[VehicleDetector] Loading model: {model_name} ...")
        self.model = YOLO(model_name)
        self.model_name = model_name
        print(f"[VehicleDetector] Model ready: {model_name}")

    # ─────────────────────────────────────────────────────────────────────────
    def detect(self, frame: np.ndarray) -> dict:
        """
        Run inference on a single BGR frame.

        Pipeline:
          1. Validate frame
          2. Upscale if too small (improves detection of distant vehicles)
          3. Run YOLOv8 with tuned conf / iou thresholds
          4. Filter to vehicle-only classes
          5. Draw annotated bounding boxes on ORIGINAL frame
          6. Return results dict

        Returns:
            dict with keys:
                annotated_frame  : np.ndarray - original frame with boxes
                vehicle_count    : int
                density_score    : float (0-100)
                class_counts     : dict  e.g. {"Car": 3, "Bus": 1}
                detections       : list of dicts (label, conf, box)
        """
        if frame is None or frame.size == 0:
            return _empty_result(frame)

        original_frame = frame.copy()
        h, w = frame.shape[:2]

        # ── Step 1: Upscale small frames for better detection ─────────────────
        if w < INPUT_WIDTH:
            scale        = INPUT_WIDTH / w
            new_w        = INPUT_WIDTH
            new_h        = int(h * scale)
            frame_input  = cv2.resize(frame, (new_w, new_h),
                                      interpolation=cv2.INTER_LINEAR)
        else:
            scale        = 1.0
            frame_input  = frame

        # ── Step 2: Run YOLOv8 inference ──────────────────────────────────────
        results = self.model(
            frame_input,
            conf    = CONF_THRESHOLD,
            iou     = IOU_THRESHOLD,
            verbose = False,
        )[0]

        # ── Step 3: Parse detections ──────────────────────────────────────────
        annotated    = original_frame.copy()
        class_counts = {}
        detections   = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])

            # Skip non-vehicle classes
            if cls_id not in VEHICLE_CLASS_IDS:
                continue

            label = VEHICLE_CLASS_IDS[cls_id]
            class_counts[label] = class_counts.get(label, 0) + 1

            # ── Scale box coords back to original frame size ───────────────────
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x1 = int(x1 / scale)
            y1 = int(y1 / scale)
            x2 = int(x2 / scale)
            y2 = int(y2 / scale)

            # Clamp to frame boundaries
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))

            color = CLASS_COLORS.get(label, (200, 200, 200))

            # ── Draw bounding box ─────────────────────────────────────────────
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # ── Draw label pill ───────────────────────────────────────────────
            text           = f"{label} {conf:.0%}"
            font           = cv2.FONT_HERSHEY_SIMPLEX
            font_scale     = 0.52
            thickness      = 1
            (tw, th), _    = cv2.getTextSize(text, font, font_scale, thickness)
            pill_x1        = x1
            pill_y1        = max(y1 - th - 10, 0)
            pill_x2        = x1 + tw + 8
            pill_y2        = max(y1, th + 10)

            cv2.rectangle(annotated, (pill_x1, pill_y1),
                          (pill_x2, pill_y2), color, -1)
            cv2.putText(
                annotated, text,
                (pill_x1 + 4, pill_y2 - 4),
                font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA,
            )

            detections.append({
                "label": label,
                "conf":  conf,
                "box":   (x1, y1, x2, y2),
            })

        # ── Step 4: Compute summary stats ─────────────────────────────────────
        vehicle_count = sum(class_counts.values())
        density_score = min(vehicle_count / MAX_VEHICLES, 1.0) * 100

        # ── Step 5: Draw vehicle count badge (top-right corner) ───────────────
        badge_text = f"Vehicles: {vehicle_count}"
        (bw, bh), _ = cv2.getTextSize(
            badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        bx1 = w - bw - 20
        by1 = 10
        bx2 = w - 10
        by2 = bh + 20
        cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (30, 30, 30), -1)
        cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0, 220, 0), 1)
        cv2.putText(
            annotated, badge_text,
            (bx1 + 5, by2 - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 0), 2, cv2.LINE_AA,
        )

        return {
            "annotated_frame": annotated,
            "vehicle_count":   vehicle_count,
            "density_score":   round(density_score, 2),
            "class_counts":    class_counts,
            "detections":      detections,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _empty_result(frame):
    """Return a zero-count result dict when the frame is invalid."""
    return {
        "annotated_frame": frame,
        "vehicle_count":   0,
        "density_score":   0.0,
        "class_counts":    {},
        "detections":      [],
    }


def test_detector(video_path: str = "0", model: str = "yolov8s.pt",
                  num_frames: int = 5):
    """
    Quick CLI test -- run this file directly to verify detection works:
        python vehicle_detection.py
        python vehicle_detection.py sample.mp4
    """
    print(f"\n{'='*55}")
    print("  Vehicle Detector -- Quick Test")
    print(f"{'='*55}")
    print(f"  Model     : {model}")
    print(f"  Source    : {video_path}")
    print(f"  Conf      : {CONF_THRESHOLD}")
    print(f"  IOU       : {IOU_THRESHOLD}")
    print(f"{'='*55}\n")

    detector = VehicleDetector(model)
    src      = 0 if video_path == "0" else video_path
    cap      = cv2.VideoCapture(src)

    if not cap.isOpened():
        print(f"ERROR: Cannot open source: {video_path!r}")
        return

    for i in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            print("No more frames.")
            break

        result = detector.detect(frame)
        print(f"Frame {i+1:02d} -> "
              f"Vehicles: {result['vehicle_count']:2d}  |  "
              f"Density: {result['density_score']:5.1f}%  |  "
              f"Classes: {result['class_counts']}")

        # Show annotated frame
        cv2.imshow("Vehicle Detection Test", result["annotated_frame"])
        if cv2.waitKey(500) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\nTest complete.")


# ── Run test when executed directly ──────────────────────────────────────────
if __name__ == "__main__":
    import sys
    src = sys.argv[1] if len(sys.argv) > 1 else "0"
    test_detector(video_path=src)
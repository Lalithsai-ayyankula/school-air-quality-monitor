"""
vehicle_counter.py
------------------
Cumulative vehicle counter using a sliding time window.

Instead of counting vehicles visible PER FRAME (which jumps 0→5→0),
this module tracks:
  1. Total vehicles that have PASSED through since monitoring started
  2. Vehicles that passed in the last N minutes (sliding window)
  3. A pollution decay factor (exhaust lingers in air after cars leave)

This gives a much more realistic and stable pollution estimate.

Usage:
    counter = VehicleCounter(window_minutes=5)
    counter.update(vehicle_count_this_frame)
    pollution_vehicle_score = counter.get_pollution_score()
"""

import time
import collections


class VehicleCounter:
    """
    Tracks vehicle counts over time using a sliding window.

    Think of it like a real AQI sensor:
    - A car passes → pollution rises
    - Car leaves frame → pollution doesn't instantly drop
    - After several minutes → pollution slowly decays
    """

    def __init__(self, window_minutes: float = 5.0, decay_rate: float = 0.98):
        """
        Args:
            window_minutes: How long to remember vehicle activity (default 5 min)
            decay_rate:     How fast pollution decays per second (0.98 = slow decay)
        """
        self.window_seconds = window_minutes * 60
        self.decay_rate     = decay_rate

        # Ring buffer: stores (timestamp, vehicle_count) for each frame
        self.history = collections.deque()

        # Running totals
        self.total_vehicles_ever   = 0   # cumulative total since start
        self.peak_count            = 0   # highest single-frame count seen
        self.pollution_score       = 0.0 # smoothed pollution score (0-100)
        self.prev_frame_count      = 0

        # Timestamps
        self.start_time = time.time()
        self.last_update = time.time()

    def update(self, frame_vehicle_count: int) -> dict:
        """
        Call this every processed frame with the vehicle count from that frame.

        Args:
            frame_vehicle_count: Number of vehicles detected in current frame

        Returns:
            dict with all counter stats
        """
        now = time.time()

        # ── 1. Record this frame ──────────────────────────────────────────────
        self.history.append((now, frame_vehicle_count))

        # ── 2. Remove entries older than the window ───────────────────────────
        cutoff = now - self.window_seconds
        while self.history and self.history[0][0] < cutoff:
            self.history.popleft()

        # ── 3. Count new vehicles (compared to previous frame) ───────────────
        # A vehicle is "new" if count went up — approximates vehicles entering frame
        new_this_frame = max(0, frame_vehicle_count - self.prev_frame_count)
        self.total_vehicles_ever += new_this_frame
        self.prev_frame_count     = frame_vehicle_count

        # ── 4. Peak tracking ──────────────────────────────────────────────────
        self.peak_count = max(self.peak_count, frame_vehicle_count)

        # ── 5. Sliding window stats ───────────────────────────────────────────
        window_counts = [c for _, c in self.history]
        window_max    = max(window_counts) if window_counts else 0
        window_avg    = sum(window_counts) / len(window_counts) if window_counts else 0
        window_total  = sum(max(0, window_counts[i] - window_counts[i-1])
                           for i in range(1, len(window_counts)))

        # ── 6. Pollution score with decay ─────────────────────────────────────
        # Score rises quickly when vehicles present, decays slowly when absent
        elapsed = now - self.last_update
        self.last_update = now

        if frame_vehicle_count > 0:
            # Rush: score increases toward target based on current traffic
            target = min((window_avg / 15.0) * 100, 100)   # 15 vehicles = 100%
            self.pollution_score += (target - self.pollution_score) * 0.15
        else:
            # No vehicles visible: slow exponential decay (exhaust lingers)
            self.pollution_score *= (self.decay_rate ** elapsed)

        self.pollution_score = max(0.0, min(self.pollution_score, 100.0))

        # ── 7. Session duration ───────────────────────────────────────────────
        session_seconds = int(now - self.start_time)
        mins = session_seconds // 60
        secs = session_seconds % 60

        return {
            # Per-frame (raw)
            "frame_count":         frame_vehicle_count,

            # Cumulative
            "total_ever":          self.total_vehicles_ever,
            "peak_count":          self.peak_count,

            # Sliding window (last N minutes)
            "window_minutes":      self.window_seconds / 60,
            "window_max":          window_max,
            "window_avg":          round(window_avg, 1),
            "window_total":        window_total,

            # Pollution score (key output — use this for pollution formula)
            "pollution_score":     round(self.pollution_score, 1),

            # Session info
            "session_duration":    f"{mins:02d}:{secs:02d}",
            "frames_recorded":     len(self.history),
        }

    def get_pollution_score(self) -> float:
        """
        Returns the current vehicle-based pollution score (0-100).
        Use this instead of raw vehicle count in the pollution formula.
        """
        return round(self.pollution_score, 1)

    def reset(self):
        """Reset all counters (called when monitoring stops)."""
        self.history.clear()
        self.total_vehicles_ever = 0
        self.peak_count          = 0
        self.pollution_score     = 0.0
        self.prev_frame_count    = 0
        self.start_time          = time.time()
        self.last_update         = time.time()

    def summary(self) -> str:
        """Human-readable summary string for logs/display."""
        return (
            f"Total passed: {self.total_vehicles_ever} | "
            f"Peak: {self.peak_count} | "
            f"Window avg: {self.window_avg:.1f} | "
            f"Pollution score: {self.pollution_score:.1f}"
        )
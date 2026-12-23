"""Phase 2: Sensor scanning (>=10 Hz), filtering, ghosting/dead-cell handling, and calibration."""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

from src.config import BedConfig


@dataclass
class CalibrationResult:
    """Linear calibration from raw ADC units to relative pressure (0..1)."""
    scale: float = 0.01
    offset: float = 0.0
    r_squared: float = 1.0
    is_relative: bool = True


class SensorProcessor:
    """Processes raw 16x16 frames: de-ghosting, dead-cell interpolation, EMA, calibration."""

    def __init__(self, config: Optional[BedConfig] = None, ema_alpha: float = 0.4) -> None:
        self.cfg = config or BedConfig()
        self.ema_alpha = ema_alpha
        self._ema_frame: Optional[np.ndarray] = None
        self._baseline = np.zeros((self.cfg.rows, self.cfg.cols), dtype=np.float64)
        self.calibration = CalibrationResult()
        self.dead_cells = np.zeros((self.cfg.rows, self.cfg.cols), dtype=bool)
        self._zero_streak = 0

    def calibrate_with_known_weights(
        self, raw_sums: np.ndarray, known_weights_kg: np.ndarray
    ) -> CalibrationResult:
        """Fit linear mapping from total raw reading to relative pressure."""
        if len(raw_sums) < 2:
            raise ValueError("Need at least 2 calibration points")
        slope, intercept = np.polyfit(raw_sums, known_weights_kg, 1)
        pred = slope * raw_sums + intercept
        ss_res = float(np.sum((known_weights_kg - pred) ** 2))
        ss_tot = float(np.sum((known_weights_kg - np.mean(known_weights_kg)) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-9 else 1.0
        # Normalize to relative pressure (0..1) where 100 raw units ~ 1.0
        self.calibration = CalibrationResult(
            scale=float(max(slope, 1e-4)),
            offset=float(intercept),
            r_squared=r2,
            is_relative=True,
        )
        return self.calibration

    def update_baseline(self, empty_frame: np.ndarray) -> None:
        """Update empty-bed baseline to compensate for slow sensor drift."""
        self._baseline = 0.9 * self._baseline + 0.1 * empty_frame

    def set_dead_cells(self, mask: np.ndarray) -> None:
        self.dead_cells = mask.copy()

    def _interpolate_dead_cells(self, frame: np.ndarray) -> np.ndarray:
        if not np.any(self.dead_cells):
            return frame
        out = frame.copy()
        rows, cols = frame.shape
        for r, c in np.argwhere(self.dead_cells):
            neighbors = []
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and not self.dead_cells[nr, nc]:
                    neighbors.append(frame[nr, nc])
            out[r, c] = float(np.mean(neighbors)) if neighbors else 0.0
        return out

    def _compensate_ghosting(self, frame: np.ndarray) -> np.ndarray:
        """Reduce row/col resistive cross-talk."""
        row_min = np.percentile(frame, 10, axis=1, keepdims=True)
        col_min = np.percentile(frame, 10, axis=0, keepdims=True)
        cleaned = frame - 0.5 * (row_min + col_min)
        return np.maximum(0.0, cleaned)

    def process_frame(self, raw_frame: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Process a raw 16x16 frame. Returns (normalized_frame_0_to_1, sensor_fault)."""
        if np.all(raw_frame == 0.0):
            self._zero_streak += 1
        else:
            self._zero_streak = 0

        # 5 consecutive all-zero frames = sensor disconnect fault (even empty bed has noise)
        sensor_fault = self._zero_streak >= 5 or int(self.dead_cells.sum()) > 32

        frame = np.maximum(0.0, raw_frame - self._baseline)
        frame = self._interpolate_dead_cells(frame)
        frame = self._compensate_ghosting(frame)

        if self._ema_frame is None:
            self._ema_frame = frame.copy()
        else:
            self._ema_frame = self.ema_alpha * frame + (1.0 - self.ema_alpha) * self._ema_frame

        # Relative pressure 0..1
        norm = np.clip(self._ema_frame / 100.0, 0.0, 1.0)
        return norm, sensor_fault

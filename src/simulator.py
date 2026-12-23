"""Phase 1: Simulator for 16x16 pressure maps, 4 air cells, and fault injection."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from src.config import BedConfig, FaultType, Position


@dataclass
class PersonProfile:
    """Represents a simulated patient or weighted dummy."""
    person_id: str
    weight_kg: float = 70.0
    width_scale: float = 1.0
    height_scale: float = 1.0


@dataclass
class ActuatorState:
    """Physical state of the 4 air cells and pump/valves."""
    cell_pressures_kpa: np.ndarray = field(
        default_factory=lambda: np.full(4, 12.0, dtype=np.float64)
    )
    pump_on: bool = False
    inflate_valves: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=bool))
    deflate_valves: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=bool))
    stuck_valve_idx: Optional[int] = None


class BedSimulator:
    """Simulates body pressure distribution, air-cell physics, and faults."""

    def __init__(self, config: Optional[BedConfig] = None, seed: int = 42) -> None:
        self.cfg = config or BedConfig()
        self.rng = np.random.default_rng(seed)
        self.actuators = ActuatorState()
        self.active_faults: Dict[FaultType, bool] = {f: False for f in FaultType}
        self.dead_cell_mask = np.zeros((self.cfg.rows, self.cfg.cols), dtype=bool)
        self.drift_offset = np.zeros((self.cfg.rows, self.cfg.cols), dtype=np.float64)
        self._time_s = 0.0

    def inject_fault(self, fault: FaultType, active: bool = True) -> None:
        """Enable or clear a simulated fault."""
        self.active_faults[fault] = active
        if fault == FaultType.DEAD_CELLS and active:
            self.dead_cell_mask[:] = False
            coords = self.rng.choice(self.cfg.rows * self.cfg.cols, size=6, replace=False)
            for idx in coords:
                r, c = divmod(int(idx), self.cfg.cols)
                self.dead_cell_mask[r, c] = True
        elif fault == FaultType.STUCK_VALVE:
            self.actuators.stuck_valve_idx = 0 if active else None

    def step_actuators(self, dt_s: float) -> None:
        """Update air cell pressures based on valve states and physics."""
        if self.active_faults[FaultType.POWER_LOSS]:
            self.actuators.pump_on = False
            self.actuators.inflate_valves[:] = False
            self.actuators.deflate_valves[:] = False
            # Slow leak on power loss
            self.actuators.cell_pressures_kpa = np.maximum(
                0.0, self.actuators.cell_pressures_kpa - 0.5 * dt_s
            )
            return

        for i in range(self.cfg.num_cells):
            if self.actuators.stuck_valve_idx == i:
                # Stuck inflate valve
                self.actuators.cell_pressures_kpa[i] += 2.0 * dt_s
            elif self.actuators.pump_on and self.actuators.inflate_valves[i]:
                self.actuators.cell_pressures_kpa[i] += 2.0 * dt_s
            elif self.actuators.deflate_valves[i]:
                self.actuators.cell_pressures_kpa[i] -= 2.2 * dt_s

            # Mechanical relief valve caps pressure at 32 kPa independent of software
            self.actuators.cell_pressures_kpa[i] = float(
                np.clip(self.actuators.cell_pressures_kpa[i], 0.0, 32.0)
            )

    def _gaussian_blob(
        self, r0: float, c0: float, sr: float, sc: float, amp: float
    ) -> np.ndarray:
        rr, cc = np.mgrid[0 : self.cfg.rows, 0 : self.cfg.cols]
        return amp * np.exp(-(((rr - r0) ** 2) / (2 * sr**2) + ((cc - c0) ** 2) / (2 * sc**2)))

    def generate_pressure_map(
        self,
        position: Position,
        person: Optional[PersonProfile] = None,
        edge_shift_cols: float = 0.0,
        dt_s: float = 0.1,
    ) -> np.ndarray:
        """Generate a raw 16x16 pressure frame (arbitrary ADC-like units 0..100)."""
        self._time_s += dt_s
        self.step_actuators(dt_s)

        if self.active_faults[FaultType.SENSOR_DISCONNECT]:
            return np.zeros((self.cfg.rows, self.cfg.cols), dtype=np.float64)

        p = person or PersonProfile("default")
        w_factor = p.weight_kg / 70.0
        ws = p.width_scale
        hs = p.height_scale

        frame = np.zeros((self.cfg.rows, self.cfg.cols), dtype=np.float64)

        if position == Position.EMPTY:
            pass
        elif position == Position.SUPINE:
            frame += self._gaussian_blob(2.5, 7.5 + edge_shift_cols, 1.3 * hs, 1.4 * ws, 55 * w_factor)  # Head
            frame += self._gaussian_blob(6.5, 7.5 + edge_shift_cols, 2.0 * hs, 2.5 * ws, 70 * w_factor)  # Torso/scapulae
            frame += self._gaussian_blob(10.5, 7.5 + edge_shift_cols, 1.8 * hs, 2.2 * ws, 85 * w_factor) # Sacrum
            frame += self._gaussian_blob(14.0, 6.2 + edge_shift_cols, 1.2 * hs, 1.0 * ws, 45 * w_factor) # Left heel
            frame += self._gaussian_blob(14.0, 8.8 + edge_shift_cols, 1.2 * hs, 1.0 * ws, 45 * w_factor) # Right heel
        elif position == Position.LEFT_SIDE:
            frame += self._gaussian_blob(2.8, 6.0 + edge_shift_cols, 1.2 * hs, 1.2 * ws, 50 * w_factor)
            frame += self._gaussian_blob(6.5, 5.5 + edge_shift_cols, 2.0 * hs, 1.4 * ws, 80 * w_factor)  # Left shoulder
            frame += self._gaussian_blob(10.5, 5.8 + edge_shift_cols, 1.8 * hs, 1.5 * ws, 90 * w_factor) # Left hip
            frame += self._gaussian_blob(13.8, 6.2 + edge_shift_cols, 1.3 * hs, 1.0 * ws, 40 * w_factor)
        elif position == Position.RIGHT_SIDE:
            frame += self._gaussian_blob(2.8, 9.5 + edge_shift_cols, 1.2 * hs, 1.2 * ws, 50 * w_factor)
            frame += self._gaussian_blob(6.5, 10.0 + edge_shift_cols, 2.0 * hs, 1.4 * ws, 80 * w_factor) # Right shoulder
            frame += self._gaussian_blob(10.5, 9.7 + edge_shift_cols, 1.8 * hs, 1.5 * ws, 90 * w_factor) # Right hip
            frame += self._gaussian_blob(13.8, 9.3 + edge_shift_cols, 1.3 * hs, 1.0 * ws, 40 * w_factor)
        elif position == Position.PRONE:
            frame += self._gaussian_blob(2.5, 7.5 + edge_shift_cols, 1.2 * hs, 1.3 * ws, 45 * w_factor)
            frame += self._gaussian_blob(6.0, 7.5 + edge_shift_cols, 2.2 * hs, 2.4 * ws, 75 * w_factor)  # Chest
            frame += self._gaussian_blob(10.0, 7.5 + edge_shift_cols, 1.6 * hs, 2.0 * ws, 65 * w_factor) # Pelvis
            frame += self._gaussian_blob(13.5, 6.5 + edge_shift_cols, 1.1 * hs, 1.0 * ws, 50 * w_factor) # Knees
            frame += self._gaussian_blob(13.5, 8.5 + edge_shift_cols, 1.1 * hs, 1.0 * ws, 50 * w_factor)
        elif position == Position.SITTING:
            frame += self._gaussian_blob(10.5, 6.3 + edge_shift_cols, 1.6 * hs, 1.4 * ws, 95 * w_factor) # Left ischial
            frame += self._gaussian_blob(10.5, 8.7 + edge_shift_cols, 1.6 * hs, 1.4 * ws, 95 * w_factor) # Right ischial
            frame += self._gaussian_blob(13.2, 6.3 + edge_shift_cols, 1.2 * hs, 1.1 * ws, 55 * w_factor) # Thighs
            frame += self._gaussian_blob(13.2, 8.7 + edge_shift_cols, 1.2 * hs, 1.1 * ws, 55 * w_factor)

        # Air cell redistribution effect: higher cell pressure spreads load, lower cell pressure relieves peak
        for i, (r_sl, c_sl) in enumerate(self.cfg.cell_regions):
            cell_p = self.actuators.cell_pressures_kpa[i]
            # Baseline 12 kPa; deflating toward 6 kPa reduces peak concentration in that quadrant
            mod = np.clip(cell_p / 12.0, 0.55, 1.35)
            frame[r_sl, c_sl] *= mod

        # Ghosting / cross-talk
        if self.active_faults[FaultType.GHOSTING]:
            row_mean = frame.mean(axis=1, keepdims=True)
            col_mean = frame.mean(axis=0, keepdims=True)
            frame = frame + 0.18 * row_mean + 0.18 * col_mean

        # Drift
        if self.active_faults[FaultType.DRIFT]:
            self.drift_offset += 0.05 * dt_s
            frame = frame + self.drift_offset

        # Noise
        noise_std = 8.0 if self.active_faults[FaultType.NOISE_SPIKE] else 1.2
        frame = frame + self.rng.normal(0.0, noise_std, size=frame.shape)

        # Dead cells
        if self.active_faults[FaultType.DEAD_CELLS]:
            frame[self.dead_cell_mask] = 0.0

        return np.clip(frame, 0.0, 100.0)

"""Phase 4: Deterministic actuator controller, safety FSM, loading timers, and alerts."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional
import numpy as np

from src.config import BedConfig, FaultType, Position
from src.simulator import ActuatorState


class ControllerMode(str, Enum):
    NORMAL = "normal"
    ADJUSTING = "adjusting"
    BED_EDGE_LOCKOUT = "bed_edge_lockout"
    CAREGIVER_OVERRIDE = "caregiver_override"
    SAFE_STATE = "safe_state"


@dataclass
class AlertState:
    reposition_due: bool = False
    bed_edge_risk: bool = False
    bed_exit: bool = False
    fault_active: bool = False
    messages: List[str] = field(default_factory=list)


class DeterministicController:
    """Deterministic safety & actuator controller. ML position is advisory only."""

    def __init__(self, config: Optional[BedConfig] = None) -> None:
        self.cfg = config or BedConfig()
        self.mode = ControllerMode.NORMAL
        self.zone_load_time_s = np.zeros(self.cfg.num_cells, dtype=np.float64)
        self.pump_run_time_s = 0.0
        self.time_since_heartbeat_s = 0.0
        self.caregiver_override = False
        self._prev_position: Optional[Position] = None
        self._target_zone: Optional[int] = None
        self._pre_adjust_peak: Optional[float] = None
        self.last_verified_reduction: Optional[float] = None

    def receive_heartbeat(self) -> None:
        self.time_since_heartbeat_s = 0.0

    def set_caregiver_override(self, active: bool) -> None:
        self.caregiver_override = active
        if active:
            self.mode = ControllerMode.CAREGIVER_OVERRIDE

    def _enter_safe_state(self, actuators: ActuatorState) -> None:
        actuators.pump_on = False
        actuators.inflate_valves[:] = False
        actuators.deflate_valves[:] = False
        self.pump_run_time_s = 0.0
        self.mode = ControllerMode.SAFE_STATE

    def _detect_bed_edge_risk(self, norm_frame: np.ndarray) -> bool:
        total = float(norm_frame.sum())
        if total < 1.0:
            return False
        m = self.cfg.safety.edge_margin_cells
        edge_mask = np.zeros_like(norm_frame, dtype=bool)
        edge_mask[:m, :] = True
        edge_mask[-m:, :] = True
        edge_mask[:, :m] = True
        edge_mask[:, -m:] = True
        edge_load = float(norm_frame[edge_mask].sum())
        return (edge_load / total) >= self.cfg.safety.bed_edge_load_threshold

    def step(
        self,
        norm_frame: np.ndarray,
        actuators: ActuatorState,
        advisory_position: Position,
        sensor_fault: bool,
        dt_s: float = 0.1,
        injected_fault: FaultType = FaultType.NONE,
    ) -> AlertState:
        """Run one deterministic control cycle."""
        alerts = AlertState()
        self.time_since_heartbeat_s += dt_s

        # 1. Non-negotiable fault / safe-state checks
        heartbeat_lost = (
            self.time_since_heartbeat_s > self.cfg.safety.heartbeat_timeout_s
            or injected_fault == FaultType.LOST_HEARTBEAT
        )
        power_lost = injected_fault == FaultType.POWER_LOSS
        overpressure = bool(
            np.any(actuators.cell_pressures_kpa >= self.cfg.safety.max_cell_pressure_kpa)
        )

        if sensor_fault or heartbeat_lost or power_lost or overpressure:
            self._enter_safe_state(actuators)
            alerts.fault_active = True
            alerts.messages.append("SAFE_STATE: fault or limit triggered")
            return alerts

        # 2. Caregiver override
        if self.caregiver_override:
            actuators.pump_on = False
            actuators.inflate_valves[:] = False
            actuators.deflate_valves[:] = False
            self.mode = ControllerMode.CAREGIVER_OVERRIDE
            alerts.messages.append("Caregiver override active")
            return alerts

        # 3. Bed exit detection (advisory + load drop)
        total_load = float(norm_frame.sum())
        if self._prev_position is not None and self._prev_position != Position.EMPTY:
            if advisory_position == Position.EMPTY or total_load < 0.5:
                alerts.bed_exit = True
                alerts.messages.append("ALERT: Bed exit detected")
        self._prev_position = advisory_position

        # 4. Bed-edge risk lockout (NO automatic movement)
        if self._detect_bed_edge_risk(norm_frame):
            alerts.bed_edge_risk = True
            actuators.pump_on = False
            actuators.inflate_valves[:] = False
            actuators.deflate_valves[:] = False
            self.mode = ControllerMode.BED_EDGE_LOCKOUT
            alerts.messages.append("LOCKOUT: Bed-edge risk detected")
            return alerts

        # 5. Track continuous loading time per zone
        zone_peaks = np.array(
            [float(norm_frame[r_sl, c_sl].max()) for r_sl, c_sl in self.cfg.cell_regions]
        )
        for i in range(self.cfg.num_cells):
            if zone_peaks[i] >= self.cfg.clinician.zone_high_pressure_threshold:
                self.zone_load_time_s[i] += dt_s
            else:
                self.zone_load_time_s[i] = max(0.0, self.zone_load_time_s[i] - 2.0 * dt_s)

        max_load_t = float(self.zone_load_time_s.max())
        if max_load_t >= self.cfg.clinician.reposition_alert_s:
            alerts.reposition_due = True
            alerts.messages.append("ALERT: Repositioning due")

        # 6. Gradual pressure redistribution & verification
        if self._target_zone is not None:
            z = self._target_zone
            # Deflate target zone gradually until min pressure or target drop achieved
            if actuators.cell_pressures_kpa[z] > self.cfg.safety.min_cell_pressure_kpa + 4.0:
                actuators.pump_on = False
                actuators.inflate_valves[:] = False
                actuators.deflate_valves[:] = False
                actuators.deflate_valves[z] = True
                self.mode = ControllerMode.ADJUSTING
            else:
                actuators.deflate_valves[:] = False
                if self._pre_adjust_peak and self._pre_adjust_peak > 1e-6:
                    self.last_verified_reduction = (
                        self._pre_adjust_peak - zone_peaks[z]
                    ) / self._pre_adjust_peak
                self._target_zone = None
                self._pre_adjust_peak = None
                self.mode = ControllerMode.NORMAL
        elif alerts.reposition_due:
            z = int(np.argmax(self.zone_load_time_s))
            self._target_zone = z
            self._pre_adjust_peak = float(zone_peaks[z])
            self.mode = ControllerMode.ADJUSTING
        else:
            self.mode = ControllerMode.NORMAL

        # Enforce pump runtime limit
        if actuators.pump_on:
            self.pump_run_time_s += dt_s
            if self.pump_run_time_s >= self.cfg.safety.max_pump_run_s:
                self._enter_safe_state(actuators)
                alerts.fault_active = True
                alerts.messages.append("SAFE_STATE: Max pump runtime exceeded")
        else:
            self.pump_run_time_s = 0.0

        return alerts

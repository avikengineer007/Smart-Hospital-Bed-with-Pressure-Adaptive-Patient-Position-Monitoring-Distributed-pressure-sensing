"""Clinician-configurable parameters, safety limits, and system constants."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Tuple


class Position(str, Enum):
    SUPINE = "supine"
    LEFT_SIDE = "left_side"
    RIGHT_SIDE = "right_side"
    PRONE = "prone"
    SITTING = "sitting"
    EMPTY = "empty"


class FaultType(str, Enum):
    NONE = "none"
    DEAD_CELLS = "dead_cells"
    NOISE_SPIKE = "noise_spike"
    DRIFT = "drift"
    GHOSTING = "ghosting"
    LOST_HEARTBEAT = "lost_heartbeat"
    POWER_LOSS = "power_loss"
    STUCK_VALVE = "stuck_valve"
    SENSOR_DISCONNECT = "sensor_disconnect"


@dataclass
class SafetyConfig:
    """Deterministic safety limits (non-negotiable)."""
    max_cell_pressure_kpa: float = 30.0
    min_cell_pressure_kpa: float = 2.0
    max_pump_run_s: float = 15.0
    max_rate_of_change_kpa_per_s: float = 3.0
    heartbeat_timeout_s: float = 2.0
    edge_margin_cells: int = 2  # Outer 2 rows/cols = bed-edge risk zone
    bed_edge_load_threshold: float = 0.25  # Fraction of total load in edge zone


@dataclass
class ClinicianConfig:
    """Configurable thresholds set by clinicians."""
    reposition_alert_s: float = 30.0  # Scaled down for prototype demo (e.g. 30s; 7200s in clinic)
    zone_high_pressure_threshold: float = 0.65  # Normalized 0..1
    scan_rate_hz: float = 10.0
    target_reduction_fraction: float = 0.15  # Verify >=15% peak pressure drop
    adjustment_step_kpa: float = 2.5


@dataclass
class BedConfig:
    """Physical layout for half-scale 16x16 matrix and 4 air cells."""
    rows: int = 16
    cols: int = 16
    num_cells: int = 4
    # 4 air cells arranged as 2x2 quadrants: (row_slice, col_slice)
    cell_regions: Tuple[Tuple[slice, slice], ...] = field(
        default_factory=lambda: (
            (slice(0, 8), slice(0, 8)),    # Cell 0: Top-Left
            (slice(0, 8), slice(8, 16)),   # Cell 1: Top-Right
            (slice(8, 16), slice(0, 8)),   # Cell 2: Bottom-Left
            (slice(8, 16), slice(8, 16)),  # Cell 3: Bottom-Right
        )
    )
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    clinician: ClinicianConfig = field(default_factory=ClinicianConfig)

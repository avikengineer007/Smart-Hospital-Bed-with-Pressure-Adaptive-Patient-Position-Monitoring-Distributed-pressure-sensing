"""Tests for Phase 2: Sensor scanning, filtering, calibration, and fault detection."""

import time
import numpy as np
from src.config import FaultType, Position
from src.sensor import SensorProcessor
from src.simulator import BedSimulator, PersonProfile


def test_scan_rate_above_10hz():
    sim = BedSimulator(seed=10)
    proc = SensorProcessor()
    person = PersonProfile("p1")
    t0 = time.perf_counter()
    for _ in range(50):
        raw = sim.generate_pressure_map(Position.SUPINE, person)
        norm, fault = proc.process_frame(raw)
        assert not fault
        assert norm.shape == (16, 16)
    elapsed = time.perf_counter() - t0
    hz = 50.0 / elapsed
    assert hz >= 10.0


def test_dead_cell_interpolation_and_calibration():
    sim = BedSimulator(seed=11)
    proc = SensorProcessor()
    sim.inject_fault(FaultType.DEAD_CELLS, True)
    proc.set_dead_cells(sim.dead_cell_mask)

    raw = sim.generate_pressure_map(Position.SUPINE, PersonProfile("p1", weight_kg=80.0))
    norm, fault = proc.process_frame(raw)
    assert not fault
    # Dead cells should be interpolated (> 0 if surrounded by active cells)
    assert norm.max() > 0.2

    res = proc.calibrate_with_known_weights(
        np.array([0.0, 2000.0, 4000.0, 6000.0]),
        np.array([0.0, 25.0, 50.0, 75.0]),
    )
    assert res.r_squared > 0.99
    assert res.is_relative


def test_sensor_disconnect_fault():
    sim = BedSimulator(seed=12)
    proc = SensorProcessor()
    sim.inject_fault(FaultType.SENSOR_DISCONNECT, True)
    fault = False
    for _ in range(6):
        raw = sim.generate_pressure_map(Position.SUPINE)
        _, fault = proc.process_frame(raw)
    assert fault is True

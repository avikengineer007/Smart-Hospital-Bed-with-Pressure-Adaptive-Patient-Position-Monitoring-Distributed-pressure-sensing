"""Tests for Phase 1: Simulator for pressure maps, actuators, and faults."""

import numpy as np
from src.config import FaultType, Position
from src.simulator import BedSimulator, PersonProfile


def test_pressure_map_shapes_and_positions():
    sim = BedSimulator(seed=1)
    person = PersonProfile("p1", weight_kg=75.0)
    for pos in Position:
        frame = sim.generate_pressure_map(pos, person=person)
        assert frame.shape == (16, 16)
        assert np.all(frame >= 0.0) and np.all(frame <= 100.0)

    empty = sim.generate_pressure_map(Position.EMPTY)
    supine = sim.generate_pressure_map(Position.SUPINE, person=person)
    assert supine.mean() > empty.mean() + 5.0


def test_actuator_physics_and_relief_cap():
    sim = BedSimulator(seed=2)
    sim.actuators.pump_on = True
    sim.actuators.inflate_valves[0] = True
    for _ in range(200):
        sim.step_actuators(0.1)
    # Mechanical relief valve caps at 32.0 kPa
    assert sim.actuators.cell_pressures_kpa[0] <= 32.0
    assert sim.actuators.cell_pressures_kpa[0] > 25.0


def test_fault_injection_effects():
    sim = BedSimulator(seed=3)
    sim.inject_fault(FaultType.SENSOR_DISCONNECT, True)
    frame = sim.generate_pressure_map(Position.SUPINE)
    assert np.all(frame == 0.0)

    sim.inject_fault(FaultType.SENSOR_DISCONNECT, False)
    sim.inject_fault(FaultType.DEAD_CELLS, True)
    assert sim.dead_cell_mask.sum() == 6

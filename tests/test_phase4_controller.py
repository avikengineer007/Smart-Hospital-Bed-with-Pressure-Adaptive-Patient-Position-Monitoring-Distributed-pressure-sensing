"""Tests for Phase 4: Deterministic controller, safety rules, fault->safe-state, and pressure reduction."""

import numpy as np
from src.config import BedConfig, FaultType, Position
from src.controller import ControllerMode, DeterministicController
from src.sensor import SensorProcessor
from src.simulator import BedSimulator, PersonProfile


def test_all_injected_faults_reach_safe_state():
    cfg = BedConfig()
    for fault in (FaultType.LOST_HEARTBEAT, FaultType.POWER_LOSS):
        sim = BedSimulator(cfg, seed=20)
        ctrl = DeterministicController(cfg)
        sim.actuators.pump_on = True
        sim.actuators.inflate_valves[0] = True
        frame = np.full((16, 16), 0.3)

        alerts = ctrl.step(
            frame, sim.actuators, Position.SUPINE, sensor_fault=False, dt_s=0.1, injected_fault=fault
        )
        assert ctrl.mode == ControllerMode.SAFE_STATE
        assert not sim.actuators.pump_on
        assert not np.any(sim.actuators.inflate_valves)
        assert alerts.fault_active

    # Sensor fault
    sim = BedSimulator(cfg, seed=21)
    ctrl = DeterministicController(cfg)
    alerts = ctrl.step(
        np.zeros((16, 16)), sim.actuators, Position.EMPTY, sensor_fault=True, dt_s=0.1
    )
    assert ctrl.mode == ControllerMode.SAFE_STATE
    assert alerts.fault_active


def test_bed_edge_lockout_prevents_movement():
    cfg = BedConfig()
    sim = BedSimulator(cfg, seed=22)
    proc = SensorProcessor(cfg)
    ctrl = DeterministicController(cfg)
    person = PersonProfile("p_edge", 75.0)

    # Shift person to right edge
    raw = sim.generate_pressure_map(Position.RIGHT_SIDE, person, edge_shift_cols=4.5)
    norm, _ = proc.process_frame(raw)
    alerts = ctrl.step(norm, sim.actuators, Position.RIGHT_SIDE, sensor_fault=False, dt_s=0.1)

    assert alerts.bed_edge_risk
    assert ctrl.mode == ControllerMode.BED_EDGE_LOCKOUT
    assert not sim.actuators.pump_on
    assert not np.any(sim.actuators.inflate_valves)
    assert not np.any(sim.actuators.deflate_valves)


def test_caregiver_override_stops_actuators():
    cfg = BedConfig()
    sim = BedSimulator(cfg, seed=23)
    ctrl = DeterministicController(cfg)
    sim.actuators.pump_on = True
    ctrl.set_caregiver_override(True)
    ctrl.step(np.full((16, 16), 0.3), sim.actuators, Position.SUPINE, sensor_fault=False, dt_s=0.1)
    assert ctrl.mode == ControllerMode.CAREGIVER_OVERRIDE
    assert not sim.actuators.pump_on


def test_gradual_adjustment_verifies_pressure_reduction():
    cfg = BedConfig()
    cfg.clinician.reposition_alert_s = 1.0  # Fast trigger for test
    sim = BedSimulator(cfg, seed=24)
    proc = SensorProcessor(cfg)
    ctrl = DeterministicController(cfg)
    person = PersonProfile("p_rel", 85.0)

    for _ in range(50):
        ctrl.receive_heartbeat()
        raw = sim.generate_pressure_map(Position.SUPINE, person, dt_s=0.1)
        norm, _ = proc.process_frame(raw)
        ctrl.step(norm, sim.actuators, Position.SUPINE, sensor_fault=False, dt_s=0.1)

    assert ctrl.last_verified_reduction is not None
    assert ctrl.last_verified_reduction > 0.05

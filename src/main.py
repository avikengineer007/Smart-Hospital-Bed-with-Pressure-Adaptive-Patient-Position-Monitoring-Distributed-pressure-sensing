"""Phase 6: End-to-end integration and acceptance demo script."""

from typing import Dict
import numpy as np

from src.classifier import (
    FeaturePositionClassifier,
    POSITIONS,
    POS_TO_IDX,
    evaluate_models,
)
from src.config import BedConfig, FaultType, Position
from src.controller import ControllerMode, DeterministicController
from src.sensor import SensorProcessor
from src.simulator import BedSimulator, PersonProfile


def run_demo() -> Dict[str, object]:
    """Run full pipeline: train/test split by person, closed-loop pressure reduction, fault checks."""
    cfg = BedConfig()
    cfg.clinician.reposition_alert_s = 1.0  # Fast demo trigger

    train_people = [
        PersonProfile("p1", 55.0, 0.9, 0.95),
        PersonProfile("p2", 68.0, 1.0, 1.0),
        PersonProfile("p3", 82.0, 1.1, 1.05),
        PersonProfile("p4", 95.0, 1.15, 1.0),
    ]
    test_people = [
        PersonProfile("u1", 60.0, 0.93, 0.97),
        PersonProfile("u2", 78.0, 1.06, 1.02),
    ]

    def make_data(people, n_frames):
        sim = BedSimulator(cfg, seed=7)
        proc = SensorProcessor(cfg)
        xs, ys = [], []
        for p in people:
            for pos in POSITIONS:
                for _ in range(n_frames):
                    norm, _ = proc.process_frame(sim.generate_pressure_map(pos, p))
                    xs.append(norm)
                    ys.append(POS_TO_IDX[pos])
        return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.int64)

    tr_x, tr_y = make_data(train_people, 15)
    te_x, te_y = make_data(test_people, 10)
    feat_acc, cnn_acc = evaluate_models(tr_x, tr_y, te_x, te_y)

    clf = FeaturePositionClassifier()
    clf.fit(tr_x, tr_y)

    # Measure peak pressure reduction per position
    reductions: Dict[str, float] = {}
    demo_person = PersonProfile("demo_75kg", 75.0)
    for pos in (Position.SUPINE, Position.LEFT_SIDE, Position.RIGHT_SIDE, Position.PRONE, Position.SITTING):
        sim = BedSimulator(cfg, seed=8)
        proc = SensorProcessor(cfg)
        ctrl = DeterministicController(cfg)
        for _ in range(50):
            ctrl.receive_heartbeat()
            raw = sim.generate_pressure_map(pos, demo_person, dt_s=0.1)
            norm, fault = proc.process_frame(raw)
            adv_pos, _ = clf.predict_one(norm)
            ctrl.step(norm, sim.actuators, adv_pos, fault, dt_s=0.1)
        reductions[pos.value] = round(float(ctrl.last_verified_reduction or 0.0) * 100.0, 1)

    # Verify fault -> safe state
    fault_results = {}
    for f in (FaultType.LOST_HEARTBEAT, FaultType.POWER_LOSS):
        sim = BedSimulator(cfg, seed=9)
        ctrl = DeterministicController(cfg)
        ctrl.step(np.full((16, 16), 0.3), sim.actuators, Position.SUPINE, False, 0.1, f)
        fault_results[f.value] = ctrl.mode == ControllerMode.SAFE_STATE

    return {
        "prototype_disclaimer": "PROTOTYPE ONLY — NOT A CERTIFIED MEDICAL DEVICE",
        "feature_accuracy_unseen": round(feat_acc * 100.0, 1),
        "cnn_accuracy_unseen": round(cnn_acc * 100.0, 1),
        "peak_pressure_reduction_pct": reductions,
        "fault_safe_state_verified": fault_results,
    }


if __name__ == "__main__":
    report = run_demo()
    for k, v in report.items():
        print(f"{k}: {v}")

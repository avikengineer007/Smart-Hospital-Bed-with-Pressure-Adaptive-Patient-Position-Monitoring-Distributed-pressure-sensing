"""Tests for Phase 3: Person-split classification accuracy (>=90%) and transition latency (<=5s)."""

from typing import List, Tuple
import numpy as np

from src.classifier import (
    CNNPositionClassifier,
    FeaturePositionClassifier,
    POSITIONS,
    POS_TO_IDX,
    evaluate_models,
)
from src.config import Position
from src.sensor import SensorProcessor
from src.simulator import BedSimulator, PersonProfile


def _generate_person_dataset(
    people: List[PersonProfile], frames_per_pos: int = 12, seed: int = 100
) -> Tuple[np.ndarray, np.ndarray]:
    sim = BedSimulator(seed=seed)
    proc = SensorProcessor()
    frames, labels = [], []
    for p in people:
        for pos in POSITIONS:
            for _ in range(frames_per_pos):
                raw = sim.generate_pressure_map(pos, person=p)
                norm, _ = proc.process_frame(raw)
                frames.append(norm)
                labels.append(POS_TO_IDX[pos])
    return np.array(frames, dtype=np.float32), np.array(labels, dtype=np.int64)


def test_person_split_accuracy_above_90_percent():
    train_people = [
        PersonProfile("p1", 55.0, 0.9, 0.95),
        PersonProfile("p2", 68.0, 1.0, 1.0),
        PersonProfile("p3", 82.0, 1.1, 1.05),
        PersonProfile("p4", 95.0, 1.15, 1.0),
        PersonProfile("p5", 62.0, 0.95, 1.02),
    ]
    test_people = [
        PersonProfile("u1", 58.0, 0.92, 0.98),
        PersonProfile("u2", 78.0, 1.05, 1.02),
        PersonProfile("u3", 90.0, 1.12, 1.04),
    ]
    tr_x, tr_y = _generate_person_dataset(train_people, frames_per_pos=15, seed=1)
    te_x, te_y = _generate_person_dataset(test_people, frames_per_pos=10, seed=2)

    feat_acc, cnn_acc = evaluate_models(tr_x, tr_y, te_x, te_y)
    assert feat_acc >= 0.90, f"Feature classifier accuracy {feat_acc:.3f} < 0.90"
    assert cnn_acc >= 0.90, f"CNN classifier accuracy {cnn_acc:.3f} < 0.90"


def test_position_change_detected_within_5s():
    train_people = [PersonProfile("p1", 70.0), PersonProfile("p2", 85.0)]
    tr_x, tr_y = _generate_person_dataset(train_people, frames_per_pos=15, seed=3)
    clf = FeaturePositionClassifier()
    clf.fit(tr_x, tr_y)

    sim = BedSimulator(seed=4)
    proc = SensorProcessor()
    unseen = PersonProfile("u_trans", 74.0)

    # Settle in SUPINE
    for _ in range(10):
        norm, _ = proc.process_frame(sim.generate_pressure_map(Position.SUPINE, unseen))

    # Switch to LEFT_SIDE at 10 Hz (0.1s per frame); must detect within 50 frames (5.0s)
    detected_frame = None
    for f_idx in range(1, 51):
        norm, _ = proc.process_frame(sim.generate_pressure_map(Position.LEFT_SIDE, unseen))
        pred, _ = clf.predict_one(norm)
        if pred == Position.LEFT_SIDE:
            detected_frame = f_idx
            break

    assert detected_frame is not None, "Position change not detected within 5s"
    assert detected_frame * 0.1 <= 5.0

"""Phase 3: Position classification (Engineered Features vs Small 2D CNN) with person-level split."""

from typing import List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from src.config import Position

POSITIONS: List[Position] = [
    Position.SUPINE,
    Position.LEFT_SIDE,
    Position.RIGHT_SIDE,
    Position.PRONE,
    Position.SITTING,
    Position.EMPTY,
]
POS_TO_IDX = {p: i for i, p in enumerate(POSITIONS)}


def extract_features(frame: np.ndarray) -> np.ndarray:
    """Extract 10 interpretable spatial/pressure features from a 16x16 normalized frame."""
    total = float(frame.sum())
    peak = float(frame.max())
    active = float((frame > 0.1).sum())
    if total < 1e-3:
        return np.array([0.0, peak, active, 7.5, 7.5, 0.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float32)

    rr, cc = np.mgrid[0:16, 0:16]
    r_cop = float((rr * frame).sum() / total)
    c_cop = float((cc * frame).sum() / total)
    r_std = float(np.sqrt((((rr - r_cop) ** 2) * frame).sum() / total))
    c_std = float(np.sqrt((((cc - c_cop) ** 2) * frame).sum() / total))

    left_sum = float(frame[:, :8].sum()) + 1e-4
    right_sum = float(frame[:, 8:].sum()) + 1e-4
    top_sum = float(frame[:8, :].sum()) + 1e-4
    bot_sum = float(frame[8:, :].sum()) + 1e-4

    lr_ratio = left_sum / right_sum
    tb_ratio = top_sum / bot_sum
    aspect = r_std / (c_std + 1e-4)

    return np.array(
        [total, peak, active, r_cop, c_cop, r_std, c_std, lr_ratio, tb_ratio, aspect],
        dtype=np.float32,
    )


class FeaturePositionClassifier:
    """Baseline RandomForest classifier on engineered features."""

    def __init__(self, seed: int = 42) -> None:
        self.model = RandomForestClassifier(n_estimators=50, random_state=seed)

    def fit(self, frames: np.ndarray, labels: np.ndarray) -> None:
        feats = np.stack([extract_features(f) for f in frames])
        self.model.fit(feats, labels)

    def predict(self, frames: np.ndarray) -> np.ndarray:
        feats = np.stack([extract_features(f) for f in frames])
        return self.model.predict(feats)

    def predict_one(self, frame: np.ndarray) -> Tuple[Position, float]:
        feats = extract_features(frame)[None, :]
        probs = self.model.predict_proba(feats)[0]
        idx = int(np.argmax(probs))
        return POSITIONS[idx], float(probs[idx])


class SmallPressureCNN(nn.Module):
    """Lightweight 2D CNN for 16x16 pressure maps."""

    def __init__(self, num_classes: int = 6) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 4x4
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNNPositionClassifier:
    """Wrapper for training and evaluating SmallPressureCNN."""

    def __init__(self, epochs: int = 12, lr: float = 2e-3, seed: int = 42) -> None:
        torch.manual_seed(seed)
        self.device = torch.device("cpu")
        self.model = SmallPressureCNN(len(POSITIONS)).to(self.device)
        self.epochs = epochs
        self.lr = lr

    def fit(self, frames: np.ndarray, labels: np.ndarray) -> None:
        x = torch.tensor(frames[:, None, :, :], dtype=torch.float32)
        y = torch.tensor(labels, dtype=torch.long)
        loader = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()

        self.model.train()
        for _ in range(self.epochs):
            for bx, by in loader:
                opt.zero_grad()
                out = self.model(bx.to(self.device))
                loss = loss_fn(out, by.to(self.device))
                loss.backward()
                opt.step()

    def predict(self, frames: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            x = torch.tensor(frames[:, None, :, :], dtype=torch.float32, device=self.device)
            logits = self.model(x)
            return logits.argmax(dim=1).cpu().numpy()

    def predict_one(self, frame: np.ndarray) -> Tuple[Position, float]:
        self.model.eval()
        with torch.no_grad():
            x = torch.tensor(frame[None, None, :, :], dtype=torch.float32, device=self.device)
            probs = torch.softmax(self.model(x), dim=1)[0].cpu().numpy()
            idx = int(np.argmax(probs))
            return POSITIONS[idx], float(probs[idx])


def evaluate_models(
    train_frames: np.ndarray,
    train_labels: np.ndarray,
    test_frames: np.ndarray,
    test_labels: np.ndarray,
) -> Tuple[float, float]:
    """Train both models and return (feature_acc, cnn_acc) on unseen test people."""
    feat_clf = FeaturePositionClassifier()
    feat_clf.fit(train_frames, train_labels)
    feat_acc = float(accuracy_score(test_labels, feat_clf.predict(test_frames)))

    cnn_clf = CNNPositionClassifier()
    cnn_clf.fit(train_frames, train_labels)
    cnn_acc = float(accuracy_score(test_labels, cnn_clf.predict(test_frames)))
    return feat_acc, cnn_acc

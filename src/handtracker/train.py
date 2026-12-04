"""Train the pose classifier from recorded data (Section 7).

    .venv/bin/python -m handtracker.train            # MLP (default)
    .venv/bin/python -m handtracker.train --model knn

Reads data/static/*.csv (from the recorder), evaluates, then saves
models/gesture_classifier.joblib. The app picks it up automatically.

Evaluation note: neighbouring frames are nearly identical, so a random split
overstates accuracy. Rows are grouped into recording sessions (a gap of more
than 1 s starts a new one) and whole sessions are held out instead.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import features
from .config import Config
from .recorder import load_static

MIN_PER_LABEL = 20


def sessions(y: np.ndarray, ts: np.ndarray, gap_ms: int = 1000) -> np.ndarray:
    """Group id per row: a new group starts when the label changes or time jumps."""
    groups = np.zeros(len(y), dtype=int)
    g = 0
    for i in range(1, len(y)):
        if y[i] != y[i - 1] or abs(int(ts[i]) - int(ts[i - 1])) > gap_ms:
            g += 1
        groups[i] = g
    return groups


def build_model(kind: str) -> Any:
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "knn":
        clf = KNeighborsClassifier(n_neighbors=5, weights="distance")
    else:
        clf = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=2000, random_state=0)
    return make_pipeline(StandardScaler(), clf)


def train(data_dir: Path, out: Path, kind: str = "mlp", verbose: bool = True) -> dict:
    import joblib
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict

    X, y, ts = load_static(data_dir)
    if len(y) == 0:
        raise SystemExit(f"No data in {Path(data_dir) / 'static'}. Record some with the R key first.")

    labels, counts = np.unique(y, return_counts=True)
    if len(labels) < 2:
        raise SystemExit("Need at least 2 labels to train.")
    small = [f"{l} ({c})" for l, c in zip(labels, counts, strict=False) if c < MIN_PER_LABEL]
    if small:
        raise SystemExit(f"Need at least {MIN_PER_LABEL} samples per label; too few: {', '.join(small)}")

    groups = sessions(y, ts)
    n_groups_min = min(len(np.unique(groups[y == l])) for l in labels)
    if n_groups_min >= 2:
        cv, cv_desc = GroupKFold(n_splits=min(5, len(np.unique(groups)))), "held-out recording sessions"
        split_args = {"groups": groups}
    else:
        cv, cv_desc = StratifiedKFold(5, shuffle=True, random_state=0), "random frames (optimistic!)"
        split_args = {}

    model = build_model(kind)
    pred = cross_val_predict(model, X, y, cv=cv, **split_args)
    acc = float(np.mean(pred == y))

    if verbose:
        print(f"{len(y)} samples, {len(labels)} labels, {len(np.unique(groups))} sessions")
        print(f"cross-validated accuracy ({cv_desc}): {acc:.3f}\n")
        print(classification_report(y, pred, zero_division=0))
        print("confusion matrix (rows = true, cols = predicted):")
        cm = confusion_matrix(y, pred, labels=labels)
        width = max(len(l) for l in labels) + 1
        print(" " * width + "".join(f"{l[:6]:>7}" for l in labels))
        for l, row in zip(labels, cm, strict=False):
            print(f"{l:<{width}}" + "".join(f"{v:>7}" for v in row))
        if n_groups_min < 2:
            print("\nTip: record each label in 2+ separate sessions for an honest score.")

    model.fit(X, y)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "feature_size": features.FEATURE_VECTOR_SIZE, "kind": kind, "cv_accuracy": acc}, out
    )
    if verbose:
        print(f"\nsaved {out}")
    return {"accuracy": acc, "labels": list(labels), "path": out}


def main(argv: Sequence[str] | None = None) -> None:
    cfg = Config()
    p = argparse.ArgumentParser(description="Train the gesture pose classifier.")
    p.add_argument("--data", type=Path, default=cfg.data_dir)
    p.add_argument("--out", type=Path, default=cfg.classifier_path)
    p.add_argument("--model", choices=["mlp", "knn"], default="mlp")
    a = p.parse_args(argv)
    train(a.data, a.out, a.model)


if __name__ == "__main__":
    main(sys.argv[1:])

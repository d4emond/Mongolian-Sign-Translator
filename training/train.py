"""Train and test the fingerspelling network on Bukva. Needs PyTorch: `pip install torch`.

python training/train.py annotations.tsv JOINTS_FOLDER                    # tune: held-out TRAINING signers
python training/train.py annotations.tsv JOINTS_FOLDER --final            # train on all, test once, save
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

from handtracker.letters import CHANNELS, WEIGHTS, LetterModel, Observation, features

MIN_FRAMES = 3
VARIANTS = 32  # differently distorted copies of each training clip
EPOCHS = 60
WIDTH = 128
DROPOUT = 0.3
TARGET = 0.95  # letters above the threshold should be right this often, measured on held-out signers


def load(path: Path) -> list[Observation]:
    data = np.load(path)
    return [
        Observation(int(t), p, bool(s))
        for t, p, s in zip(data["ts"], data["points"], data["left"], strict=True)
    ]


def distort(seen: list[Observation], rng: np.random.Generator) -> list[Observation]:
    """What changes between signers and cameras, and the hand being raised and lowered around a letter."""
    n = len(seen)
    start, stop = rng.integers(0, n // 6 + 1), n - rng.integers(0, n // 6 + 1)
    seen = seen[start:stop]
    a, b, c = np.radians(rng.normal(0, [8, 12, 10]))  # around x, y, z
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    turn = rx @ ry @ rz * rng.normal(1, 0.06, 3)
    points = np.stack([o.points for o in seen]) @ turn.T
    size = np.linalg.norm(points[:, 9] - points[:, 0], axis=1).mean()
    points += rng.normal(0, 0.02 * size, points.shape)
    step = max(1.0, (seen[-1].ts - seen[0].ts) / max(len(seen) - 1, 1))
    ts = np.array([o.ts for o in seen], dtype=float)
    for end in (0, -1):
        if rng.random() < 0.7:
            k = int(rng.integers(2, 13))
            away = np.linspace(1, 0, k, endpoint=False)[:, None, None]  # 1 = lowered, 0 = at the letter
            drop = np.array([rng.normal(0, 1), rng.uniform(1, 5), 0]) * size
            curl = points[end, :1] + (points[end] - points[end, :1]) * rng.uniform(0.5, 1)
            ramp = points[end] * (1 - away) + curl * away + away * drop
            if end == 0:
                points, ts = (
                    np.concatenate([ramp, points]),
                    np.concatenate([ts[0] - step * np.arange(k, 0, -1), ts]),
                )
            else:
                points, ts = (
                    np.concatenate([points, ramp[::-1]]),
                    np.concatenate([ts, ts[-1] + step * np.arange(1, k + 1)]),
                )
    return [Observation(int(t), p, seen[0].left) for t, p in zip(ts, points, strict=True)]


def variants(job: tuple[list[Observation], int]) -> np.ndarray:
    seen, seed = job
    rng = np.random.default_rng(seed)
    return np.stack([features(seen), *(features(distort(seen, rng)) for _ in range(VARIANTS - 1))])


class Net(nn.Module):
    def __init__(self, letters: int) -> None:
        super().__init__()
        self.conv0 = nn.Conv1d(CHANNELS, WIDTH, 5, padding=2)
        self.conv1 = nn.Conv1d(WIDTH, WIDTH, 5, padding=2)
        self.conv2 = nn.Conv1d(WIDTH, WIDTH, 5, padding=2)
        self.out = nn.Linear(2 * WIDTH, letters)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        for conv in (self.conv0, self.conv1, self.conv2):
            x = self.drop(torch.relu(conv(x)))
        return self.out(self.drop(torch.cat([x.mean(2), x.amax(2)], 1)))


def fit(x: np.ndarray, y: np.ndarray, letters: int, device: str) -> tuple[Net, np.ndarray, np.ndarray]:
    """x: (clips, VARIANTS, STEPS, CHANNELS)"""
    torch.manual_seed(0)
    mean, std = x.mean((0, 1, 2)), x.std((0, 1, 2)) + 1e-3
    data = torch.tensor((x - mean) / std, device=device)
    target = torch.tensor(y, device=device)
    net = Net(letters).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.02)
    batches = -(-len(y) // 64)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=EPOCHS * batches)
    loss_of = nn.CrossEntropyLoss(label_smoothing=0.1)
    for _ in range(EPOCHS):
        for rows in torch.randperm(len(y), device=device).split(64):
            pick = torch.randint(VARIANTS, (len(rows),), device=device)
            loss = loss_of(net(data[rows, pick]), target[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
    return net.eval(), mean, std


def save(
    path: Path, net: Net, mean: np.ndarray, std: np.ndarray, labels: list[str], threshold: float
) -> None:
    weights = {k: v.detach().cpu().numpy().astype(np.float16) for k, v in net.state_dict().items()}
    np.savez_compressed(path, mean=mean, std=std, labels=np.array(labels), threshold=threshold, **weights)


def scores(model: LetterModel, clips: list[list[Observation]]) -> np.ndarray:
    """Clips where no hand was found keep a row of zeros: they count as wrong."""
    return np.stack(
        [model.predict(features(c)) if len(c) >= MIN_FRAMES else np.zeros(len(model.labels)) for c in clips]
    )


def report(name: str, p: np.ndarray, y: np.ndarray, labels: list[str], threshold: float) -> None:
    found = p.max(1) > 0
    right = (p.argmax(1) == y) & found
    top3 = (np.argsort(-p, 1)[:, :3] == y[:, None]).any(1) & found
    sure = p.max(1) >= threshold
    per_letter = {labels[i]: right[y == i].mean() for i in np.unique(y)}
    print(f"{name}: {len(y)} clips, no hand in {(~found).sum()}")
    print(
        f"  first guess right {right.mean():.1%}   in top three {top3.mean():.1%}   mean per letter "
        f"{np.mean(list(per_letter.values())):.1%}"
    )
    print(f"  above threshold {threshold:.2f}: {sure.mean():.1%} of clips, right {right[sure].mean():.1%}")
    print(
        "  weakest letters:",
        ", ".join(f"{k} {v:.0%}" for k, v in sorted(per_letter.items(), key=lambda i: i[1])[:6]),
    )
    wrong = Counter(
        (labels[a], labels[b]) for a, b in zip(y[~right & found], p.argmax(1)[~right & found], strict=True)
    )
    print("  most common mistakes:", ", ".join(f"{a}->{b} x{n}" for (a, b), n in wrong.most_common(8)))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("annotations", type=Path)
    parser.add_argument("joints", type=Path)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--out", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with args.annotations.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    labels = sorted({r["text"] for r in rows})
    clips = [load(args.joints / f"{r['attachment_id']}.npz") for r in rows]
    y = np.array([labels.index(r["text"]) for r in rows])
    official = np.array([r["train"] == "True" for r in rows])
    signers = sorted({r["user_id"] for r, t in zip(rows, official, strict=True) if t})
    held = set(random.Random(0).sample(signers, len(signers) // 6))
    tuning = np.array([r["user_id"] in held for r in rows]) & official
    assert not {r["user_id"] for r, t in zip(rows, official, strict=True) if not t} & set(signers)

    usable = np.array([len(c) >= MIN_FRAMES for c in clips])
    train = np.flatnonzero(official & usable)
    with ProcessPoolExecutor(8) as pool:
        x = np.stack(list(pool.map(variants, [(clips[i], int(i)) for i in train], chunksize=32)))

    # Tune and choose the threshold on signers the network has not seen.
    keep = ~tuning[train]
    net, mean, std = fit(x[keep], y[train][keep], len(labels), device)
    save(args.out, net, mean, std, labels, 1.0)
    rows_held = np.flatnonzero(tuning)
    p = scores(LetterModel(args.out), [clips[i] for i in rows_held])
    best, right = p.max(1), p.argmax(1) == y[rows_held]
    reached = [t for t in np.arange(0.2, 0.99, 0.01) if right[best >= t].mean() >= TARGET]
    threshold = float(reached[0]) if reached else 0.99
    report(f"held-out training signers ({len(held)} of {len(signers)})", p, y[rows_held], labels, threshold)
    if not args.final:
        args.out.unlink()
        return

    net, mean, std = fit(x, y[train], len(labels), device)
    save(args.out, net, mean, std, labels, threshold)
    test = np.flatnonzero(~official)
    report(
        "official test signers",
        scores(LetterModel(args.out), [clips[i] for i in test]),
        y[test],
        labels,
        threshold,
    )


if __name__ == "__main__":
    main()

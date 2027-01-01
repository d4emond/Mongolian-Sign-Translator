"""Videos -> hand joints: one .npz per video, so training never touches the videos again.

python training/extract.py VIDEO_FOLDER OUTPUT_FOLDER
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from handtracker.letters import HandLandmarks, landmarker_file

WORKERS = 8


def extract(video: Path, out: Path) -> None:
    target = out / f"{video.stem}.npz"
    if target.exists():
        return
    capture = cv2.VideoCapture(str(video))
    step = 1000 / (capture.get(cv2.CAP_PROP_FPS) or 30)
    landmarks = HandLandmarks(landmarker_file())
    seen, count = [], 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        scale = 720 / max(frame.shape[:2])
        if scale < 1:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        observation = landmarks.observe(frame, round(count * step))
        if observation is not None:
            seen.append(observation)
        count += 1
    landmarks.close()
    np.savez_compressed(
        target,
        ts=np.array([o.ts for o in seen]),
        points=np.array([o.points for o in seen], dtype=np.float32).reshape(-1, 21, 3),
        left=np.array([o.left for o in seen], dtype=bool),
        duration=count * step,
    )


if __name__ == "__main__":
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    landmarker_file()
    videos = sorted(source.glob("*.mp4"))
    with ProcessPoolExecutor(WORKERS) as pool:
        for i, _ in enumerate(pool.map(extract, videos, [out] * len(videos), chunksize=4), 1):
            if i % 500 == 0 or i == len(videos):
                print(f"{i}/{len(videos)}", flush=True)

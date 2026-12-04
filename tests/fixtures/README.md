# Replay fixtures

Put short webcam clips here (`*.mp4`), each with an expected result next to it (`same-name.json`).
`tests/test_replay.py` replays every clip that has a JSON file and fails if the result drifts.

```bash
.venv/bin/python -m handtracker.record_clip tests/fixtures/open_then_swipe.mp4 --seconds 8
.venv/bin/python -m handtracker.replay tests/fixtures/open_then_swipe.mp4 --save
```

Read the printed events before committing the JSON: it becomes the definition of "correct".
Clips show your hands (and maybe your face), so think before committing them to a public repo.

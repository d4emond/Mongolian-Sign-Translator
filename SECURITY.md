# Security Policy

## Supported versions

Only the latest release on `main` receives fixes.

## Reporting a vulnerability

Please **do not open a public issue**. Use GitHub's private
private security advisory form in this repository
instead. You should get a reply within 7 days.

## Trust model

Hand-tracker can drive your keyboard, mouse and shell, so keep these in mind:

- **`gestures.yaml` is trusted code.** A `shell` binding runs its `cmd` as you
  (split with `shlex`, executed without a shell, so no pipes or globs). Never load
  a bindings file you haven't read.
- **Commands start disarmed.** Events are only logged until you press `C` or pass
  `--commands`.
- **Trained models are pickles.** `models/gesture_classifier.joblib` is loaded with
  `joblib`, which can execute code. Only load models you trained yourself.
- **The studio server is local.** `handtracker studio` binds to 127.0.0.1 and rejects
  requests whose `Host` header isn't the local address (DNS rebinding) or that lack the
  random per-run token embedded in the page (other websites). Actions must be JSON POSTs.
- **Network access.** `scripts/download_model.sh` fetches the MediaPipe model from Google's
  official bucket over HTTPS. The studio downloads the mnsl.mn dictionary listing,
  `handtracker lexicon build` downloads the dictionary videos once, and the page streams
  mnsl.mn videos and Google Fonts. Speech input uses the browser's speech
  service when you press Listen. The camera feed never leaves the machine.

# Security Policy

## Supported versions

Only the latest release on `main` receives fixes.

## Reporting a vulnerability

Please **do not open a public issue**. Use GitHub's private security advisory form in this
repository instead. You should get a reply within 7 days.

## Trust model

Hand-tracker can drive your keyboard, mouse and shell, so keep these in mind:

- **`gestures.yaml` is trusted code.** A `shell` binding runs its `cmd` as you
  (split with `shlex`, executed without a shell, so no pipes or globs). Never load
  a bindings file you haven't read.
- **Commands start disarmed.** Events are only logged until you press `C` or pass
  `--commands`.
- **Saved data is plain data.** Examples and settings are JSON, and recorded gesture data is CSV or
  NumPy arrays loaded without pickle, so opening them can't run code. The weights of the
  letter reader are loaded the same way, and MediaPipe's hand model is checked against a fixed SHA-256 before it is saved.
- **The studio server is local.** `handtracker studio` binds to 127.0.0.1 and rejects
  requests whose `Host` header isn't the local address (DNS rebinding) or that lack the
  random per-run token embedded in the page (other websites). Actions must be JSON POSTs.
- **Network access.** The app contacts one site, mnsl.mn: the listing is downloaded when you ask for
  it or on the first start, and dictionary videos stream from there while you play them. Offline mode
  (`--offline` or the setting) stops both. The page loads no outside fonts, scripts or styles, and uses
  no microphone or speech service. Camera pictures never leave the computer and are never saved.

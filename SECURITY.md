# Security policy

modeloath exists to catch tampering and booby-trapped files, so a way to get tampered files past `modeloath verify`, or a known trick past `modeloath check`, is a security bug.

## Reporting a vulnerability

Report privately through GitHub: **Security → Report a vulnerability** on this repository (private vulnerability reporting). Please do not open a public issue or pull request for it.

Include:

- the modeloath version (`modeloath --version`) and the command you ran;
- a minimal directory and manifest that reproduce the problem, or a script that builds them;
- what you expected and what happened.

You can expect an acknowledgement within 7 days. Once a fix is ready, it is released and the advisory is published, crediting you unless you prefer otherwise.

## In scope

- A modified, added or removed file that `verify`, `watch` or the pytest plugin does not report.
- A manifest or ledger accepted with an invalid signature, from an untrusted key, or from an identity other than `--cert-identity`.
- Path traversal, symlink escapes or code execution while sealing, scanning or verifying.
- A pickle payload that runs code on load and is not flagged as dangerous by `modeloath check` / `scan`, using a callable on the denylist or outside the allowlist, or hidden from the scanner in any way.
- A file in a format `check` claims to inspect (archives, Office, PDF, Keras, ONNX, NumPy, disguised programs) whose documented trick it misses.
- A crafted file that crashes or hangs `check`, `scan` or `verify`, or makes them print something misleading (a forged signer, terminal escape sequences, a secret's value).

## Out of scope

The limits listed under "What modeloath does NOT protect against" in [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md), such as a compromised verifying machine or a stolen signing key, are known and documented. Ideas to narrow them are welcome as regular issues.

## Supported versions

Until 1.0, only the latest release receives fixes. From 1.0, the latest minor release of the current major version receives fixes, and when a new major version comes out, the last minor release of the previous one gets security fixes for six more months. What each release may and may not change is in the [compatibility policy](docs/COMPATIBILITY.md), including when a security fix may break it.

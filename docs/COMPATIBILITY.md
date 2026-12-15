# Compatibility policy

This policy takes effect with modeloath 1.0.0. Before 1.0, any release may change anything, and the [CHANGELOG](../CHANGELOG.md) says what changed.

modeloath follows [Semantic Versioning](https://semver.org/): MAJOR.MINOR.PATCH.

- A **patch** release (1.2.**3**) fixes bugs and adds or sharpens detections.
- A **minor** release (1.**3**.0) can add commands, flags, JSON keys, file formats and detections, and can deprecate things. Every script, pipeline and file that worked with 1.2 keeps working.
- A **major** release (**2**.0.0) is the only release that can remove or change what this page promises.

This page lists what is promised and what is not. It also lists the one exception: security.

## What stays stable within a major version

### The command line

- **Commands and flags.** Every command, subcommand and flag keeps its name and its meaning. This includes positional arguments and flag defaults. A new flag never changes what a command does when the flag is not given.
- **Exit codes:**

  | Code | Meaning |
  |---|---|
  | `0` | Success, nothing that fails the gate |
  | `1` | Integrity: files changed, or dangerous content found |
  | `2` | Authenticity: a signature is missing, invalid or untrusted, or the manifest is too old or rolled back |
  | `3` | Usage error |

  A command never moves an outcome to a code that lets more through. A result that returned `1` or `2` never comes back as `0` because of a change in the program. Changes in detection are covered below.
  `watch` with a command returns that command's own exit code. This is unchanged.
- **The `--json` output.** Each key keeps its name, its type and its meaning. New keys can be added in any release, so programs that read the JSON must ignore keys they do not know. The values of `verdict` (`do-not-use`, `look-first`, `partly-checked`, `no-known-problems`, `no-files`, and those of `compare`) and of `severity` are only added to, never renamed or removed. Notes and warnings go to stderr, so stdout stays valid JSON.
- **SARIF.** Rule ids keep their names and their meaning. The fingerprint of a finding does not change between releases of the same major version, so GitHub code scanning does not report a known finding as new after an upgrade. New rules can be added.

### Files modeloath writes and reads

Manifests, signatures, training attestations, run reports, ledgers, anchors and the exceptions file:

- **Reading old files.** Every 1.x release reads and verifies every file that an earlier 1.x release wrote, and every file that 0.x could write in a format still listed as supported (manifest schemas 1 and 2). A file sealed today still verifies with the last 1.x release.
- **New formats.** A file format that an older release cannot understand gets a new `schema` number. An older release fails on a schema it does not know (a non-zero exit code, never `0`). It never guesses, and never verifies only part of the file.
- **The exceptions file** keeps its syntax. Each line still needs a file pattern, a piece of the finding's text, an end date and a reason. A DANGER exception still needs the file's sha256.

### Python

- **The public interface** is what `modeloath.__all__` lists:
  - `guard()`, `unguard()` and `unguarded()`;
  - `ModelOathBlocked`;
  - `__version__`.

  Their parameters keep their names, order and defaults. New parameters are keyword-only and are added at the end. When the guard refuses a load, it always raises `ModelOathBlocked`, never a broader exception.
- **The pytest plugin** keeps its `--modeloath-*` options and its behavior: it does nothing until it is given a sealed directory.

### Everything around it

- **Environment variables**, each keeping its meaning:
  - `MODELOATH_KEY_PASSPHRASE`, `MODELOATH_EXCEPTIONS`;
  - `MODELOATH_GUARD`, `MODELOATH_GUARD_PICKLE`;
  - `MODELOATH_NO_CACHE`, `MODELOATH_CACHE_DIR`, `MODELOATH_CACHE_KEY`;
  - `MODELOATH_SEEN_DIR`, `MODELOATH_SEEN_KEY`;
  - `SIGSTORE_IDENTITY_TOKEN`.

  The old `MODELSEAL_KEY_PASSPHRASE` keeps working throughout 1.x.
- **The GitHub Actions** keep their inputs and outputs across 1.x: `pedroFurlaniQA/modeloath` (verify) and `pedroFurlaniQA/modeloath/scan`. Pin them to a release tag (`@v1.2.3`) or a commit; moving to a newer 1.x tag needs no change to the workflow.
- **The pre-commit hooks** keep their ids: `modeloath` and `modeloath-all`.

## What can change in any release

- **What is found.** modeloath exists to find harmful files, and attackers keep finding new ways in. Any release, including a patch, can:
  - find a problem in a file that an earlier release passed;
  - move a finding from CAREFUL to DANGER.

  This is how protection improves, not a break. It does not count as a change in the exit codes. If a pipeline needs the same answer every time, pin the exact version (`modeloath==1.2.3`) and upgrade on purpose. An accepted finding goes in the exceptions file, not under an older release.
- **Wording.** The text written for people can change at any time. This covers the layout of the normal output, the messages of findings, `--help`, and the text of errors and notes. Scripts should read `--json`, SARIF or the exit code, not the text.

  Exceptions match a piece of a finding's text, so a reworded finding can stop matching its exception. When that happens, the finding is reported again, not hidden, and `check` lists the exception as matching nothing. The release notes name every finding whose text changed.
- **The `probe` command.** It stays experimental throughout 1.x. Its flags, exit codes and JSON keys follow this policy. Its judgment does not, because it is tuned as more backdoors are studied. That includes its thresholds, its built-in questions and coding tasks, the known triggers it tries, the random words it screens, and what it reports for a given model.
- **Internal code.** Nothing is promised about:
  - any module, function or class not in `modeloath.__all__` (`modeloath.verify`, `modeloath.sarif`, and the rest);
  - names starting with `_`;
  - how `crosscheck` and `probe` talk to their container;
  - the container images.

  Importing them works today, but they can change in any release.
- **The cache.** Its location, layout and contents can change at any time. A release with new code ignores the results of an older one and checks the files again. `modeloath cache clear` is always safe.
- **Supported Python and dependency versions.** A Python version is dropped in a minor release once it reaches end of life, and the release notes say so first. pip will not install a release on a Python it does not support, so nothing breaks silently.

## Security comes first

If keeping a promise on this page would leave users exposed, a minor or patch release breaks it. For example:

- a flag or a file format that turns out to let a harmful file through;
- a default that turns out to be unsafe.

When that happens, the change makes modeloath stricter, never looser. It is listed under **Security** in the CHANGELOG, with what breaks and how to adapt, and it is in the release notes. This follows the rule the whole tool is built on: when it is not possible to tell whether something is harmful, modeloath reports it.

## How things are removed

1. **Deprecated in a minor release.** The flag, key, option or variable keeps working. Using it prints a warning to stderr, which never mixes into `--json` output. The CHANGELOG lists it under **Deprecated**, with what to use instead.
2. **Kept for at least six months and at least one more minor release.**
3. **Removed only in the next major release**, listed under **Removed**.

The same applies to the Python interface, which emits a `DeprecationWarning`.

## Supported versions

After 1.0, the latest minor release of the current major version receives fixes. When a new major version comes out, the last minor release of the previous one gets security fixes for six more months. [SECURITY.md](../SECURITY.md) has the details and how to report a problem.

## How this is enforced

[`tests/test_compatibility.py`](../tests/test_compatibility.py) compares the public surface with a recorded copy in [`tests/data/public_surface.json`](../tests/data/public_surface.json). The surface it checks:

- every command and flag;
- the exit codes;
- `modeloath.__all__` and the parameters of its functions;
- the environment variables;
- the pytest options;
- the inputs and outputs of both actions;
- the pre-commit hook ids;
- the manifest, attestation and report schemas;
- the SARIF rule ids;
- the keys of the `--json` output of `check`, `scan` and `verify`.

Removing or renaming any of these fails the test, with a pointer to this page. A new addition also fails the test until it is added to the recorded copy, so nothing becomes public by accident.

"""The public surface promised by docs/COMPATIBILITY.md, compared with a recorded copy.

A name missing from the program is a breaking change: allowed only in a new
major version. A new name must be recorded on purpose, so nothing becomes
public by accident. To record the current surface after a deliberate change:

    RECORD_PUBLIC_SURFACE=1 pytest tests/test_compatibility.py
"""

import argparse
import inspect
import json
import os
import pickle
import re
from datetime import date, timedelta
from pathlib import Path

import pytest

import modeloath
from conftest import EvilPayload
from modeloath import attest, cli, manifest, sarif, training
from modeloath.cli import EXIT_OK, main

ROOT = Path(__file__).resolve().parent.parent
RECORDED = Path(__file__).parent / "data" / "public_surface.json"
POLICY = "docs/COMPATIBILITY.md"


def _commands(parser: argparse.ArgumentParser, prefix: str = "") -> dict[str, list[str]]:
    """Every command path -> its flags and positional arguments."""
    found: dict[str, list[str]] = {}
    names: list[str] = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                found.update(_commands(sub, f"{prefix} {name}".strip()))
        elif isinstance(action, argparse._HelpAction):
            continue
        elif action.option_strings:
            names += action.option_strings
        else:
            names.append(f"<{action.dest}>")
    found[prefix or "modeloath"] = sorted(names)
    return found


def _action(rel: str) -> dict[str, list[str]]:
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))
    return {"inputs": sorted(data.get("inputs") or {}), "outputs": sorted(data.get("outputs") or {})}


def _source(pattern: str) -> list[str]:
    text = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "src" / "modeloath").glob("*.py"))
    return sorted(set(re.findall(pattern, text)))


def _json(argv: list[str], capsys) -> object:
    capsys.readouterr()
    main(argv)
    return json.loads(capsys.readouterr().out)


def _json_keys(tmp_path: Path, model_dir: Path, capsys, monkeypatch) -> dict[str, list[str]]:
    monkeypatch.delenv("MODELOATH_KEY_PASSPHRASE", raising=False)
    evil = tmp_path / "evil"
    evil.mkdir()
    (evil / "w.pkl").write_bytes(pickle.dumps(EvilPayload()))
    check = _json(["check", str(evil), "--json"], capsys)
    scan = _json(["scan", str(evil), "--json"], capsys)
    keys = tmp_path / "keys"
    assert main(["keygen", "--out-dir", str(keys)]) == EXIT_OK
    assert main(["seal", str(model_dir), "--key", str(keys / "modeloath.key")]) == EXIT_OK
    verify = _json(["verify", str(model_dir), "--pubkey", str(keys / "modeloath.pub"), "--json"], capsys)
    finding = next(iter(scan.values()))[0]
    return {"check": sorted(check), "scan finding": sorted(finding), "verify": sorted(verify)}


def surface(tmp_path: Path, model_dir: Path, capsys, monkeypatch) -> dict[str, object]:
    def parameters(fn) -> list[str]:
        return [str(p) for p in inspect.signature(fn).parameters.values()]

    hooks = (ROOT / ".pre-commit-hooks.yaml").read_text(encoding="utf-8")
    return {
        "commands": _commands(cli.build_parser()),
        "exit_codes": {name: getattr(cli, name) for name in sorted(dir(cli)) if name.startswith("EXIT_")},
        "python": {
            "__all__": sorted(modeloath.__all__),
            "guard": parameters(modeloath.guard),
            "unguard": parameters(modeloath.unguard),
            "unguarded": parameters(modeloath.unguarded),
        },
        "environment": _source(r"\"((?:MODELOATH|MODELSEAL)_[A-Z_]+|SIGSTORE_IDENTITY_TOKEN)\""),
        "pytest_options": _source(r"\"(--modeloath-[a-z-]+)\""),
        "actions": {"action.yml": _action("action.yml"), "scan/action.yml": _action("scan/action.yml")},
        "pre_commit_hooks": sorted(re.findall(r"^- id: (\S+)", hooks, re.MULTILINE)),
        "schemas": {
            "manifest written": manifest.SCHEMA_VERSION,
            "manifest read": sorted(manifest.SUPPORTED_SCHEMAS),
            "training attestation": training.SCHEMA,
            "run report": attest.REPORT_SCHEMA,
        },
        "sarif_rules": sorted(rule[0] for rule in sarif.RULES),
        "json_keys": _json_keys(tmp_path, model_dir, capsys, monkeypatch),
    }


def _flatten(value: object, path: str = "") -> set[str]:
    """Every leaf of the surface as one line, so removals and additions can be listed."""
    if isinstance(value, dict):
        return set().union(*(_flatten(v, f"{path}/{k}") for k, v in value.items())) if value else {path + "/"}
    if isinstance(value, list):
        return {f"{path}: {item}" for item in value} or {path + ": (none)"}
    return {f"{path} = {value!r}"}


def test_public_surface_is_unchanged(tmp_path, model_dir, capsys, monkeypatch):
    current = surface(tmp_path, model_dir, capsys, monkeypatch)
    if os.environ.get("RECORD_PUBLIC_SURFACE") == "1":
        RECORDED.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    recorded = json.loads(RECORDED.read_text(encoding="utf-8"))
    removed = sorted(_flatten(recorded) - _flatten(current))
    added = sorted(_flatten(current) - _flatten(recorded))
    assert not removed, (
        f"removed or changed public surface, a breaking change (see {POLICY}): deprecate it first and "
        "remove it only in a new major version:\n  " + "\n  ".join(removed)
    )
    assert not added, (
        "new public surface: if it is meant to be public, record it with "
        "RECORD_PUBLIC_SURFACE=1 pytest tests/test_compatibility.py\n  " + "\n  ".join(added)
    )


def test_the_policy_names_every_environment_variable_and_hook():
    policy = (ROOT / POLICY).read_text(encoding="utf-8")
    recorded = json.loads(RECORDED.read_text(encoding="utf-8"))
    for name in recorded["environment"] + recorded["pre_commit_hooks"]:
        assert f"`{name}`" in policy, f"{name} is public but {POLICY} does not name it"


def test_the_policy_names_every_verdict_of_check():
    policy = (ROOT / POLICY).read_text(encoding="utf-8")
    verdicts = set(re.findall(r'verdict, headline = \(?\s*"([a-z-]+)"', (ROOT / "src/modeloath/cli.py").read_text()))
    assert {"do-not-use", "look-first", "partly-checked", "no-known-problems", "no-files"} <= verdicts
    for verdict in ("do-not-use", "look-first", "partly-checked", "no-known-problems", "no-files"):
        assert f"`{verdict}`" in policy


def test_json_output_has_nothing_but_json_on_stdout(tmp_path, capsys):
    """Notes go to stderr so that --json stays parseable, as the policy promises."""
    folder = tmp_path / "m"
    folder.mkdir()
    (folder / "w.pkl").write_bytes(pickle.dumps(EvilPayload()))
    accepted = tmp_path / "accepted.txt"
    until = (date.today() + timedelta(days=30)).isoformat()
    accepted.write_text(f"nothing/* | no such finding | {until} | matches nothing on purpose\n", encoding="utf-8")
    for command in ("check", "scan"):
        main([command, str(folder), "--json", "--exceptions", str(accepted)])
        json.loads(capsys.readouterr().out)

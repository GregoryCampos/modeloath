"""`modeloath check`: one plain answer for anyone holding files they did not make."""

import json
import pickle

import pytest

from conftest import EvilPayload
from modeloath.cli import EXIT_AUTHENTICITY, EXIT_INTEGRITY, EXIT_OK, EXIT_USAGE, main

AWS_KEY = "AKIA" + "IOSFODNN7EXAMPLE"  # AWS's documented example key, built at runtime


@pytest.fixture
def keys(tmp_path, monkeypatch):
    monkeypatch.delenv("MODELOATH_KEY_PASSPHRASE", raising=False)
    out = tmp_path / "keys"
    assert main(["keygen", "--out-dir", str(out)]) == EXIT_OK
    return out / "modeloath.key", out / "modeloath.pub"


def check(capsys, *args):
    capsys.readouterr()
    code = main(["check", *map(str, args)])
    return code, capsys.readouterr().out


def check_json(capsys, *args):
    code, out = check(capsys, *args, "--json")
    return code, json.loads(out)


def test_clean_folder_without_seal(model_dir, capsys):
    code, out = check(capsys, model_dir)
    assert code == EXIT_OK
    assert "NO KNOWN PROBLEMS" in out
    assert "No seal here" in out
    assert "not an antivirus" in out


def test_dangerous_file_says_do_not_use(model_dir, capsys):
    (model_dir / "model" / "evil.pkl").write_bytes(pickle.dumps(EvilPayload()))
    code, out = check(capsys, model_dir)
    assert code == EXIT_INTEGRITY
    assert "DANGER   model/evil.pkl" in out
    assert "DO NOT USE" in out


def test_secret_is_careful_and_never_printed(model_dir, capsys):
    (model_dir / "data" / "notes.txt").write_text(f"aws = {AWS_KEY}\n")
    code, out = check(capsys, model_dir)
    assert code == EXIT_OK
    assert "CAREFUL  data/notes.txt" in out and "LOOK FIRST" in out
    assert AWS_KEY not in out and AWS_KEY[4:] not in out
    assert check(capsys, model_dir, "--strict")[0] == EXIT_INTEGRITY


def test_seal_present_but_no_trust_given(model_dir, keys, capsys):
    key, _ = keys
    main(["seal", str(model_dir), "--key", str(key)])
    code, data = check_json(capsys, model_dir)
    assert code == EXIT_OK
    assert data["seal"]["status"] == "unchecked"
    assert "NOT checked" in data["seal"]["lines"][0]


def test_verified_seal(model_dir, keys, capsys):
    key, pub = keys
    main(["seal", str(model_dir), "--key", str(key)])
    code, out = check(capsys, model_dir, "--pubkey", pub)
    assert code == EXIT_OK
    assert "SEALED" in out and "all 5 files match" in out


def test_swapped_file_breaks_the_seal(model_dir, keys, capsys):
    key, pub = keys
    main(["seal", str(model_dir), "--key", str(key)])
    (model_dir / "data" / "train.csv").write_text("text,label\nswapped,1\n")
    code, data = check_json(capsys, model_dir, "--pubkey", pub)
    assert code == EXIT_INTEGRITY
    assert data["verdict"] == "do-not-use"
    assert data["seal"]["status"] == "failed"
    assert any("train.csv" in line for line in data["seal"]["lines"])


def test_wrong_signer_is_an_authenticity_failure(model_dir, keys, tmp_path, capsys):
    key, _ = keys
    main(["seal", str(model_dir), "--key", str(key)])
    main(["keygen", "--out-dir", str(tmp_path / "other")])
    code, out = check(capsys, model_dir, "--pubkey", tmp_path / "other" / "modeloath.pub")
    assert code == EXIT_AUTHENTICITY
    assert "BROKEN" in out and "DO NOT USE" in out


def test_single_file(tmp_path, capsys):
    path = tmp_path / "report.pdf.exe"
    path.write_bytes(b"MZ" + b"\x00" * 0x3A + bytes([64, 0, 0, 0]) + b"PE\x00\x00" + b"\x00" * 64)
    code, data = check_json(capsys, path)
    assert code == EXIT_INTEGRITY
    assert list(data["danger"]) == ["report.pdf.exe"]
    assert data["seal"]["status"] == "not-applicable"


def test_output_is_plain_ascii(model_dir, capsys):
    # Windows consoles with legacy code pages cannot print fancy symbols.
    (model_dir / "model" / "evil.pkl").write_bytes(pickle.dumps(EvilPayload()))
    _, out = check(capsys, model_dir)
    assert out.isascii()


def test_the_hint_for_an_unsealed_folder_is_a_command_that_works(model_dir, monkeypatch, capsys):
    monkeypatch.delenv("MODELOATH_KEY_PASSPHRASE", raising=False)
    monkeypatch.chdir(model_dir.parent)
    _, out = check(capsys, model_dir.name)
    assert "modeloath keygen" in out
    hint = next(line.strip() for line in out.splitlines() if line.strip().startswith("modeloath seal "))
    assert main(["keygen"]) == EXIT_OK
    assert main(hint.split()[1:]) == EXIT_OK
    assert (model_dir / "modeloath.manifest.json").is_file()


def test_an_empty_folder_is_not_an_all_clear(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    code, out = check(capsys, empty)
    assert code == EXIT_USAGE
    assert "NO FILES FOUND" in out and "NO KNOWN PROBLEMS" not in out
    code, data = check_json(capsys, empty)
    assert code == EXIT_USAGE
    assert data["files"] == 0 and data["verdict"] == "no-files"

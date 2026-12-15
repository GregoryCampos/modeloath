"""CLI output: a reader that closes the pipe early, and help text."""

import subprocess
import sys

import pytest

from modeloath import cli
from modeloath.cli import EXIT_OK, main


class _ClosedPipe:
    """Stands in for stdout after the reader of a pipe has gone away."""

    def __init__(self, exc: OSError) -> None:
        self.exc = exc

    def write(self, text: str) -> int:
        raise self.exc

    def flush(self) -> None:
        raise self.exc


def test_closed_stdout_exits_quietly(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdout", _ClosedPipe(BrokenPipeError(32, "Broken pipe")))
    code = main(["keygen", "--out-dir", str(tmp_path / "keys")])
    assert code == cli._BROKEN_PIPE_EXIT
    assert code not in (0, 1, 2, 3)  # never confused with a result of the check
    assert "Traceback" not in capsys.readouterr().err


def test_closed_stdout_on_windows_einval(tmp_path, monkeypatch):
    # On Windows, writing to a pipe whose reader has gone can fail with EINVAL.
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "stdout", _ClosedPipe(OSError(22, "Invalid argument")))
    assert main(["keygen", "--out-dir", str(tmp_path / "keys")]) == cli._BROKEN_PIPE_EXIT


def test_einval_elsewhere_is_not_hidden(tmp_path, monkeypatch):
    # Off Windows, EINVAL is a real error and must not pass as a closed pipe.
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sys, "stdout", _ClosedPipe(OSError(22, "Invalid argument")))
    with pytest.raises(OSError):
        main(["keygen", "--out-dir", str(tmp_path / "keys")])


def test_other_broken_pipe_is_not_hidden(tmp_path, monkeypatch):
    # Only our own output closing counts; a broken pipe to a subprocess still fails loudly.
    def boom(args):
        raise BrokenPipeError(32, "Broken pipe")

    monkeypatch.setattr(cli, "cmd_keygen", boom)
    with pytest.raises(BrokenPipeError):
        main(["keygen", "--out-dir", str(tmp_path / "keys")])


def test_pipe_closed_by_reader(tmp_path, monkeypatch):
    # End to end, like `modeloath verify ... | head -1`: a report far larger than
    # a pipe's buffer, and a reader that stops after the first line.
    monkeypatch.delenv("MODELOATH_KEY_PASSPHRASE", raising=False)
    model = tmp_path / "model"
    model.mkdir()
    for i in range(1500):
        (model / f"file_with_a_fairly_long_name_to_fill_the_report_{i:05d}.txt").write_text("a\n")
    keys = tmp_path / "keys"
    assert main(["keygen", "--out-dir", str(keys)]) == EXIT_OK
    assert main(["seal", str(model), "--key", str(keys / "modeloath.key")]) == EXIT_OK
    for f in model.glob("*.txt"):
        f.write_text("b\n")  # every file modified: one report line each

    proc = subprocess.Popen(
        [sys.executable, "-m", "modeloath", "verify", str(model), "--pubkey", str(keys / "modeloath.pub")],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout.readline().startswith(b"verify ")
    proc.stdout.close()  # the reader goes away, as `head -1` does
    err = proc.stderr.read().decode()
    proc.stderr.close()
    assert proc.wait(timeout=120) == cli._BROKEN_PIPE_EXIT
    assert "Traceback" not in err and "BrokenPipeError" not in err


def test_keygen_help_describes_every_option():
    parser = cli.build_parser()
    sub = next(a for a in parser._actions if a.dest == "command")
    keygen = sub.choices["keygen"]
    for action in keygen._actions:
        assert action.help, f"keygen {action.option_strings} has no help text"


def test_keygen_help_names_the_files(capsys):
    with pytest.raises(SystemExit):
        main(["keygen", "--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "NAME.key" in help_text and "NAME.pub" in help_text
    assert "(default: keys)" in help_text and "(default: modeloath)" in help_text

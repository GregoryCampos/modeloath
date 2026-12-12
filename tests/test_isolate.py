"""Isolated conversion and cross-check, with the container replaced by a stand-in.

The real container is exercised in tests/test_isolate_container.py, which
runs where Docker is available (CI).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from modeloath import _worker, isolate
from modeloath.cli import main
from modeloath.convert import convert
from modeloath.errors import ConversionRefused
from modeloath.isolate import (
    IsolationError,
    compare,
    container_command,
    convert_isolated,
    crosscheck,
    safetensors_digests,
)
from test_convert import FakeTensor, Payload, StorageRef, floats, save, torch_stub  # noqa: F401 - torch_stub is a fixture


def mounts(command: list[str]) -> dict[str, str]:
    """target -> source for every bind mount of a container command."""
    found = {}
    for value in (command[i + 1] for i, arg in enumerate(command) if arg == "--mount"):
        fields = dict(part.split("=", 1) for part in value.split(",") if "=" in part)
        found[fields["target"]] = fields["source"]
    return found


class FakeContainer:
    """Stands in for `docker run`: does the worker's job in this process, or whatever a test tells it to."""

    def __init__(self, torch_report=None, tamper=None, exit_code=0, timeout=False):
        self.torch_report, self.tamper, self.exit_code, self.timeout = torch_report, tamper, exit_code, timeout
        self.commands: list[list[str]] = []

    def __call__(self, command, **kwargs):
        self.commands.append(command)
        if command[1] == "kill":
            return subprocess.CompletedProcess(command, 0, "", "")
        if self.timeout:
            raise subprocess.TimeoutExpired(command, 1)
        if self.exit_code:
            return subprocess.CompletedProcess(command, self.exit_code, "", "boom: image not found\n")
        bound = mounts(command)
        task, inside = command[-3], command[-2]
        out_dir = Path(bound["/out"])
        if task == "convert":
            _worker.main(["convert", bound[inside], str(out_dir)])
        else:
            (out_dir / "report.json").write_text(json.dumps(self.torch_report), encoding="utf-8")
        if self.tamper:
            self.tamper(out_dir)
        return subprocess.CompletedProcess(command, 0, "", "")


@pytest.fixture(autouse=True)
def runtime_present(monkeypatch):
    monkeypatch.setattr(isolate, "find_runtime", lambda preferred=None: preferred or "docker")


@pytest.fixture
def checkpoint(tmp_path, torch_stub):  # noqa: F811
    storage = StorageRef("FloatStorage", "0", floats(*range(10)))
    state = {"head": FakeTensor(storage, (2, 2)), "tail": FakeTensor(storage, (3,), offset=7), "epoch": 3}
    return save(tmp_path / "model.pt", state, torch_stub)


def leftovers() -> set[Path]:
    import tempfile

    return set(Path(tempfile.gettempdir()).glob("modeloath-out-*"))


# ------------------------------------------------------------------ the container command


def test_container_is_locked_down(tmp_path):
    source = tmp_path / "evil name; rm -rf.PT"
    source.write_bytes(b"x")
    command = container_command("docker", "img", source, tmp_path, "convert", "modeloath-x")
    joined = " ".join(command)
    for flag in (
        "--network none",
        "--read-only",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--pids-limit",
        "--memory",
    ):
        assert flag in joined
    assert "--privileged" not in joined
    bound = mounts(command)
    assert set(bound) == {"/in/model.pt", "/opt/modeloath/modeloath", "/out"}  # the file's own name never gets inside
    read_only = [value for value in command if value.startswith("type=bind") and value.endswith(",readonly")]
    assert len(read_only) == 2  # everything but /out
    user = command[command.index("--user") + 1]
    assert not user.startswith("0:")
    assert command[-3:] == ["convert", "/in/model.pt", "/out"]


def test_extra_sandbox_runtime_is_passed_through(tmp_path):
    source = tmp_path / "m.pt"
    source.write_bytes(b"x")
    command = container_command("docker", "img", source, tmp_path, "convert", "n", sandbox_runtime="runsc")
    assert command[command.index("--runtime") + 1] == "runsc"


def test_a_gpu_is_passed_through_only_when_asked_and_nothing_else_is_loosened(tmp_path):
    source = tmp_path / "m.pt"
    source.write_bytes(b"x")
    plain = container_command("docker", "img", source, tmp_path, "convert", "n")
    assert "--gpus" not in plain and "--device" not in plain
    for runtime, flags in (
        ("docker", ["--gpus", "all"]),
        ("/usr/bin/podman", ["--device", "nvidia.com/gpu=all"]),
        ("C:/Program Files/Docker/docker.EXE", ["--gpus", "all"]),
    ):
        command = container_command(runtime, "img", source, tmp_path, "convert", "n", gpu=True)
        at = command.index(flags[0])
        assert command[at : at + 2] == flags
        assert [c for c in command if c not in flags][1:] == plain[1:]  # the same lockdown, plus the GPU only
    with pytest.raises(IsolationError, match="docker or podman"):
        container_command("nerdctl", "img", source, tmp_path, "convert", "n", gpu=True)


def test_the_isolation_line_says_when_the_gpu_driver_is_reachable():
    assert "GPU" not in isolate.describe_isolation(None)
    assert "NVIDIA driver can be reached" in isolate.describe_isolation("runsc", gpu=True)


def test_path_with_a_comma_cannot_be_mounted(tmp_path):
    source = tmp_path / "a,b.pt"
    source.write_bytes(b"x")
    with pytest.raises(IsolationError, match="comma"):
        container_command("docker", "img", source, tmp_path, "convert", "n")


def test_missing_runtime_is_a_clear_error(monkeypatch, checkpoint):
    monkeypatch.undo()
    monkeypatch.setattr(isolate.shutil, "which", lambda name: None)
    with pytest.raises(IsolationError, match="Docker or Podman"):
        convert_isolated(checkpoint)


# ------------------------------------------------------------------ isolated conversion


def test_isolated_conversion_gives_the_same_file(tmp_path, checkpoint):
    before = leftovers()
    plain = convert(checkpoint, tmp_path / "plain.safetensors")
    container = FakeContainer()
    result = convert_isolated(checkpoint, tmp_path / "isolated.safetensors", runner=container)
    assert (tmp_path / "isolated.safetensors").read_bytes() == (tmp_path / "plain.safetensors").read_bytes()
    assert (result.tensors, result.skipped, result.output_sha256) == (plain.tensors, plain.skipped, plain.output_sha256)
    assert leftovers() == before
    assert len(container.commands) == 1


def test_refusal_inside_the_container_is_a_refusal(tmp_path, torch_stub):  # noqa: F811
    source = save(tmp_path / "m.pt", {"x": Payload(tmp_path / "pwned.txt")}, torch_stub)
    with pytest.raises(ConversionRefused):
        convert_isolated(source, runner=FakeContainer())
    assert not (tmp_path / "m.safetensors").exists() and not (tmp_path / "pwned.txt").exists()


def test_a_container_that_lies_about_its_output_is_caught(tmp_path, checkpoint):
    def corrupt(out_dir):
        (out_dir / "model.safetensors").write_bytes(b"not a safetensors file")

    before = leftovers()
    with pytest.raises(IsolationError, match="fails its check"):
        convert_isolated(checkpoint, runner=FakeContainer(tamper=corrupt))
    assert not (tmp_path / "model.safetensors").exists()
    assert leftovers() == before


def test_a_container_that_reports_success_without_a_file_is_caught(checkpoint):
    with pytest.raises(IsolationError, match="left no file"):
        convert_isolated(checkpoint, runner=FakeContainer(tamper=lambda out: (out / "model.safetensors").unlink()))


def test_container_failure_and_timeout(checkpoint):
    with pytest.raises(IsolationError, match="exit 125.*image not found"):
        convert_isolated(checkpoint, runner=FakeContainer(exit_code=125))
    slow = FakeContainer(timeout=True)
    with pytest.raises(IsolationError, match="did not finish"):
        convert_isolated(checkpoint, runner=slow)
    assert slow.commands[-1][1] == "kill"


def test_existing_output_is_kept_without_force(tmp_path, checkpoint):
    out = tmp_path / "model.safetensors"
    out.write_bytes(b"keep me")
    container = FakeContainer()
    with pytest.raises(ConversionRefused, match="already exists"):
        convert_isolated(checkpoint, runner=container)
    assert out.read_bytes() == b"keep me" and not container.commands


# ------------------------------------------------------------------ cross-check


def static_digests(checkpoint, tmp_path) -> dict[str, str]:
    convert(checkpoint, tmp_path / "ref.safetensors")
    return safetensors_digests(tmp_path / "ref.safetensors")


def test_crosscheck_match(tmp_path, checkpoint):
    report = {"loaded": True, "torch": "2.15.0", "tensors": static_digests(checkpoint, tmp_path)}
    result = crosscheck(checkpoint, runner=FakeContainer(torch_report=report))
    assert result.match and result.outcome == "match" and result.tensors == 2


def test_crosscheck_mismatch_names_what_differs(tmp_path, checkpoint):
    tensors = static_digests(checkpoint, tmp_path)
    tensors["head"] = "0" * 64
    tensors["extra"] = "1" * 64
    del tensors["tail"]
    result = crosscheck(checkpoint, runner=FakeContainer(torch_report={"loaded": True, "torch": "2.15.0", "tensors": tensors}))
    assert result.outcome == "mismatch"
    assert (result.different, result.only_torch, result.only_static) == (["head"], ["extra"], ["tail"])


def test_crosscheck_when_torch_refuses_is_unconfirmed(checkpoint):
    report = {"loaded": False, "torch": "2.15.0", "error": "UnpicklingError: Weights only load failed"}
    result = crosscheck(checkpoint, runner=FakeContainer(torch_report=report))
    assert result.outcome == "unconfirmed" and "Weights only" in result.torch_error


def test_crosscheck_never_starts_a_container_for_a_malicious_file(tmp_path, torch_stub):  # noqa: F811
    source = save(tmp_path / "m.pt", {"x": Payload(tmp_path / "pwned.txt")}, torch_stub)
    container = FakeContainer()
    with pytest.raises(ConversionRefused):
        crosscheck(source, runner=container)
    assert not container.commands and not (tmp_path / "pwned.txt").exists()


@pytest.mark.parametrize("report", [{"loaded": True, "tensors": "x"}, {"loaded": True, "tensors": {"a": 1}}, {"loaded": True}])
def test_unusable_reports_are_errors_not_matches(report):
    with pytest.raises(IsolationError):
        compare({"a": "0" * 64}, report)


def test_duplicate_names_in_torch_are_not_a_match():
    assert not compare({"a": "0" * 64}, {"loaded": True, "tensors": {"a": "0" * 64}, "duplicate_names": True}).match


# ------------------------------------------------------------------ command line


def test_cli_crosscheck_exit_codes(monkeypatch, tmp_path, checkpoint, capsys):
    digests = static_digests(checkpoint, tmp_path)
    reports = {
        0: {"loaded": True, "torch": "2.15.0", "tensors": digests},
        1: {"loaded": True, "torch": "2.15.0", "tensors": {**digests, "head": "0" * 64}},
    }
    real = isolate.crosscheck
    for expected, report in reports.items():
        fake = FakeContainer(torch_report=report)
        monkeypatch.setattr(isolate, "crosscheck", lambda source, *a, fake=fake: real(source, runner=fake))
        assert main(["crosscheck", str(checkpoint)]) == expected
        assert ("RESULT: MATCH" if expected == 0 else "RESULT: MISMATCH") in capsys.readouterr().out


def test_cli_convert_isolated(monkeypatch, tmp_path, checkpoint, capsys):
    real = isolate.convert_isolated
    monkeypatch.setattr(
        isolate, "convert_isolated", lambda source, out, force, *a: real(source, out, force, runner=FakeContainer())
    )
    assert main(["convert", str(checkpoint), "--isolated"]) == 0
    out = capsys.readouterr().out
    assert "isolation: container with no network" in out and (tmp_path / "model.safetensors").exists()

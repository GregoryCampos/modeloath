"""hf://org/name and --hf-cache, against a fake Hub on 127.0.0.1.

The fake Hub answers the listing API, redirects every file to a second host
(localhost, like the Hub's storage hosts) and serves byte ranges there, so
these tests cover the same path as the real Hub: pinning, redirects, ranges,
and the token staying on the Hub.

Set MODELOATH_CORPUS to a folder built by benchmark/make_corpus.py to also
check that reading every corpus file in ranges gives exactly the findings of
reading it from disk.
"""

from __future__ import annotations

import io
import json
import os
import struct
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

from modeloath import hf
from modeloath.ai import DANGEROUS, WARNING, scan_file
from modeloath.cli import main
from modeloath.errors import ModelOathError

COMMIT = "c0ffee" * 6 + "abcd"
PAYLOAD = b"\x80\x02cos\nsystem\nX\x06\x00\x00\x00echo x\x85R."


def zip_checkpoint(pickle_bytes: bytes, storages: int = 8) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("archive/data.pkl", pickle_bytes)
        for key in range(storages):
            zf.writestr(f"archive/data/{key}", os.urandom(400_000))
        zf.writestr("archive/version", "3\n")
    return buffer.getvalue()


def safetensors(tensors: dict[str, tuple[int, int]], data_len: int) -> bytes:
    header = {
        name: {"dtype": "U8", "shape": [end - start], "data_offsets": [start, end]} for name, (start, end) in tensors.items()
    }
    raw = json.dumps(header).encode()
    return struct.pack("<Q", len(raw)) + raw + bytes(data_len)


class _QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):  # a client hanging up mid-body is expected here
        pass


class FakeHub:
    def __init__(
        self,
        files: dict[str, bytes],
        honour_ranges: bool = True,
        storage_host: str = "127.0.0.1",
        gated: bool = False,
        lfs: dict[str, str] | None = None,  # name: the SHA-256 the listing gives
        sizes: dict[str, int] | None = None,  # name: a size the listing gives instead of the real one
    ) -> None:
        self.files, self.honour_ranges, self.storage_host, self.gated = files, honour_ranges, storage_host, gated
        self.lfs, self.sizes = lfs or {}, sizes or {}
        self.requests: list[tuple[str, str, str | None, str | None]] = []  # host, path, auth, range
        self.full_downloads: list[str] = []
        hub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"  # keep-alive, like the real Hub

            def log_message(self, *args):  # keep test output quiet
                pass

            def do_GET(self):
                host = self.headers.get("Host", "")
                hub.requests.append((host, self.path, self.headers.get("Authorization"), self.headers.get("Range")))
                path = urlsplit(self.path).path
                if path.startswith("/api/models/org/model/revision/") and not path.endswith("/missing-branch"):
                    listing = {
                        "sha": COMMIT,
                        "siblings": [
                            {
                                "rfilename": n,
                                "size": hub.sizes.get(n, len(d)),
                                **({"lfs": {"sha256": hub.lfs[n]}} if n in hub.lfs else {}),
                            }
                            for n, d in hub.files.items()
                        ],
                    }
                    return self._send(200, json.dumps(listing).encode())
                if path.startswith("/api/models/org/model/revision/"):
                    return self._send(404, b"{}", {"X-Error-Code": "RevisionNotFound"})
                if path.startswith("/api/models/"):
                    # Like the real Hub: without a token a missing repo looks like a private one.
                    status = 404 if self.headers.get("Authorization") else 401
                    return self._send(status, b"{}", {"X-Error-Code": "RepoNotFound"})
                prefix = f"/org/model/resolve/{COMMIT}/"
                if path.startswith(prefix) and hub.gated:
                    return self._send(403, b"{}")
                if path.startswith(prefix):
                    self.send_response(302)
                    self.send_header("Location", f"http://{hub.storage_host}:{hub.port}/storage/{path[len(prefix) :]}?sig=1")
                    self.send_header("Content-Length", "0")
                    return self.end_headers()
                if path.startswith("/storage/"):
                    return self._serve(unquote(path[len("/storage/") :]))
                return self._send(404, b"{}")

            def _serve(self, name):
                data = hub.files[name]
                wanted = self.headers.get("Range")
                if wanted and hub.honour_ranges:
                    start, end = (int(x) for x in wanted.split("=")[1].split("-"))
                    body = data[start : end + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                else:
                    hub.full_downloads.append(name)
                    body = data
                    self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send(self, status, body, headers=None):
                self.send_response(status)
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = _QuietServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def hub(monkeypatch, tmp_path):
    hubs = []

    def make(files, **kwargs):
        fake = FakeHub(files, **kwargs)
        hubs.append(fake)
        monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{fake.port}")
        return fake

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf-home"))
    yield make
    for fake in hubs:
        fake.close()


# ----------------------------------------------------------------- targets


@pytest.mark.parametrize(
    ("target", "kind", "repo", "revision"),
    [
        ("hf://org/model", "models", "org/model", "main"),
        ("hf://org/model@v1.0", "models", "org/model", "v1.0"),
        ("hf://gpt2", "models", "gpt2", "main"),
        ("hf://datasets/org/data@abc", "datasets", "org/data", "abc"),
        ("hf://org/model/", "models", "org/model", "main"),
    ],
)
def test_targets_are_parsed(target, kind, repo, revision):
    ref = hf.parse_target(target)
    assert (ref.kind, ref.repo, ref.revision) == (kind, repo, revision)


@pytest.mark.parametrize("target", ["hf://", "hf://a/b/c/d", "hf://org/..", "hf://org/model@"])
def test_bad_targets_are_refused(target):
    with pytest.raises(ModelOathError):
        hf.parse_target(target)


# ----------------------------------------------------------------- remote checks


def test_large_files_are_read_in_ranges_without_their_weights(hub):
    files = {
        "pytorch_model.bin": zip_checkpoint(PAYLOAD),
        "model.safetensors": safetensors({"w": (0, 3_000_000)}, 3_000_000),
        "config.json": b'{"model_type": "bert"}',
    }
    fake = hub(files)
    result = hf.scan_repo("hf://org/model", max_download=1024)
    assert result.commit == COMMIT
    assert DANGEROUS in [f.severity for f in result.findings["pytorch_model.bin"]]
    assert "model.safetensors" not in result.findings
    assert result.downloaded_bytes == len(files["config.json"])
    assert fake.full_downloads == ["config.json"]
    big = len(files["pytorch_model.bin"]) + len(files["model.safetensors"])
    assert result.remote_bytes_read < big / 4


def test_every_file_comes_from_the_pinned_commit(hub):
    fake = hub({"config.json": b"{}"})
    hf.scan_repo("hf://org/model@main", max_download=1024)
    resolves = [path for _, path, _, _ in fake.requests if "/resolve/" in path]
    assert resolves and all(f"/resolve/{COMMIT}/" in path for path in resolves)


def test_remote_and_local_findings_are_identical(hub, tmp_path):
    files = {
        "a.bin": zip_checkpoint(PAYLOAD),
        "b.pkl": PAYLOAD,
        "c.pt": b"cos\nsystem\n(S'echo x'\ntR." + bytes(300_000),
        "d.safetensors": safetensors({"x": (0, 10), "y": (5, 20)}, 20),
        "e.gguf": b"GGUF" + bytes(200_000),
    }
    hub(files)
    remote = hf.scan_repo("hf://org/model", max_download=0)
    for name, data in files.items():
        local = tmp_path / name
        local.write_bytes(data)
        assert remote.findings.get(name, []) == scan_file(local, name), name


@pytest.mark.skipif(not os.environ.get("MODELOATH_CORPUS"), reason="set MODELOATH_CORPUS to a built benchmark corpus")
def test_benchmark_corpus_reads_the_same_in_ranges(hub):
    corpus = Path(os.environ["MODELOATH_CORPUS"])
    files = {p.name: p.read_bytes() for p in sorted(corpus.iterdir()) if p.is_file() and p.name != "corpus.json"}
    hub(files)
    remote = hf.scan_repo("hf://org/model", max_download=0)
    compared = 0
    for name in files:
        if name in [n for n, _ in remote.not_checked]:
            continue
        assert remote.findings.get(name, []) == scan_file(corpus / name, name), name
        compared += 1
    assert compared > len(files) / 2


def test_files_that_cannot_be_read_in_parts_are_listed_as_not_checked(hub):
    hub({"model.onnx": bytes(5000), "config.json": b"{}"})
    result = hf.scan_repo("hf://org/model", max_download=100)
    assert result.not_checked == [("model.onnx", 5000)]
    assert "model.onnx" not in result.findings


def test_include_picks_only_the_files_asked_for(hub):
    hub({"model.onnx": bytes(5000), "model.safetensors": safetensors({}, 0), "config.json": b"{}"})
    result = hf.scan_repo("hf://org/model", max_download=100, include=["*.safetensors", "config.json"])
    assert result.paths == ["config.json", "model.safetensors"]
    assert result.skipped == 1 and not result.not_checked


def test_a_server_that_ignores_ranges_is_not_downloaded_whole(hub):
    hub({"model.safetensors": safetensors({"w": (0, 500_000)}, 500_000)}, honour_ranges=False)
    result = hf.scan_repo("hf://org/model", max_download=0)
    (finding,) = result.findings["model.safetensors"]
    assert finding.severity == WARNING and "ignored the byte range" in finding.message


def test_token_goes_to_the_hub_and_never_to_storage(hub, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    # Storage on another host name, as on the real Hub.
    files = {"config.json": b"{}", "model.safetensors": safetensors({"w": (0, 200_000)}, 200_000)}
    fake = hub(files, storage_host="localhost")
    hf.scan_repo("hf://org/model", max_download=1024)
    hub_auth = {auth for host, _, auth, _ in fake.requests if host.startswith("127.0.0.1")}
    storage_auth = {auth for host, _, auth, _ in fake.requests if host.startswith("localhost")}
    assert all(host.startswith("localhost") for host, path, _, _ in fake.requests if path.startswith("/storage/"))
    assert hub_auth == {"Bearer hf_secret"}
    assert storage_auth == {None}


def test_redirects_to_plain_http_are_refused_for_an_https_hub():
    http = hf._Http(None, "https://huggingface.co")
    with pytest.raises(hf.HubError, match="only HTTPS"):
        http.open("http://example.com/file")


def test_a_missing_repo_explains_itself(hub, monkeypatch):
    fake = hub({})
    monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{fake.port}/nothing-here")
    with pytest.raises(hf.HubError, match="not found"):
        hf.scan_repo("hf://org/model")


def test_a_missing_repo_without_a_token_is_not_called_only_private(hub):
    # The Hub answers 401 RepoNotFound for a missing repo and for a private one alike (issue #9).
    hub({})
    with pytest.raises(hf.HubError) as info:
        hf.scan_repo("hf://org/does-not-exist")
    message = str(info.value)
    assert message.startswith("hf://org/does-not-exist: not found, or private: check the name")
    assert "HF_TOKEN" in message and "gated" not in message
    assert "/api/" not in message  # the name the user typed, not the API URL


def test_a_missing_repo_with_a_token_points_at_the_name_or_the_token(hub, monkeypatch):
    hub({})
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    with pytest.raises(hf.HubError, match=r"^hf://org/does-not-exist: not found, or your token cannot read it"):
        hf.scan_repo("hf://org/does-not-exist")


def test_a_missing_revision_says_so_and_keeps_the_revision_in_the_name(hub):
    hub({})
    with pytest.raises(hf.HubError, match=r"^hf://org/model@missing-branch: revision not found"):
        hf.scan_repo("hf://org/model@missing-branch")


class _Answer:
    def __init__(self, status, code=None):
        self.status, self.code = status, code

    def getheader(self, name, default=None):
        return self.code if name == "X-Error-Code" and self.code else default


@pytest.mark.parametrize(
    ("status", "code", "token", "hint", "locked"),
    [
        (401, "RepoNotFound", False, "not found, or private: check the name; if it is private, set HF_TOKEN", True),
        (401, None, False, "not found, or private", True),
        (404, "RepoNotFound", True, "not found, or your token cannot read it", False),
        (401, "GatedRepo", False, "it is gated: accept its terms on the Hub and set HF_TOKEN", True),
        (403, "GatedRepo", True, "it is gated: accept its terms on the Hub with the account of your token", True),
        (403, None, False, "it is private or gated", True),
        (404, "RevisionNotFound", False, "revision not found", False),
        (404, "EntryNotFound", False, "not found on the Hub", False),
        (404, None, False, "not found: check the name and the revision", False),
        (500, None, False, "the Hub answered HTTP 500", False),
    ],
)
def test_hub_errors_follow_the_x_error_code_header(status, code, token, hint, locked):
    with pytest.raises(hf.HubError) as info:
        hf._raise_for_status(_Answer(status, code), "hf://org/model", token=token)
    assert str(info.value).startswith(f"hf://org/model: {hint}")
    assert info.value.locked is locked


def test_a_good_answer_raises_nothing():
    hf._raise_for_status(_Answer(200), "hf://org/model")


# ----------------------------------------------------------------- CLI


def test_check_says_which_commit_to_load_and_what_was_not_checked(hub, capsys):
    hub({"model.onnx": bytes(5000), "config.json": b"{}"})
    assert main(["check", "hf://org/model", "--max-download", "0.001"]) == 0
    out = capsys.readouterr().out
    assert COMMIT in out and "NOT CHECKED: model.onnx" in out
    assert "were NOT checked" in out
    assert main(["check", "hf://org/model", "--max-download", "0.001", "--strict"]) == 1


def test_check_json_and_exit_code_for_a_dangerous_repo(hub, capsys):
    hub({"pytorch_model.bin": zip_checkpoint(PAYLOAD)})
    assert main(["check", "hf://org/model", "--json", "--max-download", "0"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["verdict"] == "do-not-use" and "pytorch_model.bin" in report["danger"]


def test_a_path_and_hf_cache_together_are_refused(capsys):
    assert main(["scan", "x", "--hf-cache"]) != 0


# ----------------------------------------------------------------- local cache


def make_cache(root: Path, files: dict[str, bytes]) -> Path:
    repo = root / "models--org--model"
    snap = repo / "snapshots" / COMMIT
    snap.mkdir(parents=True)
    (repo / "blobs").mkdir()
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(COMMIT)
    for name, data in files.items():
        (snap / name).write_bytes(data)
    return repo


def test_cache_scan_names_the_repo_and_commit(tmp_path):
    make_cache(tmp_path, {"pytorch_model.bin": zip_checkpoint(PAYLOAD), "config.json": b"{}"})
    result = hf.scan_cache(str(tmp_path))
    assert result.repos == ["org/model"]
    shown = f"org/model@{COMMIT[:10]}/pytorch_model.bin"
    assert shown in result.paths
    assert DANGEROUS in [f.severity for f in result.findings[shown]]


def test_cache_links_to_blobs_are_followed_but_links_elsewhere_are_not(tmp_path):
    repo = make_cache(tmp_path / "hub", {})
    blob = repo / "blobs" / "abc123"
    blob.write_bytes(PAYLOAD)
    outside = tmp_path / "elsewhere.bin"
    outside.write_bytes(PAYLOAD)
    snap = repo / "snapshots" / COMMIT
    try:
        (snap / "model.pkl").symlink_to(blob)
        (snap / "escape.pkl").symlink_to(outside)
    except OSError:
        pytest.skip("this system cannot create symbolic links")
    result = hf.scan_cache(str(tmp_path / "hub"))
    prefix = f"org/model@{COMMIT[:10]}/"
    assert DANGEROUS in [f.severity for f in result.findings[prefix + "model.pkl"]]
    (finding,) = result.findings[prefix + "escape.pkl"]
    assert "outside this repository" in finding.message


def test_cache_cli(tmp_path, capsys):
    make_cache(tmp_path, {"config.json": b"{}"})
    assert main(["check", "--hf-cache", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "1 repository in the Hugging Face cache" in out


def test_missing_cache_is_an_error(tmp_path):
    with pytest.raises(ModelOathError, match="no Hugging Face cache"):
        hf.scan_cache(str(tmp_path / "none"))


def test_kernels_in_the_cache_are_checked_too(tmp_path):
    kernel = tmp_path / "kernels--org--fast-ops" / "snapshots" / COMMIT
    kernel.mkdir(parents=True)
    (kernel / "ops.pkl").write_bytes(PAYLOAD)
    result = hf.scan_cache(str(tmp_path))
    assert result.repos == ["kernels/org/fast-ops"]
    assert DANGEROUS in [f.severity for f in result.findings[f"kernels/org/fast-ops@{COMMIT[:10]}/ops.pkl"]]


def test_a_stale_hf_home_falls_back_to_the_default_cache(tmp_path, monkeypatch):
    home = tmp_path / "home"
    make_cache(home / ".cache" / "huggingface" / "hub", {"config.json": b"{}"})
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "does-not-exist"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    assert hf.scan_cache().repos == ["org/model"]


def test_check_reports_a_missing_repo_by_its_name(hub, capsys):
    hub({})
    assert main(["check", "hf://org/does-not-exist"]) != 0
    err = capsys.readouterr().err
    assert "hf://org/does-not-exist: not found, or private" in err and "/api/" not in err


def test_a_gated_repo_is_reported_once_and_not_asked_for_every_file(hub):
    fake = hub({f"file{i}.json": b"{}" for i in range(6)}, gated=True)
    result = hf.scan_repo("hf://org/model")
    messages = [f.message for items in result.findings.values() for f in items]
    assert len(messages) == 1 and "6 file(s) could not be checked" in messages[0] and "gated" in messages[0]
    assert sum("/resolve/" in path for _, path, _, _ in fake.requests) == 1


# ------------------------------------------------------------------ speed: GGUF vocabularies, many files


def _gguf_with_vocabulary(tokens: int, template: str) -> bytes:
    def string(text: str) -> bytes:
        return struct.pack("<Q", len(text.encode())) + text.encode()

    vocab = struct.pack("<IIQ", 9, 8, tokens) + b"".join(string(f"tok{i}") for i in range(tokens))
    pairs = [("tokenizer.ggml.tokens", vocab), ("tokenizer.chat_template", struct.pack("<I", 8) + string(template))]
    body = b"".join(string(k) + v for k, v in pairs)
    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(pairs)) + body + bytes(32 * 1024 * 1024)  # the tensors


def test_a_gguf_vocabulary_is_read_ahead_not_one_block_per_request(hub):
    # ~4 MB of tiny strings, each skipped with a short seek: that is still reading straight through
    fake = hub({"model.gguf": _gguf_with_vocabulary(250_000, "{{ ''.__class__.__mro__ }}")})
    result = hf.scan_repo("hf://org/model", max_download=1024)
    assert any(f.severity == DANGEROUS for f in result.findings["model.gguf"])
    ranges = [r for _, path, _, r in fake.requests if r and path.startswith("/storage/")]
    assert len(ranges) <= 10, len(ranges)  # one 64 KiB block per request would be ~65
    assert result.remote_bytes_read < 9 * 1024 * 1024  # read ahead at most doubles: the 32 MB of tensors stay put


def test_files_checked_together_give_the_same_report_in_the_same_order(hub):
    files = {f"part{i:02}.json": b"{}" for i in range(30)}
    files.update({"z_payload.pkl": PAYLOAD, "a_payload.pkl": PAYLOAD, "m_key.txt": b"AKIAIOSFODNN7EXAMPLE\n"})
    hub(files)
    first = hf.scan_repo("hf://org/model")
    assert list(first.findings) == ["a_payload.pkl", "m_key.txt", "z_payload.pkl"]
    assert first.paths == sorted(files)
    for _ in range(3):
        again = hf.scan_repo("hf://org/model")
        assert {k: [f.message for f in v] for k, v in again.findings.items()} == {
            k: [f.message for f in v] for k, v in first.findings.items()
        }
        assert list(again.findings) == list(first.findings)
        assert again.downloaded_bytes == first.downloaded_bytes == sum(len(d) for d in files.values())


def test_an_exception_can_be_scoped_to_one_hub_repo_and_pinned_to_the_file(hub, tmp_path, capsys):
    import hashlib
    from datetime import date, timedelta

    hub({"model.pkl": PAYLOAD, "README.md": b"# model\n"})
    until = (date.today() + timedelta(days=30)).isoformat()
    accepted = tmp_path / "accepted.txt"
    accepted.write_text(
        f"hf://org/model/*.pkl | os.system | {until} | test fixture | sha256={hashlib.sha256(PAYLOAD).hexdigest()}\n"
    )
    assert main(["check", "hf://org/model", "--json", "--exceptions", str(accepted)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["danger"] == {} and report["accepted"]["model.pkl"][0]["reason"] == "test fixture"

    other = tmp_path / "other-repo.txt"
    other.write_text(f"hf://someone/else/*.pkl | os.system | {until} | test | sha256={hashlib.sha256(PAYLOAD).hexdigest()}\n")
    assert main(["check", "hf://org/model", "--json", "--exceptions", str(other)]) == 1


def test_fetch_refuses_a_file_shorter_than_listed(hub, tmp_path):
    hub({"config.json": b"{}", "model.safetensors": b"short"}, sizes={"model.safetensors": 50})
    with pytest.raises(hf.HubError, match="fewer bytes than the listing said"):
        hf.fetch("hf://org/model", lambda n: True, tmp_path / "m", 10**6)


def test_fetch_pins_one_commit_and_lists_every_top_level_name(hub, tmp_path):
    hub({"config.json": b"{}", "a.bin": b"x", "sub/b.json": b"{}"})
    source, got, listed, size = hf.fetch("hf://org/model", lambda n: n.endswith(".json"), tmp_path / "m", 10**6)
    assert (source, got, listed, size) == (f"hf://org/model@{COMMIT}", ["config.json"], ["a.bin", "config.json"], 2)
    assert sorted(p.name for p in (tmp_path / "m").iterdir()) == ["config.json"]

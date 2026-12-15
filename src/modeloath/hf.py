"""Check Hugging Face Hub repositories, and the local Hugging Face cache.

``hf://org/name`` is checked where it lives, before anything is loaded:

- small files (configs, tokenizers, code, templates) are downloaded to a
  temporary folder and get every check a local file gets;
- large model files are read in small HTTP ranges: the safetensors header,
  the pickles inside a PyTorch zip, the first pickle of a legacy checkpoint
  and GGUF metadata. Their weights are never downloaded;
- anything else above the download limit is reported as not checked.

The repository is pinned to one commit first, so every file comes from the
same version, and the report says which commit to load.

Only the standard library is used. A token (HF_TOKEN, or the file written by
``hf auth login``) is sent to the Hub itself and never to the storage hosts
it redirects to: those get signed links that need no token.
"""

from __future__ import annotations

import contextlib
import fnmatch
import http.client
import json
import os
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urljoin, urlsplit

from . import __version__, scancache
from .errors import ModelOathError
from .findings import DANGEROUS, WARNING, Finding
from .hashing import sha256_file

DEFAULT_ENDPOINT = "https://huggingface.co"
DEFAULT_MAX_DOWNLOAD = 64 * 1024 * 1024
BLOCK = 64 * 1024
CACHED_BLOCKS = 1024  # up to 64 MiB of a remote file kept in memory
MAX_SPAN = 64  # at most 4 MiB per request
TIMEOUT = 60
WORKERS = 8  # files of one repo checked at the same time, each over its own connection
MAX_REDIRECTS = 5
REPO_TYPES = {"models": "models", "datasets": "datasets", "spaces": "spaces"}
# Kernels are compiled code that `kernels` loads into the process: check them like models.
CACHE_KINDS = ("models", "datasets", "spaces", "kernels")


# ----------------------------------------------------------------- repo ids


@dataclass(frozen=True)
class RepoRef:
    kind: str  # models | datasets | spaces
    repo: str  # org/name
    revision: str  # as asked: main, a tag, a branch or a commit

    @property
    def display(self) -> str:
        prefix = "" if self.kind == "models" else f"{self.kind}/"
        return f"{prefix}{self.repo}"


def is_hf_target(target: str) -> bool:
    return target.startswith("hf://")


def parse_target(target: str) -> RepoRef:
    """hf://org/name, hf://org/name@revision, hf://datasets/org/name."""
    rest = target[len("hf://") :].strip("/")
    revision = "main"
    if "@" in rest:
        rest, revision = rest.rsplit("@", 1)
    parts = rest.split("/")
    kind = "models"
    if parts and parts[0] in REPO_TYPES and len(parts) == 3:
        kind = REPO_TYPES[parts.pop(0)]
    # Canonical models such as "gpt2" have no org.
    if len(parts) not in (1, 2) or not all(parts):
        raise ModelOathError(f"{target!r} is not a Hugging Face repository; use hf://org/name or hf://org/name@revision")
    if not revision or any(p in (".", "..") for p in parts):
        raise ModelOathError(f"{target!r} is not a Hugging Face repository")
    return RepoRef(kind, "/".join(parts), revision)


def endpoint() -> str:
    return os.environ.get("HF_ENDPOINT", DEFAULT_ENDPOINT).rstrip("/")


def find_token() -> str | None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token.strip()
    home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    try:
        text = (home / "token").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text or None


# ----------------------------------------------------------------- HTTP


class HubError(ModelOathError):
    locked = False  # the Hub refused access (401/403): private or gated


class _Http:
    """Keep-alive HTTPS with manual redirects, so the token never leaves the Hub."""

    def __init__(self, token: str | None, hub: str) -> None:
        self.token = token
        hub_parts = urlsplit(hub)
        self.hub_host = hub_parts.netloc
        # Plain HTTP only when HF_ENDPOINT itself is plain HTTP (a local mirror).
        self.allow_http = hub_parts.scheme == "http"
        self._conns: dict[tuple[str, str], http.client.HTTPConnection] = {}

    def _conn(self, scheme: str, host: str) -> http.client.HTTPConnection:
        key = (scheme, host)
        if key not in self._conns:
            cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
            self._conns[key] = cls(host, timeout=TIMEOUT)
        return self._conns[key]

    def close(self) -> None:
        for conn in self._conns.values():
            conn.close()
        self._conns.clear()

    def open(self, url: str, headers: dict[str, str] | None = None) -> tuple[str, http.client.HTTPResponse]:
        """Follow redirects; return (final url, response with the body unread)."""
        for _ in range(MAX_REDIRECTS + 1):
            parts = urlsplit(url)
            if parts.scheme != "https" and not (parts.scheme == "http" and self.allow_http):
                raise HubError(f"refusing to fetch {parts.scheme}://{parts.netloc}: only HTTPS is used")
            send = {"User-Agent": f"modeloath/{__version__}", **(headers or {})}
            if self.token and parts.netloc == self.hub_host:
                send["Authorization"] = f"Bearer {self.token}"
            path = parts.path + (f"?{parts.query}" if parts.query else "")
            response = self._request(parts.scheme, parts.netloc, path, send)
            if response.status in (301, 302, 303, 307, 308):
                location = response.getheader("Location")
                response.read()
                if not location:
                    raise HubError(f"{url} redirected nowhere")
                url = urljoin(url, location)
                continue
            return url, response
        raise HubError(f"{url} redirected too many times")

    def _request(self, scheme: str, host: str, path: str, headers: dict[str, str]) -> http.client.HTTPResponse:
        for attempt in (1, 2):
            conn = self._conn(scheme, host)
            try:
                conn.request("GET", path, headers=headers)
                return conn.getresponse()
            except (OSError, http.client.HTTPException) as exc:
                conn.close()
                self._conns.pop((scheme, host), None)
                if attempt == 2:
                    raise HubError(f"could not reach {host}: {exc}") from exc
        raise AssertionError("unreachable")

    def get_json(self, url: str, what: str | None = None) -> object:
        """GET url as JSON; errors name `what` (hf://org/name) instead of the API URL when given."""
        _, response = self.open(url, {"Accept": "application/json"})
        body = response.read()
        _raise_for_status(response, what or url, token=bool(self.token))
        try:
            return json.loads(body)
        except ValueError as exc:
            raise HubError(f"{what or url} did not return JSON") from exc


_LOG_IN = "set HF_TOKEN (or run `hf auth login`)"


def _raise_for_status(response: http.client.HTTPResponse, what: str, token: bool = False) -> None:
    if response.status < 400:
        return
    # The Hub says why in X-Error-Code, as huggingface_hub reads it. Without a token it answers
    # 401 RepoNotFound both for a repo that does not exist and for a private one: it does not
    # tell them apart, so neither can we.
    code = response.getheader("X-Error-Code") or ""
    if code == "GatedRepo":
        hint = "it is gated: accept its terms on the Hub"
        hint += " with the account of your token" if token else f" and {_LOG_IN}"
    elif code == "RevisionNotFound":
        hint = "revision not found: check the branch, tag or commit after @"
    elif code == "EntryNotFound":
        hint = "not found on the Hub"
    elif code == "RepoNotFound" or response.status == 401:
        if token:
            hint = "not found, or your token cannot read it: check the name"
        else:
            hint = f"not found, or private: check the name; if it is private, {_LOG_IN}"
    elif response.status == 403:
        hint = f"it is private or gated: accept its terms on the Hub and {_LOG_IN}"
    elif response.status == 404:
        hint = "not found: check the name and the revision"
    else:
        hint = f"the Hub answered HTTP {response.status}"
    error = HubError(f"{what}: {hint}")
    error.locked = response.status in (401, 403)
    raise error


class RemoteFile:
    """A file on the Hub, read in cached ranges. Path-like enough for the checks in source.py."""

    def __init__(self, http: _Http, url: str, name: str, size: int) -> None:
        self._http, self._url, self.name, self.remote_size = http, url, name, size
        self._resolved: str | None = None
        self._blocks: OrderedDict[int, bytes] = OrderedDict()
        # Sequential reads (a pickle walked to its end) fetch more blocks per
        # request each time, so a long stream costs a few requests, not hundreds.
        self._span, self._next = 1, -1
        self.bytes_read = 0

    @property
    def suffix(self) -> str:
        return PurePosixPath(self.name).suffix

    @property
    def suffixes(self) -> list[str]:
        return PurePosixPath(self.name).suffixes

    def open_binary(self) -> _RemoteReader:
        return _RemoteReader(self)

    def block(self, index: int, streaming: bool = False) -> bytes:
        """Block index; streaming means the caller is reading the file straight through."""
        if index in self._blocks:
            self._blocks.move_to_end(index)
            return self._blocks[index]
        self._span = min(self._span * 2, MAX_SPAN) if streaming and index == self._next else 1
        start = index * BLOCK
        end = min(start + self._span * BLOCK, self.remote_size) - 1
        url = self._resolved or self._url
        final, response = self._http.open(url, {"Range": f"bytes={start}-{end}"})
        if response.status != 206:
            response.close()
            if response.status == 200:
                raise HubError(f"{self.name}: the server ignored the byte range; not downloading the whole file")
            _raise_for_status(response, self.name)
            raise HubError(f"{self.name}: unexpected HTTP {response.status}")
        data = response.read()
        if len(data) != end - start + 1:
            raise HubError(f"{self.name}: short read from the Hub")
        self.bytes_read += len(data)
        if self._resolved is None and urlsplit(final).netloc != urlsplit(self._url).netloc:
            self._resolved = final  # signed storage link: reused for every range, needs no token
        for n in range(0, len(data), BLOCK):
            self._blocks[index + n // BLOCK] = data[n : n + BLOCK]
            self._blocks.move_to_end(index + n // BLOCK)
        self._next = index + (len(data) + BLOCK - 1) // BLOCK
        while len(self._blocks) > CACHED_BLOCKS:
            self._blocks.popitem(last=False)
        return self._blocks[index]


class _RemoteReader:
    """Seekable read-only file object over a RemoteFile."""

    def __init__(self, remote: RemoteFile) -> None:
        self._remote, self._pos = remote, 0
        self._last_end = -1  # where the previous read stopped: reading on from there is streaming

    def __enter__(self) -> _RemoteReader:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def close(self) -> None:
        return None

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self._pos, 2: self._remote.remote_size}[whence]
        if base + offset < 0:
            raise OSError("negative seek position")
        self._pos = base + offset
        return self._pos

    def read(self, n: int = -1) -> bytes:
        size = self._remote.remote_size
        if n is None or n < 0:
            n = size - self._pos
        n = max(0, min(n, size - self._pos))
        out = bytearray()
        while n > 0:
            index, offset = divmod(self._pos, BLOCK)
            # Reading on, or hopping forward less than a block (GGUF skips each of a
            # vocabulary's tiny strings), is reading straight through: read ahead.
            # Longer jumps (zip members past tensor data) are not.
            streaming = self._last_end >= 0 and 0 <= self._pos - self._last_end < BLOCK
            chunk = self._remote.block(index, streaming=streaming)[offset : offset + n]
            out += chunk
            self._pos += len(chunk)
            self._last_end = self._pos
            n -= len(chunk)
        return bytes(out)

    def readline(self, size: int = -1) -> bytes:
        out = bytearray()
        while size < 0 or len(out) < size:
            want = BLOCK if size < 0 else min(BLOCK, size - len(out))
            start = self._pos
            chunk = self.read(want)
            if not chunk:
                break
            cut = chunk.find(b"\n")
            if cut >= 0:
                out += chunk[: cut + 1]
                self._pos = self._last_end = start + cut + 1
                break
            out += chunk
        return bytes(out)


# ----------------------------------------------------------------- repo scan


@dataclass
class RepoScan:
    ref: RepoRef
    commit: str
    paths: list[str] = field(default_factory=list)
    findings: dict[str, list[Finding]] = field(default_factory=dict)
    downloaded_bytes: int = 0
    remote_bytes_read: int = 0
    not_checked: list[tuple[str, int | None]] = field(default_factory=list)
    skipped: int = 0
    sha256: dict[str, str] = field(default_factory=dict)  # from the Hub's LFS listing, or hashed on download

    @property
    def load_hint(self) -> str:
        if self.ref.kind == "models":
            return f'from_pretrained("{self.ref.repo}", revision="{self.commit}")'
        return f"revision={self.commit}"


def _safe_name(name: str) -> bool:
    pure = PurePosixPath(name)
    return bool(name) and not pure.is_absolute() and ".." not in pure.parts and "\\" not in name and ":" not in name


def _api_url(ref: RepoRef, hub: str) -> str:
    return f"{hub}/api/{ref.kind}/{ref.repo}/revision/{quote(ref.revision, safe='')}?blobs=true"


def _label(ref: RepoRef) -> str:
    """The target as the user typed it, for error messages."""
    return f"hf://{ref.display}" + ("" if ref.revision == "main" else f"@{ref.revision}")


def _file_url(ref: RepoRef, hub: str, commit: str, name: str) -> str:
    prefix = "" if ref.kind == "models" else f"/{ref.kind}"
    return f"{hub}{prefix}/{ref.repo}/resolve/{commit}/{quote(name)}"


def _download(http: _Http, url: str, dest: Path, expected: int) -> None:
    _, response = http.open(url)
    if response.status >= 400:
        response.read()
        _raise_for_status(response, dest.name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(dest, "wb") as out:
        while chunk := response.read(1024 * 1024):
            written += len(chunk)
            if written > expected:
                response.close()
                raise HubError(f"{dest.name}: the Hub sent more bytes than the listing said")
            out.write(chunk)


def _included(name: str, patterns: Sequence[str]) -> bool:
    base = name.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatchcase(name, p) or fnmatch.fnmatchcase(base, p) for p in patterns)


def _quarantined(local: Path) -> bool:
    """True when the file was downloaded but can no longer be read: an antivirus took it."""
    try:
        with open(local, "rb") as fh:
            fh.read(1)
    except OSError:
        return True
    return False


def scan_repo(target: str, max_download: int = DEFAULT_MAX_DOWNLOAD, include: Sequence[str] = ()) -> RepoScan:
    ref = parse_target(target)
    hub = endpoint()
    token = find_token()
    http = _Http(token, hub)
    try:
        info = http.get_json(_api_url(ref, hub), _label(ref))
        if not isinstance(info, dict) or not isinstance(info.get("sha"), str):
            raise HubError(f"{ref.display}: the Hub returned an unexpected listing")
        commit = info["sha"]
        result = RepoScan(ref, commit)
        siblings = [s for s in info.get("siblings") or [] if isinstance(s, dict) and isinstance(s.get("rfilename"), str)]
        todo: list[tuple[str, int | None]] = []
        for sibling in sorted(siblings, key=lambda s: s["rfilename"]):
            name = sibling["rfilename"]
            if include and not _included(name, include):
                result.skipped += 1
                continue
            result.paths.append(name)
            if not _safe_name(name):
                result.findings[name] = [Finding(DANGEROUS, "file name escapes the repository folder; not downloaded")]
                continue
            lfs = sibling.get("lfs")
            if isinstance(lfs, dict) and isinstance(lfs.get("sha256"), str):
                result.sha256[name] = lfs["sha256"].lower()
            size = sibling.get("size")
            todo.append((name, size if isinstance(size, int) and size >= 0 else None))
        with tempfile.TemporaryDirectory(prefix="modeloath-hf-", ignore_cleanup_errors=True) as tmp:
            _check_all(http, token, hub, ref, commit, todo, max_download, Path(tmp), result)
        return result
    finally:
        http.close()


def search_roots(model_type: str, limit: int = 100) -> list[str]:
    """The most downloaded models of one architecture that are not derived from another model."""
    hub = endpoint()
    http = _Http(find_token(), hub)
    try:
        url = f"{hub}/api/models?filter={quote(model_type, safe='')}&sort=downloads&direction=-1&limit={limit}&expand%5B%5D=tags"
        listing = http.get_json(url)
    finally:
        http.close()
    roots = []
    for model in listing if isinstance(listing, list) else []:
        repo = model.get("id") if isinstance(model, dict) else None
        tags = model.get("tags") if isinstance(model, dict) else None
        if not isinstance(repo, str) or not _safe_name(repo) or repo.count("/") != 1:
            continue
        if any(isinstance(t, str) and t.startswith("base_model:") for t in tags or []):
            continue  # a fine-tune, adapter, merge or quantization of something else
        roots.append(repo)
    return roots


@contextlib.contextmanager
def open_repo(target: str):
    """(label, {name: RemoteFile}) for every file of a Hub repository at one commit, read in ranges on demand."""
    ref = parse_target(target)
    hub = endpoint()
    http = _Http(find_token(), hub)
    try:
        info = http.get_json(_api_url(ref, hub), _label(ref))
        if not isinstance(info, dict) or not isinstance(info.get("sha"), str):
            raise HubError(f"{ref.display}: the Hub returned an unexpected listing")
        commit = info["sha"]
        files: dict[str, RemoteFile] = {}
        for sibling in info.get("siblings") or []:
            name = sibling.get("rfilename") if isinstance(sibling, dict) else None
            size = sibling.get("size") if isinstance(sibling, dict) else None
            if isinstance(name, str) and _safe_name(name) and isinstance(size, int) and size >= 0:
                files[name] = RemoteFile(http, _file_url(ref, hub, commit, name), name, size)
        yield f"hf://{ref.display}@{commit}", files
    finally:
        http.close()


def fetch(target: str, wanted, into: Path, max_bytes: int) -> tuple[str, list[str], list[str], int]:
    """Download the top-level files `wanted(name)` accepts from one commit of a Hub repository into `into`.

    Nothing is loaded: the bytes are written and, for large (LFS) files, checked against the SHA-256 the
    listing gives. Returns (hf://repo@commit, names downloaded, every top-level name, bytes downloaded).
    """
    ref = parse_target(target)
    hub = endpoint()
    http = _Http(find_token(), hub)
    try:
        info = http.get_json(_api_url(ref, hub), _label(ref))
        if not isinstance(info, dict) or not isinstance(info.get("sha"), str):
            raise HubError(f"{ref.display}: the Hub returned an unexpected listing")
        commit = info["sha"]
        listed, todo = [], []
        for sibling in info.get("siblings") or []:
            name = sibling.get("rfilename") if isinstance(sibling, dict) else None
            if not isinstance(name, str) or "/" in name or not _safe_name(name):
                continue
            listed.append(name)
            size = sibling.get("size")
            if not wanted(name):
                continue
            if not isinstance(size, int) or size < 0:
                raise HubError(f"{name}: the Hub listing gives no size")
            lfs = sibling.get("lfs")
            digest = lfs.get("sha256").lower() if isinstance(lfs, dict) and isinstance(lfs.get("sha256"), str) else None
            todo.append((name, size, digest))
        total = sum(size for _, size, _ in todo)
        if total > max_bytes:
            raise HubError(
                f"{ref.display}: its model files are {total / 1e9:.1f} GB, over the limit of {max_bytes / 1e9:.1f} GB "
                "(raise it with --max-download-gb)"
            )
        into.mkdir(parents=True, exist_ok=True)
        for name, size, digest in sorted(todo):
            dest = into / name
            _download(http, _file_url(ref, hub, commit, name), dest, size)
            if dest.stat().st_size != size:
                raise HubError(f"{name}: the Hub sent fewer bytes than the listing said")
            if _quarantined(dest):
                raise HubError(f"{name}: the antivirus on this computer blocked it as soon as it was downloaded")
            if digest is not None and sha256_file(dest) != digest:
                raise HubError(f"{name}: its SHA-256 is not the one the Hub lists; it was changed on the way")
        return f"hf://{ref.display}@{commit}", [n for n, _, _ in sorted(todo)], sorted(listed), total
    finally:
        http.close()


def _check_all(
    http: _Http,
    token: str | None,
    hub: str,
    ref: RepoRef,
    commit: str,
    todo: list[tuple[str, int | None]],
    max_download: int,
    tmp: Path,
    result: RepoScan,
) -> None:
    """Check files WORKERS at a time; results are merged in name order, so output never depends on timing."""
    local = threading.local()
    opened: list[_Http] = []
    guard = threading.Lock()

    def check(item: tuple[str, int | None]) -> tuple[list[Finding] | None, RepoScan]:
        name, size = item
        if not hasattr(local, "http"):
            local.http = _Http(token, hub)
            with guard:
                opened.append(local.http)
        part = RepoScan(ref, commit)
        found = _check_one(local.http, _file_url(ref, hub, commit, name), name, size, max_download, tmp, part)
        return found, part

    def merge(name: str, found: list[Finding] | None, part: RepoScan) -> None:
        result.downloaded_bytes += part.downloaded_bytes
        result.remote_bytes_read += part.remote_bytes_read
        result.not_checked += part.not_checked
        result.sha256.update(part.sha256)
        if found:
            result.findings[name] = found

    locked: list[str] = []
    if todo:
        # The first file alone: if the Hub refuses it, the repo is gated and nothing else is asked for.
        name, size = todo[0]
        part = RepoScan(ref, commit)
        try:
            found = _check_one(http, _file_url(ref, hub, commit, name), name, size, max_download, tmp, part)
            merge(name, found, part)
        except HubError as exc:
            if not exc.locked:
                raise
            locked = [n for n, _ in todo]
    if not locked and len(todo) > 1:
        try:
            with ThreadPoolExecutor(WORKERS) as pool:
                futures = [pool.submit(check, item) for item in todo[1:]]
                try:
                    for (name, _), future in zip(todo[1:], futures, strict=True):
                        try:
                            merge(name, *future.result())
                        except HubError as exc:
                            if not exc.locked:
                                raise
                            locked.append(name)
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
        finally:
            for conn in opened:
                conn.close()
    if locked:
        result.findings[locked[0]] = [
            Finding(
                WARNING,
                f"{len(locked)} file(s) could not be checked: the repository is private or gated: "
                "accept its terms on the Hub and set HF_TOKEN (or run `hf auth login`)",
            )
        ]


def _check_one(
    http: _Http, url: str, name: str, size: int | None, max_download: int, tmp: Path, result: RepoScan
) -> list[Finding] | None:
    from .ai import scan_file, scan_in_parts

    try:
        if size is not None and size <= max_download:
            local = tmp / name
            _download(http, url, local, size)
            result.downloaded_bytes += size
            if _quarantined(local):
                return [Finding(DANGEROUS, "the antivirus on this computer blocked this file as soon as it was downloaded")]
            found = scan_file(local, name)
            result.sha256[name] = sha256_file(local)
            with contextlib.suppress(OSError):
                local.unlink()
            return found
        if size:
            remote = RemoteFile(http, url, name, size)
            found = scan_in_parts(remote, name)
            result.remote_bytes_read += remote.bytes_read
            if found is not None:
                return found
        result.not_checked.append((name, size))
        return None
    except HubError as exc:
        if exc.locked:
            raise
        return [Finding(WARNING, f"could not be checked: {exc}")]


def human(size: int | None) -> str:
    if size is None:
        return "an unknown size"
    for unit in ("bytes", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "bytes" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


# ----------------------------------------------------------------- local cache


def cache_candidates(explicit: str | None = None) -> list[Path]:
    """Where the Hugging Face cache may be, most specific first."""
    if explicit:
        return [Path(explicit)]
    found: list[Path] = []
    if os.environ.get("HF_HUB_CACHE"):
        found.append(Path(os.environ["HF_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        found.append(Path(os.environ["HF_HOME"]) / "hub")
    if os.environ.get("XDG_CACHE_HOME"):
        found.append(Path(os.environ["XDG_CACHE_HOME"]) / "huggingface" / "hub")
    found.append(Path.home() / ".cache" / "huggingface" / "hub")
    return list(dict.fromkeys(found))


def cache_dir(explicit: str | None = None) -> Path:
    candidates = cache_candidates(explicit)
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    tried = ", ".join(str(c) for c in candidates)
    raise ModelOathError(f"no Hugging Face cache at {tried} (set HF_HUB_CACHE or pass the folder to --hf-cache)")


@dataclass
class CacheScan:
    root: Path
    repos: list[str] = field(default_factory=list)
    paths: list[str] = field(default_factory=list)
    findings: dict[str, list[Finding]] = field(default_factory=dict)
    files: dict[str, Path] = field(default_factory=dict)  # shown name -> the blob on disk


def _repo_label(folder: str) -> str | None:
    kind, sep, rest = folder.partition("--")
    if not sep or kind not in CACHE_KINDS or not rest:
        return None
    name = rest.replace("--", "/")
    return name if kind == "models" else f"{kind}/{name}"


def scan_cache(explicit: str | None = None) -> CacheScan:
    """Every snapshot in the Hugging Face cache, each blob checked once.

    Snapshot files are links into the repository's blobs folder. A link that
    points anywhere else is reported and not followed.
    """

    root = cache_dir(explicit)
    result = CacheScan(root)
    seen: dict[str, list[Finding]] = {}
    for repo_dir in sorted(root.iterdir()):
        label = _repo_label(repo_dir.name)
        snapshots = repo_dir / "snapshots"
        if label is None or not snapshots.is_dir():
            continue
        result.repos.append(label)
        blobs = (repo_dir / "blobs").resolve()
        for snap in sorted(p for p in snapshots.iterdir() if p.is_dir()):
            for dirpath, dirnames, filenames in os.walk(snap):
                dirnames.sort()
                for filename in sorted(filenames):
                    path = Path(dirpath) / filename
                    rel = path.relative_to(snap).as_posix()
                    shown = f"{label}@{snap.name[:10]}/{rel}"
                    result.paths.append(shown)
                    if path.is_symlink():
                        real = path.resolve()
                        if blobs not in real.parents:
                            result.findings[shown] = [
                                Finding(DANGEROUS, "link points outside this repository's cache; not followed")
                            ]
                            continue
                    else:
                        real = path.resolve()
                    key = str(real)
                    result.files[shown] = real
                    if key not in seen:
                        seen[key] = scancache.scan_file(real, rel)
                    if seen[key]:
                        result.findings[shown] = seen[key]
    return result

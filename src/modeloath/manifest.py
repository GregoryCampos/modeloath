"""Building, signing and reading manifests.

A manifest lists every file of a dataset or model directory with its SHA-256,
size, kind and safety findings, plus a Merkle root over all files. It is
wrapped in an envelope that carries a signature over the manifest's
canonical JSON bytes: Ed25519, or a Sigstore bundle for keyless signing.
"""

from __future__ import annotations

import fnmatch
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .ai import DANGEROUS, classify, safetensors_layout, scan_file
from .errors import DangerousContentError, ManifestError
from .hashing import digest_file, digest_regions, hmac_key_id
from .merkle import leaf_hash, merkle_root
from .signing import Signer, as_signer, canonical_json  # noqa: F401  (re-exported)

MANIFEST_NAME = "modeloath.manifest.json"
# Written by modeloath before it was renamed (<= 0.2, as "modelseal"); still found and verified.
LEGACY_MANIFEST_NAMES = ("modelseal.manifest.json",)
MANIFEST_NAMES = (MANIFEST_NAME, *LEGACY_MANIFEST_NAMES)
SCHEMA_VERSION = 2
# Co-signatures sit next to the signature, outside the signed manifest; a
# small cap keeps a hostile envelope from making verify check thousands.
MAX_COSIGNATURES = 8
SUPPORTED_SCHEMAS = (1, 2)
DEFAULT_CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB
DIGEST_FIELDS = ("sha256", "hmac_sha256")


@dataclass
class Listing:
    files: list[str]
    symlinks: list[str]


def is_safe_relpath(path: str) -> bool:
    """Relative POSIX path with no traversal, drive letters, NUL or empty parts."""
    if not path or "\\" in path or ":" in path or "\x00" in path or path.startswith("/"):
        return False
    return all(part not in ("", ".", "..") for part in path.split("/"))


_REPARSE_POINT = 0x400  # FILE_ATTRIBUTE_REPARSE_POINT: symlinks, junctions, mount points


def _is_link(path: Path) -> bool:
    if path.is_symlink():
        return True
    # Windows junctions are not symlinks to Python; Path.is_junction only
    # exists from 3.12, so read the reparse-point attribute directly.
    try:
        attributes = getattr(os.lstat(path), "st_file_attributes", 0)
    except OSError:
        return False
    return bool(attributes & _REPARSE_POINT)


def _relative_inside(path: str | Path | None, root: Path) -> str | None:
    """path relative to root (POSIX), or None when it is not inside root."""
    if path is None:
        return None
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except (ValueError, OSError):
        return None


def default_manifest_path(root: str | Path) -> Path:
    """<root>/modeloath.manifest.json, or a manifest written under the old name if only that exists."""
    root = Path(root)
    for name in MANIFEST_NAMES:
        if (root / name).is_file():
            return root / name
    return root / MANIFEST_NAME


def list_files(root: str | Path, exclude: Sequence[str] = (), manifest_path: str | Path | None = None) -> Listing:
    """Every regular file under root (sorted, POSIX-style relative paths).

    Symlinks and junctions are never followed: they are returned apart so the
    caller can refuse them, since they could point outside the directory.
    manifest_path is the manifest in use (default: <root>/modeloath.manifest.json,
    or the legacy name if only that exists). Only that one file is left out:
    any other file that merely has a manifest's name is listed like the rest,
    so nobody can hide a payload by naming it "modeloath.manifest.json".
    """
    root = Path(root)
    skip = _relative_inside(default_manifest_path(root) if manifest_path is None else manifest_path, root)
    files: list[str] = []
    links: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        for name in list(dirnames):
            if _is_link(current / name):
                links.append((current / name).relative_to(root).as_posix())
                dirnames.remove(name)
        for name in filenames:
            path = current / name
            rel = path.relative_to(root).as_posix()
            if rel == skip or any(fnmatch.fnmatchcase(rel, p) for p in exclude):
                continue
            if _is_link(path):
                links.append(rel)
            else:
                files.append(rel)
    return Listing(sorted(files), sorted(links))


def compute_merkle_root(entries: Sequence[dict[str, Any]]) -> str:
    ordered = sorted(entries, key=lambda e: e["path"])
    return merkle_root([leaf_hash(e["path"], entry_digest(e)) for e in ordered])


def entry_digest(entry: dict[str, Any]) -> str:
    """The digest a file entry is checked against: plain SHA-256 or HMAC-SHA256."""
    return entry["hmac_sha256"] if "hmac_sha256" in entry else entry["sha256"]


def matches_any(path: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(path, p) for p in patterns)


def _tensor_layout(path: Path, rel: str) -> list[tuple[str, int, int]] | None:
    """Regions to hash separately: the header and every tensor of a safetensors file."""
    if not rel.lower().endswith(".safetensors"):
        return None
    return safetensors_layout(path)


def build_manifest(
    root: str | Path,
    exclude: Sequence[str] = (),
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    sensitive: Sequence[str] = (),
    hmac_key: bytes | None = None,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Describe every file under root.

    Valid safetensors files also get one SHA-256 per tensor; other files
    larger than chunk_size get one SHA-256 per chunk, so a later verification
    can tell what changed (chunk_size 0 disables both).
    Files matching a sensitive pattern get an HMAC-SHA256 under hmac_key
    instead of a plain SHA-256: a small, predictable file (an ID, a secret)
    cannot then be recovered from its digest by trying candidates.
    """
    root = Path(root)
    if not root.is_dir():
        raise ManifestError(f"{root} is not a directory")
    if chunk_size < 0:
        raise ManifestError("chunk size must be >= 0")
    if sensitive and hmac_key is None:
        raise ManifestError("sensitive files need an HMAC key")
    listing = list_files(root, exclude, root / MANIFEST_NAME if manifest_path is None else manifest_path)
    if listing.symlinks:
        raise ManifestError("symlinks are not allowed: " + ", ".join(listing.symlinks))

    entries: list[dict[str, Any]] = []
    for rel in listing.files:
        if not is_safe_relpath(rel):
            raise ManifestError(f"unsupported file name: {rel!r}")
        path = root / rel
        size = path.stat().st_size
        entry: dict[str, Any] = {"path": rel, "size": size, "kind": classify(rel)}
        if matches_any(rel, sensitive):
            entry["hmac_sha256"] = digest_file(path, hmac_key=hmac_key).digest
        elif chunk_size and (layout := _tensor_layout(path, rel)) is not None:
            # A hash per tensor says exactly which weights changed, which
            # fixed-size chunks cannot (a chunk may straddle tensors).
            entry["sha256"], entry["tensors"] = digest_regions(path, layout)
        else:
            chunked = bool(chunk_size) and size > chunk_size
            result = digest_file(path, chunk_size if chunked else 0)
            entry["sha256"] = result.digest
            if chunked:
                entry["chunks"] = result.chunks
        findings = scan_file(path, rel)
        if "hmac_sha256" in entry:
            # A sensitive file is already known to hold personal data, and the
            # manifest is shared: don't record what kind or how much.
            findings = [f for f in findings if not f.message.startswith("contains ")]
        entry["findings"] = [f.to_dict() for f in findings]
        entries.append(entry)

    return {
        "schema": SCHEMA_VERSION,
        "tool": f"modeloath {__version__}",
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "exclude": list(exclude),
        "sensitive": list(sensitive),
        "hmac_key_id": hmac_key_id(hmac_key) if sensitive else None,
        "chunk_size": chunk_size,
        "file_count": len(entries),
        "total_bytes": sum(e["size"] for e in entries),
        "merkle_root": compute_merkle_root(entries),
        "files": entries,
    }


def dangerous_files(manifest: dict[str, Any]) -> list[str]:
    return [e["path"] for e in manifest["files"] if any(f["severity"] == DANGEROUS for f in e["findings"])]


def seal_directory(
    root: str | Path,
    signer: Signer | Any,
    exclude: Sequence[str] = (),
    allow_dangerous: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    sensitive: Sequence[str] = (),
    hmac_key: bytes | None = None,
    manifest_path: str | Path | None = None,
    cosigners: Sequence[Signer | Any] = (),
) -> dict[str, Any]:
    """Build the manifest for root and return it signed, inside an envelope.

    signer is an Ed25519 private key or any Signer (e.g. Sigstore keyless).
    Each of cosigners adds a co-signature of the same manifest, for example a
    post-quantum hybrid key next to a Sigstore signature.
    """
    manifest = build_manifest(root, exclude, chunk_size, sensitive, hmac_key, manifest_path)
    flagged = dangerous_files(manifest)
    if flagged and not allow_dangerous:
        raise DangerousContentError("refusing to seal files that can run code when loaded: " + ", ".join(flagged))
    envelope: dict[str, Any] = {"manifest": manifest, "signature": as_signer(signer).sign_block(manifest)}
    if cosigners:
        envelope["cosignatures"] = [as_signer(c).sign_block(manifest) for c in cosigners]
    return envelope


def write_envelope(path: str | Path, envelope: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(envelope, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_envelope(path: str | Path) -> dict[str, Any]:
    try:
        envelope = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ManifestError(f"manifest not found: {path}") from exc
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ManifestError(f"cannot read manifest {path}: {type(exc).__name__}") from exc

    if not isinstance(envelope, dict):
        raise ManifestError("manifest envelope must be a JSON object")
    manifest = envelope.get("manifest")
    signature = envelope.get("signature")
    if not isinstance(manifest, dict) or not isinstance(signature, dict):
        raise ManifestError("manifest envelope needs 'manifest' and 'signature' objects")
    cosignatures = envelope.get("cosignatures", [])
    if not (
        isinstance(cosignatures, list)
        and len(cosignatures) <= MAX_COSIGNATURES
        and all(isinstance(c, dict) for c in cosignatures)
    ):
        raise ManifestError(f"'cosignatures' must be a list of at most {MAX_COSIGNATURES} signature objects")
    if not isinstance(manifest.get("files"), list):
        raise ManifestError("manifest has no 'files' list")
    for entry in manifest["files"]:
        if not (
            isinstance(entry, dict)
            and isinstance(entry.get("path"), str)
            and sum(isinstance(entry.get(f), str) for f in DIGEST_FIELDS) == 1
            and isinstance(entry.get("size"), int)
            and isinstance(entry.get("findings", []), list)
            and (
                entry.get("chunks") is None
                or (isinstance(entry["chunks"], list) and all(isinstance(c, str) for c in entry["chunks"]))
            )
            and (
                entry.get("tensors") is None
                or (
                    isinstance(entry["tensors"], dict)
                    and all(isinstance(k, str) and isinstance(v, str) for k, v in entry["tensors"].items())
                )
            )
        ):
            raise ManifestError(f"malformed file entry in manifest: {entry!r}")
    return envelope

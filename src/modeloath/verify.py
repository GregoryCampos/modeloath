"""Verifying a directory against a signed manifest."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .ai import safetensors_layout
from .findings import printable
from .freshness import Freshness, remember
from .freshness import check as check_freshness
from .hashing import digest_file, digest_regions, hmac_key_id
from .hybrid import is_post_quantum
from .manifest import (
    SUPPORTED_SCHEMAS,
    compute_merkle_root,
    entry_digest,
    is_safe_relpath,
    list_files,
)
from .signing import Trust, as_trust

_HEX64 = re.compile(r"[0-9a-f]{64}")


@dataclass
class VerifyReport:
    signature_valid: bool = False
    # Who signed, as established by the trust check: set only when the
    # signature is valid. claimed_signer is what the manifest *says*; it is
    # attacker-controlled and only ever shown labelled as unverified.
    signer_key_id: str | None = None
    claimed_signer: str | None = None
    trusted_key_id: str | None = None
    signature_error: str | None = None
    # Set when a co-signer was required (e.g. a hybrid key next to Sigstore)
    # and one of the envelope's co-signatures is valid for it.
    cosigner_key_id: str | None = None
    # True when a valid, trusted signature is post-quantum (hybrid).
    post_quantum: bool = False
    files_checked: int = 0
    modified: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    # Files on disk that the signed exclude patterns leave out of the seal:
    # not a failure (the approver chose it), but never silent.
    excluded: list[str] = field(default_factory=list)
    findings: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    # For modified files sealed with chunk hashes: which chunks, bytes and
    # (for safetensors) which tensors changed.
    chunk_changes: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Set only when a freshness policy was asked for (max age, no rollback).
    freshness_checked: bool = False
    created_at: str | None = None
    freshness_errors: list[str] = field(default_factory=list)
    freshness_notes: list[str] = field(default_factory=list)

    @property
    def integrity_ok(self) -> bool:
        return not (self.modified or self.added or self.removed or self.errors)

    @property
    def fresh_ok(self) -> bool:
        return not self.freshness_errors

    @property
    def ok(self) -> bool:
        return self.signature_valid and self.integrity_ok and self.fresh_ok

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.update(integrity_ok=self.integrity_ok, fresh_ok=self.fresh_ok, ok=self.ok)
        return data


def _check_cosignature(envelope: dict[str, Any], trust: Trust) -> str | None:
    """None when one of the envelope's co-signatures is valid for trust, else the reason."""
    cosignatures = envelope.get("cosignatures") or []
    if not cosignatures:
        return f"a co-signature by {trust.trusted_id} is required, but the manifest has none"
    reasons = [trust.check(block, envelope["manifest"]) for block in cosignatures]
    if any(reason is None for reason in reasons):
        return None
    return f"no co-signature is valid for {trust.trusted_id}: " + "; ".join(r for r in reasons if r)


def _check_signature(
    envelope: dict[str, Any],
    trust: Trust,
    report: VerifyReport,
    cosign_trust: Trust | None = None,
    require_pq: bool = False,
) -> None:
    claimed = trust.signer_id(envelope["signature"])
    report.claimed_signer = printable(claimed, keep_newlines=False)[:200] if claimed is not None else None
    report.trusted_key_id = trust.trusted_id
    error = trust.check(envelope["signature"], envelope["manifest"])
    post_quantum = error is None and is_post_quantum(trust)
    if error is None and cosign_trust is not None:
        error = _check_cosignature(envelope, cosign_trust)
        if error is None:
            report.cosigner_key_id = cosign_trust.trusted_id
            post_quantum = post_quantum or is_post_quantum(cosign_trust)
    if error is None and require_pq and not post_quantum:
        error = (
            "a post-quantum signature is required (--require-pq), but no trusted key is a hybrid key: "
            "verify with a hybrid --pubkey, or a hybrid --cosign-pubkey next to Sigstore"
        )
    report.signature_error = error
    report.signature_valid = error is None
    report.post_quantum = report.signature_valid and post_quantum
    report.signer_key_id = trust.trusted_id if report.signature_valid else None


def _merge_ranges(indices: list[int], chunk_size: int, file_size: int) -> list[list[int]]:
    """Consecutive chunk indices -> [start, end) byte ranges, clipped to the file."""
    ranges: list[list[int]] = []
    for i in indices:
        start, end = i * chunk_size, min((i + 1) * chunk_size, file_size)
        if ranges and ranges[-1][1] == start:
            ranges[-1][1] = end
        else:
            ranges.append([start, end])
    return ranges


def locate_changes(file_path: Path, entry: dict[str, Any], chunk_size: int, current_chunks: list[str]) -> dict[str, Any]:
    """Compare chunk hashes and say where the file differs from the sealed one."""
    sealed = entry["chunks"]
    changed = [
        i
        for i in range(max(len(sealed), len(current_chunks)))
        if i >= len(sealed) or i >= len(current_chunks) or sealed[i] != current_chunks[i]
    ]
    size = file_path.stat().st_size
    result: dict[str, Any] = {
        "chunks": changed,
        "total_chunks": len(sealed),
        "byte_ranges": _merge_ranges([i for i in changed if i < len(current_chunks)], chunk_size, size),
    }
    if len(current_chunks) != len(sealed):
        result["size_changed"] = {"sealed": entry["size"], "current": size}
    if file_path.suffix.lower() == ".safetensors":
        layout = safetensors_layout(file_path)
        if layout is None:
            result["tensors"] = ["<file is no longer valid safetensors>"]
        else:
            result["tensors"] = [
                name
                for name, start, end in layout
                if any(start < r_end and r_start < end for r_start, r_end in result["byte_ranges"])
            ]
    return result


def locate_tensor_changes(file_path: Path, entry: dict[str, Any]) -> tuple[bool, dict[str, Any] | None]:
    """Re-hash every tensor of a safetensors file and name exactly the ones that changed."""
    sealed: dict[str, str] = entry["tensors"]
    size = file_path.stat().st_size
    layout = safetensors_layout(file_path)
    where: dict[str, Any] = {"total_tensors": len(sealed), "exact": True}
    if size != entry["size"]:
        where["size_changed"] = {"sealed": entry["size"], "current": size}
    if layout is None:
        where["tensors"] = ["<file is no longer valid safetensors>"]
        return False, where
    digest, current = digest_regions(file_path, layout)
    if digest == entry["sha256"] and size == entry["size"]:
        return True, None
    changed = [name for name in sealed if name in current and current[name] != sealed[name]]
    changed += [f"{name} (removed)" for name in sealed if name not in current]
    changed += [f"{name} (new)" for name in current if name not in sealed]
    where["tensors"] = changed or ["<bytes outside every tensor>"]
    return False, where


def check_file(
    file_path: Path, entry: dict[str, Any], chunk_size: int, hmac_key: bytes | None
) -> tuple[bool, dict[str, Any] | None]:
    """(matches, where it changed). Size is compared first to skip hashing when possible."""
    if isinstance(entry.get("tensors"), dict) and "sha256" in entry:
        return locate_tensor_changes(file_path, entry)
    chunked = bool(entry.get("chunks")) and chunk_size > 0
    if "hmac_sha256" in entry:
        if file_path.stat().st_size != entry["size"]:
            return False, None
        return digest_file(file_path, hmac_key=hmac_key).digest == entry["hmac_sha256"], None
    if not chunked:
        if file_path.stat().st_size != entry["size"]:
            return False, None
        return digest_file(file_path).digest == entry["sha256"], None
    result = digest_file(file_path, chunk_size)
    if result.digest == entry["sha256"] and file_path.stat().st_size == entry["size"]:
        return True, None
    return False, locate_changes(file_path, entry, chunk_size, result.chunks or [])


def verify_directory(
    root: str | Path,
    envelope: dict[str, Any],
    trust: Trust | Any,
    hmac_key: bytes | None = None,
    manifest_path: str | Path | None = None,
    freshness: Freshness | None = None,
    cosign_trust: Trust | Any | None = None,
    require_pq: bool = False,
) -> VerifyReport:
    """Check authenticity (signature) and integrity (every byte of every file).

    trust is the approver's Ed25519 public key, or any Trust policy (e.g. a
    Sigstore identity that must have signed). freshness can also refuse a
    manifest that is too old, or older than one accepted before (rollback);
    an accepted manifest is then remembered.

    cosign_trust additionally demands a valid co-signature from that key (for
    example a post-quantum hybrid key next to a Sigstore signature), and
    require_pq demands that at least one trusted signature is post-quantum.
    """
    root = Path(root)
    report = VerifyReport()
    _check_signature(envelope, as_trust(trust), report, as_trust(cosign_trust) if cosign_trust is not None else None, require_pq)
    fresh = None
    if freshness is not None and freshness.active:
        fresh = check_freshness(envelope["manifest"], freshness, report.signer_key_id, root)
        report.freshness_checked = True
        report.created_at = fresh.created_at
        report.freshness_errors, report.freshness_notes = fresh.errors, fresh.notes

    manifest = envelope["manifest"]
    if manifest.get("schema") not in SUPPORTED_SCHEMAS:
        report.errors.append(f"unsupported manifest schema: {manifest.get('schema')!r}")
        return report
    chunk_size = manifest.get("chunk_size") or 0

    # Validate entries even when signed: the signer's key may be trusted
    # while the tool that produced the manifest was not.
    expected: dict[str, dict[str, Any]] = {}
    for entry in manifest["files"]:
        path = entry["path"]
        if not is_safe_relpath(path):
            report.errors.append(f"unsafe path in manifest: {path!r}")
        elif path in expected:
            report.errors.append(f"duplicate path in manifest: {path!r}")
        elif not _HEX64.fullmatch(entry_digest(entry)):
            report.errors.append(f"invalid digest for {path!r}")
        else:
            expected[path] = entry
    if len(expected) == len(manifest["files"]) and compute_merkle_root(manifest["files"]) != manifest.get("merkle_root"):
        report.errors.append("merkle root does not match the file list")

    # Sensitive files can only be checked with the same secret HMAC key.
    keyed = [p for p, e in expected.items() if "hmac_sha256" in e]
    keyed_checkable = True
    if keyed:
        if hmac_key is None:
            report.errors.append(f"{len(keyed)} sensitive file(s) need the HMAC key to be verified (--hmac-key)")
            keyed_checkable = False
        elif hmac_key_id(hmac_key) != manifest.get("hmac_key_id"):
            report.errors.append(f"HMAC key {hmac_key_id(hmac_key)} is not the one used to seal ({manifest.get('hmac_key_id')})")
            keyed_checkable = False

    # Exclusions come only from the signed manifest, never from the caller,
    # so nobody can hide a file from verification by passing --exclude.
    listing = list_files(root, manifest.get("exclude", []), manifest_path)
    for link in listing.symlinks:
        report.errors.append(f"symlink not allowed: {link}")

    on_disk = set(listing.files)
    if manifest.get("exclude"):
        report.excluded = sorted(set(list_files(root, (), manifest_path).files) - on_disk)
    report.removed = sorted(set(expected) - on_disk)
    report.added = sorted(on_disk - set(expected))
    for path in sorted(set(expected) & on_disk):
        entry = expected[path]
        if "hmac_sha256" in entry and not keyed_checkable:
            continue
        report.files_checked += 1
        matches, where = check_file(root / path, entry, chunk_size, hmac_key)
        if not matches:
            report.modified.append(path)
            if where:
                report.chunk_changes[path] = where

    report.findings = {e["path"]: e["findings"] for e in expected.values() if e.get("findings")}
    if fresh is not None and report.ok and report.signer_key_id is not None:
        remember(envelope["manifest"], fresh, freshness, report.signer_key_id, root)  # type: ignore[arg-type]
    return report

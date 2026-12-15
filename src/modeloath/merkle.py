"""Merkle tree over (path, file hash) leaves.

Follows the RFC 6962 (Certificate Transparency) construction: leaves and
internal nodes get different one-byte prefixes, so a leaf can never be
passed off as an internal node (second-preimage protection).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

LEAF_PREFIX = b"\x00"
NODE_PREFIX = b"\x01"

_HEX64 = re.compile(r"[0-9a-f]{64}")


def leaf_hash(path: str, sha256_hex: str) -> bytes:
    # The digest is always 32 bytes and the path never holds a NUL, so
    # path + NUL + digest reads back one way only. Both are checked here
    # rather than trusted to the caller: bytes.fromhex alone would take any
    # length, upper case and whitespace.
    if "\x00" in path:
        raise ValueError(f"NUL in leaf path: {path!r}")
    if not _HEX64.fullmatch(sha256_hex):
        raise ValueError(f"leaf digest is not 64 lowercase hex characters: {sha256_hex!r}")
    return hashlib.sha256(LEAF_PREFIX + path.encode("utf-8") + b"\x00" + bytes.fromhex(sha256_hex)).digest()


def _node(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(NODE_PREFIX + left + right).digest()


def _root(leaves: Sequence[bytes]) -> bytes:
    n = len(leaves)
    if n == 1:
        return leaves[0]
    # Split at the largest power of two strictly smaller than n.
    k = 1 << ((n - 1).bit_length() - 1)
    return _node(_root(leaves[:k]), _root(leaves[k:]))


def merkle_root(leaves: Sequence[bytes]) -> str:
    if not leaves:
        return hashlib.sha256(b"").hexdigest()
    return _root(leaves).hex()

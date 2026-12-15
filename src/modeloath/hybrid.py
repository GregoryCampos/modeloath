"""Hybrid post-quantum signatures: Ed25519 + ML-DSA-65, both must verify.

Ed25519 and Sigstore's ECDSA can be broken by a large enough quantum computer
(Shor's algorithm): whoever had one could forge a manifest that verifies. A
hybrid key pairs Ed25519 with ML-DSA-65 (NIST FIPS 204) and a signature is
valid only when *both* halves verify, so it holds as long as either algorithm
does: Ed25519 covers a flaw in the young ML-DSA, ML-DSA covers a quantum
computer.

Neither half can be lifted out and reused on its own:

- the Ed25519 half signs a domain-separated message (HYBRID_DOMAIN + payload),
  never the bare payload, so it is not a valid plain Ed25519 signature;
- the ML-DSA half signs with a fixed FIPS 204 context string (MLDSA_CONTEXT),
  so a signature made by the same key for another program does not verify.

A hybrid key is one file holding two PEM blocks (Ed25519 first, then
ML-DSA-65), so --key and --pubkey still take a single path. ML-DSA needs
cryptography 48 or newer: pip install "modeloath[pq]".
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from .errors import KeyLoadError, ModelOathError
from .findings import printable
from .signing import Ed25519Signer, Ed25519Trust, Signer, Trust, canonical_json, load_private_key, load_public_key

HYBRID_ALGORITHM = "ed25519+ml-dsa-65"
# What the Ed25519 half signs before the payload, so it cannot be presented
# as a plain Ed25519 signature of the same manifest (a downgrade by stripping).
HYBRID_DOMAIN = b"modeloath hybrid signature v1\x00"
# FIPS 204 context string for the ML-DSA half.
MLDSA_CONTEXT = b"modeloath/v1"
INSTALL_HINT = 'post-quantum keys need cryptography 48 or newer: pip install "modeloath[pq]"'

_PEM_BLOCK = re.compile(rb"-----BEGIN ([A-Z0-9 ]+)-----.+?-----END \1-----\r?\n?", re.DOTALL)


class PostQuantumUnavailable(ModelOathError):
    """The installed cryptography has no ML-DSA (too old, or its OpenSSL lacks it)."""


def _mldsa() -> Any:
    """The cryptography ML-DSA module, or a clear error when it is missing."""
    try:
        from cryptography.hazmat.primitives.asymmetric import mldsa
    except ImportError as exc:
        raise PostQuantumUnavailable(INSTALL_HINT) from exc
    return mldsa


def pq_available() -> bool:
    """True when ML-DSA-65 keys can be generated and used here."""
    try:
        _mldsa().MLDSA65PrivateKey.generate()
    except (PostQuantumUnavailable, UnsupportedAlgorithm):
        return False
    return True


@dataclass(frozen=True)
class HybridPublicKey:
    ed25519: Ed25519PublicKey
    mldsa: Any  # MLDSA65PublicKey

    def raw(self) -> tuple[bytes, bytes]:
        ed = self.ed25519.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        pq = self.mldsa.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        return ed, pq


@dataclass(frozen=True)
class HybridPrivateKey:
    ed25519: Ed25519PrivateKey
    mldsa: Any  # MLDSA65PrivateKey

    def public_key(self) -> HybridPublicKey:
        return HybridPublicKey(self.ed25519.public_key(), self.mldsa.public_key())


def generate_hybrid_key() -> HybridPrivateKey:
    try:
        pq = _mldsa().MLDSA65PrivateKey.generate()
    except UnsupportedAlgorithm as exc:
        raise PostQuantumUnavailable(f"this cryptography build has no ML-DSA ({exc}); {INSTALL_HINT}") from exc
    return HybridPrivateKey(Ed25519PrivateKey.generate(), pq)


def hybrid_key_id(public_key: HybridPublicKey) -> str:
    """Covers both public keys: swapping either half gives another id."""
    ed, pq = public_key.raw()
    return hashlib.sha256(HYBRID_ALGORITHM.encode("ascii") + b"\x00" + ed + pq).hexdigest()[:16]


# --------------------------------------------------------------------------
# key files: two PEM blocks in one file
# --------------------------------------------------------------------------


def pem_blocks(data: bytes) -> list[bytes]:
    return [m.group(0) for m in _PEM_BLOCK.finditer(data)]


def save_hybrid_private_key(key: HybridPrivateKey, path: str | Path, passphrase: bytes | None) -> None:
    encryption = serialization.BestAvailableEncryption(passphrase) if passphrase else serialization.NoEncryption()
    pem = b"".join(
        k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, encryption)
        for k in (key.ed25519, key.mldsa)
    )
    # Owner-only permissions (effective on POSIX); never overwrite.
    fd = os.open(Path(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(pem)


def save_hybrid_public_key(key: HybridPublicKey, path: str | Path) -> None:
    pem = b"".join(
        k.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        for k in (key.ed25519, key.mldsa)
    )
    Path(path).write_bytes(pem)


def _read(path: str | Path, kind: str) -> bytes:
    try:
        return Path(path).read_bytes()
    except OSError as exc:
        raise KeyLoadError(f"cannot load {kind} key {path}: {exc}") from exc


def _split_pair(path: str | Path, keys: list[Any], ed_type: type, pq_name: str) -> tuple[Any, Any]:
    mldsa = _mldsa()
    if len(keys) != 2 or not isinstance(keys[0], ed_type) or not isinstance(keys[1], getattr(mldsa, pq_name)):
        raise KeyLoadError(f"{path} is not a hybrid key: expected an Ed25519 key followed by an ML-DSA-65 key")
    return keys[0], keys[1]


def _load_private_blocks(path: str | Path, blocks: list[bytes], passphrase: bytes | None) -> list[Any]:
    keys = []
    for block in blocks:
        try:
            keys.append(serialization.load_pem_private_key(block, password=passphrase))
        except UnsupportedAlgorithm as exc:
            raise PostQuantumUnavailable(f"cannot load {path}: this cryptography build has no ML-DSA; {INSTALL_HINT}") from exc
        except (ValueError, TypeError) as exc:
            raise KeyLoadError(f"cannot load private key {path}: {exc}") from exc
    return keys


def _load_public_blocks(path: str | Path, blocks: list[bytes]) -> list[Any]:
    keys = []
    for block in blocks:
        try:
            keys.append(serialization.load_pem_public_key(block))
        except UnsupportedAlgorithm as exc:
            raise PostQuantumUnavailable(f"cannot load {path}: this cryptography build has no ML-DSA; {INSTALL_HINT}") from exc
        except ValueError as exc:
            raise KeyLoadError(f"cannot load public key {path}: {exc}") from exc
    return keys


def load_hybrid_private_key(path: str | Path, passphrase: bytes | None) -> HybridPrivateKey:
    keys = _load_private_blocks(path, pem_blocks(_read(path, "private")), passphrase)
    return HybridPrivateKey(*_split_pair(path, keys, Ed25519PrivateKey, "MLDSA65PrivateKey"))


def load_hybrid_public_key(path: str | Path) -> HybridPublicKey:
    keys = _load_public_blocks(path, pem_blocks(_read(path, "public")))
    return HybridPublicKey(*_split_pair(path, keys, Ed25519PublicKey, "MLDSA65PublicKey"))


def is_hybrid_key_file(path: str | Path, kind: str = "public") -> bool:
    """A key file with more than one PEM block is read as a hybrid key."""
    return len(pem_blocks(_read(path, kind))) > 1


def load_signer(path: str | Path, passphrase: bytes | None) -> Signer:
    """An Ed25519 or hybrid signer, depending on what the key file holds."""
    if is_hybrid_key_file(path, "private"):
        return HybridSigner(load_hybrid_private_key(path, passphrase))
    return Ed25519Signer(load_private_key(path, passphrase))


def load_trust(path: str | Path) -> Trust:
    """An Ed25519 or hybrid trust policy, depending on what the key file holds."""
    if is_hybrid_key_file(path):
        return HybridTrust(load_hybrid_public_key(path))
    return Ed25519Trust(load_public_key(path))


# --------------------------------------------------------------------------
# signing and checking
# --------------------------------------------------------------------------


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def hybrid_signature_block(key: HybridPrivateKey, payload: Any) -> dict[str, str]:
    message = canonical_json(payload)
    return {
        "algorithm": HYBRID_ALGORITHM,
        "key_id": hybrid_key_id(key.public_key()),
        "value": _b64(key.ed25519.sign(HYBRID_DOMAIN + message)),
        "pq_value": _b64(key.mldsa.sign(message, MLDSA_CONTEXT)),
    }


def _decode(block: dict[str, Any], field: str) -> bytes | None:
    value = block.get(field)
    if not isinstance(value, str):
        return None
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        return None


def check_hybrid_block(block: Any, public_key: HybridPublicKey, payload: Any) -> str | None:
    """None when both halves are valid signatures of payload by public_key, else the reason."""
    if not isinstance(block, dict):
        return "signature block is missing"
    if block.get("algorithm") != HYBRID_ALGORITHM:
        # Also the downgrade case: an Ed25519-only (or Sigstore) signature
        # is refused when a hybrid key is required.
        algorithm = printable(block.get("algorithm"), keep_newlines=False)[:80]
        return f"a post-quantum hybrid signature ({HYBRID_ALGORITHM}) is required, but the manifest is signed with {algorithm}"
    trusted = hybrid_key_id(public_key)
    if block.get("key_id") != trusted:
        named = printable(block.get("key_id"), keep_newlines=False)[:80]
        return f"the manifest names key {named}, but the trusted key is {trusted}"
    ed_sig, pq_sig = _decode(block, "value"), _decode(block, "pq_value")
    if ed_sig is None or pq_sig is None:
        return "hybrid signature needs both an Ed25519 value and an ML-DSA pq_value in base64"
    message = canonical_json(payload)
    try:
        public_key.ed25519.verify(ed_sig, HYBRID_DOMAIN + message)
    except InvalidSignature:
        return "the Ed25519 half of the hybrid signature does not match: the content was altered or signed by another key"
    try:
        public_key.mldsa.verify(pq_sig, message, MLDSA_CONTEXT)
    except InvalidSignature:
        return "the ML-DSA half of the hybrid signature does not match: the content was altered or signed by another key"
    return None


class HybridSigner:
    post_quantum = True

    def __init__(self, private_key: HybridPrivateKey) -> None:
        self.private_key = private_key

    @property
    def identity(self) -> str:
        return hybrid_key_id(self.private_key.public_key())

    def sign_block(self, payload: Any) -> dict[str, Any]:
        return hybrid_signature_block(self.private_key, payload)


class HybridTrust:
    post_quantum = True

    def __init__(self, public_key: HybridPublicKey) -> None:
        self.public_key = public_key

    @property
    def trusted_id(self) -> str:
        return hybrid_key_id(self.public_key)

    def signer_id(self, block: Any) -> str | None:
        return block.get("key_id") if isinstance(block, dict) else None

    def check(self, block: Any, payload: Any) -> str | None:
        return check_hybrid_block(block, self.public_key, payload)


def is_post_quantum(trust: Any) -> bool:
    return bool(getattr(trust, "post_quantum", False))

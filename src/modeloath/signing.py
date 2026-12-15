"""Signatures over canonical JSON: Ed25519 keys, plus the signer/trust interface.

Everything modeloath signs (manifests, run reports) is signed through a *signer*
and checked through a *trust* object, so a signature can come from a local
Ed25519 key or from Sigstore keyless signing (see keyless.py) without the
rest of the code caring which.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Protocol

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from .errors import KeyLoadError
from .findings import printable

# The passphrase is read from the environment, never from a CLI argument,
# so it does not end up in shell history or process listings.
PASSPHRASE_ENV = "MODELOATH_KEY_PASSPHRASE"  # noqa: S105 (a variable name, not a secret)
LEGACY_PASSPHRASE_ENV = "MODELSEAL_KEY_PASSPHRASE"  # noqa: S105 (the name before the rename, still honoured)


def passphrase_from_env() -> bytes | None:
    """The private key passphrase, from MODELOATH_KEY_PASSPHRASE (or the pre-rename variable)."""
    value = os.environ.get(PASSPHRASE_ENV) or os.environ.get(LEGACY_PASSPHRASE_ENV)
    return value.encode("utf-8") if value else None


SIGNATURE_ALGORITHM = "ed25519"


def generate_private_key() -> Ed25519PrivateKey:
    return Ed25519PrivateKey.generate()


def key_id(public_key: Ed25519PublicKey) -> str:
    raw = public_key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return hashlib.sha256(raw).hexdigest()[:16]


def save_private_key(key: Ed25519PrivateKey, path: str | Path, passphrase: bytes | None) -> None:
    encryption = serialization.BestAvailableEncryption(passphrase) if passphrase else serialization.NoEncryption()
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, encryption)
    path = Path(path)
    # Create the file with owner-only permissions (effective on POSIX).
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(pem)


def save_public_key(key: Ed25519PublicKey, path: str | Path) -> None:
    pem = key.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    Path(path).write_bytes(pem)


def _single_pem(path: str | Path, kind: str) -> bytes:
    """The key file's bytes; a file with several PEM blocks is a hybrid key, never read as its first half."""
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise KeyLoadError(f"cannot load {kind} key {path}: {exc}") from exc
    if data.count(b"-----BEGIN ") > 1:
        raise KeyLoadError(f"{path} holds several keys (a hybrid key?), but an Ed25519 key is expected here")
    return data


def load_private_key(path: str | Path, passphrase: bytes | None) -> Ed25519PrivateKey:
    data = _single_pem(path, "private")
    try:
        key = serialization.load_pem_private_key(data, password=passphrase)
    except (OSError, ValueError, TypeError) as exc:
        raise KeyLoadError(f"cannot load private key {path}: {exc}") from exc
    if not isinstance(key, Ed25519PrivateKey):
        raise KeyLoadError(f"{path} is not an Ed25519 private key")
    return key


def load_public_key(path: str | Path) -> Ed25519PublicKey:
    data = _single_pem(path, "public")
    try:
        key = serialization.load_pem_public_key(data)
    except (OSError, ValueError) as exc:
        raise KeyLoadError(f"cannot load public key {path}: {exc}") from exc
    if not isinstance(key, Ed25519PublicKey):
        raise KeyLoadError(f"{path} is not an Ed25519 public key")
    return key


def sign(key: Ed25519PrivateKey, data: bytes) -> bytes:
    return key.sign(data)


def verify_signature(key: Ed25519PublicKey, data: bytes, signature: bytes) -> bool:
    try:
        key.verify(signature, data)
    except InvalidSignature:
        return False
    return True


def canonical_json(obj: Any) -> bytes:
    """Deterministic encoding: the exact bytes that get signed and hashed."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def signature_block(key: Ed25519PrivateKey, payload: Any) -> dict[str, str]:
    """Sign the canonical JSON of payload; the block travels next to it."""
    return {
        "algorithm": SIGNATURE_ALGORITHM,
        "key_id": key_id(key.public_key()),
        "value": base64.b64encode(sign(key, canonical_json(payload))).decode("ascii"),
    }


def check_signature_block(block: Any, public_key: Ed25519PublicKey, payload: Any) -> str | None:
    """Return None when block is a valid signature of payload by public_key, else the reason."""
    if not isinstance(block, dict):
        return "signature block is missing"
    if block.get("algorithm") != SIGNATURE_ALGORITHM:
        return f"unsupported signature algorithm: {block.get('algorithm')!r}"
    trusted = key_id(public_key)
    if block.get("key_id") != trusted:
        return (
            f"the manifest names key {printable(block.get('key_id'), keep_newlines=False)[:80]}, but the trusted key is {trusted}"
        )
    try:
        signature = base64.b64decode(block.get("value", ""), validate=True)
    except (binascii.Error, ValueError, TypeError):
        return "signature is not valid base64"
    if not verify_signature(public_key, canonical_json(payload), signature):
        return "signature does not match: the content was altered or signed by another key"
    return None


# --------------------------------------------------------------------------
# signer / trust interface
# --------------------------------------------------------------------------


class Signer(Protocol):
    """Produces a signature block for a JSON payload."""

    @property
    def identity(self) -> str: ...

    def sign_block(self, payload: Any) -> dict[str, Any]: ...


class Trust(Protocol):
    """Decides whether a signature block comes from a trusted signer."""

    @property
    def trusted_id(self) -> str: ...

    def signer_id(self, block: Any) -> str | None: ...

    def check(self, block: Any, payload: Any) -> str | None:
        """None when block is a valid, trusted signature of payload; otherwise the reason."""
        ...


class Ed25519Signer:
    def __init__(self, private_key: Ed25519PrivateKey) -> None:
        self.private_key = private_key

    @property
    def identity(self) -> str:
        return key_id(self.private_key.public_key())

    def sign_block(self, payload: Any) -> dict[str, Any]:
        return signature_block(self.private_key, payload)


class Ed25519Trust:
    def __init__(self, public_key: Ed25519PublicKey) -> None:
        self.public_key = public_key

    @property
    def trusted_id(self) -> str:
        return key_id(self.public_key)

    def signer_id(self, block: Any) -> str | None:
        return block.get("key_id") if isinstance(block, dict) else None

    def check(self, block: Any, payload: Any) -> str | None:
        return check_signature_block(block, self.public_key, payload)


def describe_signer(block: Any) -> str | None:
    """Who a signature block claims to come from (unverified): a key id or a Sigstore identity."""
    if not isinstance(block, dict):
        return None
    if "key_id" in block:
        return block["key_id"]
    if "identity" in block:
        return f"{block['identity']} via {block.get('issuer')}"
    return None


def as_signer(obj: Any) -> Signer:
    """Accept a raw Ed25519 or hybrid private key wherever a signer is expected."""
    from .hybrid import HybridPrivateKey, HybridSigner  # imported here: hybrid builds on this module

    if isinstance(obj, Ed25519PrivateKey):
        return Ed25519Signer(obj)
    return HybridSigner(obj) if isinstance(obj, HybridPrivateKey) else obj


def as_trust(obj: Any) -> Trust:
    """Accept a raw Ed25519 or hybrid public key wherever a trust policy is expected."""
    from .hybrid import HybridPublicKey, HybridTrust  # imported here: hybrid builds on this module

    if isinstance(obj, Ed25519PublicKey):
        return Ed25519Trust(obj)
    return HybridTrust(obj) if isinstance(obj, HybridPublicKey) else obj

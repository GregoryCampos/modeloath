"""Hybrid post-quantum signatures (Ed25519 + ML-DSA-65) and co-signing.

A hybrid signature is valid only when both halves verify, and neither half
can be lifted out, swapped or downgraded. Co-signing lets a Sigstore-signed
manifest also carry a hybrid signature, and --require-pq insists on one.
"""

import base64
import json
import sys

import pytest
from cryptography.exceptions import UnsupportedAlgorithm

from modeloath import cli
from modeloath.errors import KeyLoadError, ManifestError
from modeloath.hybrid import (
    HYBRID_ALGORITHM,
    HYBRID_DOMAIN,
    MLDSA_CONTEXT,
    HybridPublicKey,
    HybridSigner,
    HybridTrust,
    PostQuantumUnavailable,
    generate_hybrid_key,
    hybrid_key_id,
    load_hybrid_private_key,
    load_hybrid_public_key,
    load_signer,
    load_trust,
    save_hybrid_private_key,
    save_hybrid_public_key,
)
from modeloath.keyless import GITHUB_ACTIONS_ISSUER
from modeloath.manifest import MANIFEST_NAME, read_envelope, seal_directory, write_envelope
from modeloath.signing import (
    Ed25519Signer,
    Ed25519Trust,
    canonical_json,
    key_id,
    load_private_key,
    load_public_key,
    save_private_key,
)
from modeloath.verify import verify_directory
from test_keyless import WORKFLOW, fake_sigstore  # noqa: F401  (fixture)
from test_keyless import signer as sigstore_signer
from test_keyless import trust as sigstore_trust


@pytest.fixture(scope="module")
def hybrid_key():
    return generate_hybrid_key()


@pytest.fixture(scope="module")
def other_hybrid_key():
    return generate_hybrid_key()


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _flip(value: str) -> str:
    raw = bytearray(base64.b64decode(value))
    raw[0] ^= 1
    return _b64(bytes(raw))


def _with_signature(envelope, **changes):
    return {**envelope, "signature": {**envelope["signature"], **changes}}


# -- hybrid signatures ----------------------------------------------------------


def test_valid_hybrid_signature_verifies(model_dir, hybrid_key):
    envelope = seal_directory(model_dir, hybrid_key)
    block = envelope["signature"]
    assert block["algorithm"] == HYBRID_ALGORITHM and block["key_id"] == hybrid_key_id(hybrid_key.public_key())
    report = verify_directory(model_dir, envelope, hybrid_key.public_key())
    assert report.ok and report.post_quantum, report.to_dict()
    assert report.signer_key_id == hybrid_key_id(hybrid_key.public_key())


def test_ed25519_signature_is_not_post_quantum(model_dir, private_key):
    report = verify_directory(model_dir, seal_directory(model_dir, private_key), private_key.public_key())
    assert report.ok and not report.post_quantum


@pytest.mark.parametrize(
    ("field", "half"),
    [("value", "Ed25519 half"), ("pq_value", "ML-DSA half")],
)
def test_either_half_tampered_fails(model_dir, hybrid_key, field, half):
    envelope = seal_directory(model_dir, hybrid_key)
    tampered = _with_signature(envelope, **{field: _flip(envelope["signature"][field])})
    report = verify_directory(model_dir, tampered, hybrid_key.public_key())
    assert not report.signature_valid and half in report.signature_error


@pytest.mark.parametrize("field", ["value", "pq_value"])
def test_either_half_missing_fails(model_dir, hybrid_key, field):
    envelope = seal_directory(model_dir, hybrid_key)
    block = dict(envelope["signature"])
    del block[field]
    report = verify_directory(model_dir, {**envelope, "signature": block}, hybrid_key.public_key())
    assert not report.signature_valid and "both" in report.signature_error


@pytest.mark.parametrize("bad", ["not base64!", 42, None])
def test_garbage_half_fails(model_dir, hybrid_key, bad):
    envelope = seal_directory(model_dir, hybrid_key)
    report = verify_directory(model_dir, _with_signature(envelope, pq_value=bad), hybrid_key.public_key())
    assert not report.signature_valid


def test_edited_manifest_breaks_both_halves(model_dir, hybrid_key):
    envelope = seal_directory(model_dir, hybrid_key)
    envelope["manifest"]["exclude"] = ["model/*"]
    report = verify_directory(model_dir, envelope, hybrid_key.public_key())
    assert not report.signature_valid


def test_ed25519_only_manifest_refused_by_hybrid_key(model_dir, hybrid_key):
    """Downgrade: the Ed25519 half of the trusted key signs alone, with a valid plain signature."""
    envelope = seal_directory(model_dir, Ed25519Signer(hybrid_key.ed25519))
    report = verify_directory(model_dir, envelope, hybrid_key.public_key())
    assert not report.signature_valid and "post-quantum hybrid signature" in report.signature_error


def test_sigstore_only_manifest_refused_by_hybrid_key(model_dir, hybrid_key):
    envelope = seal_directory(model_dir, sigstore_signer())
    report = verify_directory(model_dir, envelope, hybrid_key.public_key())
    assert not report.signature_valid


def test_ed25519_half_cannot_be_stripped_into_a_plain_signature(model_dir, hybrid_key):
    """The Ed25519 half signs a domain-separated message, so it is no plain Ed25519 signature."""
    envelope = seal_directory(model_dir, hybrid_key)
    ed_public = hybrid_key.ed25519.public_key()
    stripped = {
        **envelope,
        "signature": {"algorithm": "ed25519", "key_id": key_id(ed_public), "value": envelope["signature"]["value"]},
    }
    report = verify_directory(model_dir, stripped, Ed25519Trust(ed_public))
    assert not report.signature_valid
    # ...while the same bytes do verify as the domain-separated message:
    ed_public.verify(base64.b64decode(envelope["signature"]["value"]), HYBRID_DOMAIN + canonical_json(envelope["manifest"]))


def test_mldsa_signature_with_another_context_fails(model_dir, hybrid_key):
    envelope = seal_directory(model_dir, hybrid_key)
    other = hybrid_key.mldsa.sign(canonical_json(envelope["manifest"]), b"some other program")
    report = verify_directory(model_dir, _with_signature(envelope, pq_value=_b64(other)), hybrid_key.public_key())
    assert not report.signature_valid and "ML-DSA half" in report.signature_error
    without = hybrid_key.mldsa.sign(canonical_json(envelope["manifest"]))
    report = verify_directory(model_dir, _with_signature(envelope, pq_value=_b64(without)), hybrid_key.public_key())
    assert not report.signature_valid
    assert MLDSA_CONTEXT  # the context is fixed and non-empty


@pytest.mark.parametrize("mixed", ["foreign_mldsa", "foreign_ed25519"])
def test_halves_from_different_keys_fail(model_dir, hybrid_key, other_hybrid_key, mixed):
    """The signer's Ed25519 key with someone else's ML-DSA key (and the reverse) is another key."""
    if mixed == "foreign_mldsa":
        trusted = HybridPublicKey(hybrid_key.ed25519.public_key(), other_hybrid_key.mldsa.public_key())
    else:
        trusted = HybridPublicKey(other_hybrid_key.ed25519.public_key(), hybrid_key.mldsa.public_key())
    envelope = seal_directory(model_dir, hybrid_key)
    report = verify_directory(model_dir, envelope, HybridTrust(trusted))
    assert not report.signature_valid and "trusted key is" in report.signature_error
    # Claiming the mixed key's id does not help: one half still fails.
    forged = _with_signature(envelope, key_id=hybrid_key_id(trusted))
    report = verify_directory(model_dir, forged, HybridTrust(trusted))
    assert not report.signature_valid and "half of the hybrid signature" in report.signature_error


def test_key_id_covers_both_halves(hybrid_key, other_hybrid_key):
    a, b = hybrid_key.public_key(), other_hybrid_key.public_key()
    ids = {
        hybrid_key_id(a),
        hybrid_key_id(b),
        hybrid_key_id(HybridPublicKey(a.ed25519, b.mldsa)),
        hybrid_key_id(HybridPublicKey(b.ed25519, a.mldsa)),
    }
    assert len(ids) == 4
    assert hybrid_key_id(a) != key_id(a.ed25519)


def test_hostile_signature_text_is_not_echoed_raw(model_dir, hybrid_key):
    envelope = seal_directory(model_dir, hybrid_key)
    report = verify_directory(model_dir, _with_signature(envelope, algorithm="x\x1b[2J\nFAKE OK"), hybrid_key.public_key())
    assert "\x1b" not in report.signature_error and "\n" not in report.signature_error


# -- key files --------------------------------------------------------------------


def test_key_files_round_trip_with_passphrase(tmp_path, hybrid_key, model_dir):
    save_hybrid_private_key(hybrid_key, tmp_path / "h.key", b"correct horse")
    save_hybrid_public_key(hybrid_key.public_key(), tmp_path / "h.pub")
    assert (tmp_path / "h.key").read_bytes().count(b"BEGIN ENCRYPTED PRIVATE KEY") == 2
    loaded = load_hybrid_private_key(tmp_path / "h.key", b"correct horse")
    envelope = seal_directory(model_dir, loaded)
    assert verify_directory(model_dir, envelope, load_hybrid_public_key(tmp_path / "h.pub")).ok
    with pytest.raises(KeyLoadError):
        load_hybrid_private_key(tmp_path / "h.key", b"wrong")


def test_loaders_pick_the_key_type_from_the_file(tmp_path, hybrid_key, private_key):
    save_hybrid_private_key(hybrid_key, tmp_path / "h.key", None)
    save_hybrid_public_key(hybrid_key.public_key(), tmp_path / "h.pub")
    save_private_key(private_key, tmp_path / "e.key", None)
    assert isinstance(load_signer(tmp_path / "h.key", None), HybridSigner)
    assert isinstance(load_trust(tmp_path / "h.pub"), HybridTrust)
    assert isinstance(load_signer(tmp_path / "e.key", None), Ed25519Signer)


def test_ed25519_loader_never_reads_half_a_hybrid_key(tmp_path, hybrid_key):
    """Reading only the first PEM block would silently turn a hybrid key into a plain Ed25519 one."""
    save_hybrid_private_key(hybrid_key, tmp_path / "h.key", None)
    save_hybrid_public_key(hybrid_key.public_key(), tmp_path / "h.pub")
    with pytest.raises(KeyLoadError, match="several keys"):
        load_private_key(tmp_path / "h.key", None)
    with pytest.raises(KeyLoadError, match="several keys"):
        load_public_key(tmp_path / "h.pub")


def test_hybrid_loader_refuses_wrong_shapes(tmp_path, hybrid_key, other_hybrid_key):
    public = hybrid_key.public_key()
    save_hybrid_public_key(public, tmp_path / "h.pub")
    blocks = (tmp_path / "h.pub").read_bytes().split(b"-----END PUBLIC KEY-----\n")
    ed_pem, pq_pem = blocks[0] + b"-----END PUBLIC KEY-----\n", blocks[1] + b"-----END PUBLIC KEY-----\n"
    for name, data in {
        "swapped": pq_pem + ed_pem,
        "two_ed25519": ed_pem + ed_pem,
        "three": ed_pem + pq_pem + pq_pem,
        "one": ed_pem,
    }.items():
        (tmp_path / name).write_bytes(data)
        with pytest.raises(KeyLoadError):
            load_hybrid_public_key(tmp_path / name)


# -- co-signing -------------------------------------------------------------------


def test_sigstore_with_hybrid_cosignature(model_dir, hybrid_key):
    envelope = seal_directory(model_dir, sigstore_signer(), cosigners=[hybrid_key])
    assert [c["algorithm"] for c in envelope["cosignatures"]] == [HYBRID_ALGORITHM]
    report = verify_directory(model_dir, envelope, sigstore_trust(), cosign_trust=hybrid_key.public_key(), require_pq=True)
    assert report.ok and report.post_quantum, report.to_dict()
    assert report.cosigner_key_id == hybrid_key_id(hybrid_key.public_key())


def test_cosigned_manifest_still_verifies_without_asking_for_the_cosignature(model_dir, hybrid_key):
    """Verifiers that do not ask for a co-signature (and older versions) check the primary one."""
    envelope = seal_directory(model_dir, sigstore_signer(), cosigners=[hybrid_key])
    report = verify_directory(model_dir, envelope, sigstore_trust())
    assert report.ok and not report.post_quantum


def test_require_pq_without_a_hybrid_key_fails(model_dir, hybrid_key):
    envelope = seal_directory(model_dir, sigstore_signer(), cosigners=[hybrid_key])
    report = verify_directory(model_dir, envelope, sigstore_trust(), require_pq=True)
    assert not report.signature_valid and "--require-pq" in report.signature_error
    assert report.signer_key_id is None


def test_require_pq_with_ed25519_cosigner_fails(model_dir, private_key):
    envelope = seal_directory(model_dir, sigstore_signer(), cosigners=[private_key])
    report = verify_directory(model_dir, envelope, sigstore_trust(), cosign_trust=private_key.public_key(), require_pq=True)
    assert not report.signature_valid and "--require-pq" in report.signature_error


def test_stripped_cosignature_fails(model_dir, hybrid_key):
    envelope = seal_directory(model_dir, sigstore_signer(), cosigners=[hybrid_key])
    del envelope["cosignatures"]
    report = verify_directory(model_dir, envelope, sigstore_trust(), cosign_trust=hybrid_key.public_key())
    assert not report.signature_valid and "has none" in report.signature_error


def test_cosignature_by_another_key_fails(model_dir, hybrid_key, other_hybrid_key):
    envelope = seal_directory(model_dir, sigstore_signer(), cosigners=[other_hybrid_key])
    report = verify_directory(model_dir, envelope, sigstore_trust(), cosign_trust=hybrid_key.public_key())
    assert not report.signature_valid and "no co-signature is valid" in report.signature_error


def test_cosignature_of_another_manifest_fails(model_dir, hybrid_key):
    """A co-signature copied from an older release does not vouch for this one."""
    old = seal_directory(model_dir, sigstore_signer(), cosigners=[hybrid_key])
    (model_dir / "data" / "train.csv").write_text("text,label\nnew,1\n")
    new = seal_directory(model_dir, sigstore_signer())
    new["cosignatures"] = old["cosignatures"]
    report = verify_directory(model_dir, new, sigstore_trust(), cosign_trust=hybrid_key.public_key())
    assert not report.signature_valid


def test_bad_primary_signature_fails_even_with_valid_cosignature(model_dir, hybrid_key):
    envelope = seal_directory(model_dir, sigstore_signer(), cosigners=[hybrid_key])
    report = verify_directory(
        model_dir, envelope, sigstore_trust("someone@else.com"), cosign_trust=hybrid_key.public_key(), require_pq=True
    )
    assert not report.signature_valid and not report.post_quantum


@pytest.mark.parametrize("cosignatures", ["nope", [1, 2], [{}] * 9, {"a": {}}])
def test_malformed_cosignatures_rejected_on_read(model_dir, private_key, cosignatures):
    envelope = seal_directory(model_dir, private_key)
    envelope["cosignatures"] = cosignatures
    write_envelope(model_dir / MANIFEST_NAME, envelope)
    with pytest.raises(ManifestError, match="cosignatures"):
        read_envelope(model_dir / MANIFEST_NAME)


def test_manifest_without_cosignatures_reads_as_before(model_dir, private_key):
    envelope = seal_directory(model_dir, private_key)
    assert "cosignatures" not in envelope
    write_envelope(model_dir / MANIFEST_NAME, envelope)
    assert verify_directory(model_dir, read_envelope(model_dir / MANIFEST_NAME), private_key.public_key()).ok


# -- cryptography without ML-DSA ---------------------------------------------------


def _hide_mldsa(monkeypatch):
    """Make `from cryptography...asymmetric import mldsa` fail, as on cryptography < 48."""
    import cryptography.hazmat.primitives.asymmetric as asymmetric

    monkeypatch.delattr(asymmetric, "mldsa", raising=False)
    monkeypatch.setitem(sys.modules, "cryptography.hazmat.primitives.asymmetric.mldsa", None)


def test_missing_mldsa_module_gives_a_clear_error(monkeypatch, tmp_path, capsys):
    _hide_mldsa(monkeypatch)
    with pytest.raises(PostQuantumUnavailable, match=r"modeloath\[pq\]"):
        generate_hybrid_key()
    monkeypatch.delenv("MODELOATH_KEY_PASSPHRASE", raising=False)
    assert cli.main(["keygen", "--hybrid", "--out-dir", str(tmp_path / "k")]) == cli.EXIT_USAGE
    assert "modeloath[pq]" in capsys.readouterr().err


def test_backend_without_mldsa_gives_a_clear_error(monkeypatch):
    from cryptography.hazmat.primitives.asymmetric import mldsa

    def unsupported():
        raise UnsupportedAlgorithm("ML-DSA is not supported by this backend")

    monkeypatch.setattr(mldsa.MLDSA65PrivateKey, "generate", staticmethod(unsupported))
    with pytest.raises(PostQuantumUnavailable, match=r"modeloath\[pq\]"):
        generate_hybrid_key()


def test_missing_mldsa_never_verifies_silently(monkeypatch, tmp_path, model_dir, hybrid_key):
    save_hybrid_public_key(hybrid_key.public_key(), tmp_path / "h.pub")
    write_envelope(model_dir / MANIFEST_NAME, seal_directory(model_dir, hybrid_key))
    _hide_mldsa(monkeypatch)
    with pytest.raises(PostQuantumUnavailable):
        load_trust(tmp_path / "h.pub")
    assert cli.main(["verify", str(model_dir), "--pubkey", str(tmp_path / "h.pub")]) == cli.EXIT_USAGE


# -- CLI --------------------------------------------------------------------------


@pytest.fixture
def hybrid_files(tmp_path, monkeypatch):
    monkeypatch.delenv("MODELOATH_KEY_PASSPHRASE", raising=False)
    out = tmp_path / "keys"
    assert cli.main(["keygen", "--hybrid", "--out-dir", str(out), "--name", "pq"]) == cli.EXIT_OK
    return out / "pq.key", out / "pq.pub"


def test_cli_hybrid_seal_and_verify(model_dir, hybrid_files, capsys):
    key, pub = hybrid_files
    assert b"BEGIN PUBLIC KEY" in pub.read_bytes() and pub.read_bytes().count(b"BEGIN PUBLIC KEY") == 2
    assert cli.main(["seal", str(model_dir), "--key", str(key)]) == cli.EXIT_OK
    capsys.readouterr()  # discard seal output
    assert cli.main(["verify", str(model_dir), "--pubkey", str(pub), "--require-pq", "--json"]) == cli.EXIT_OK
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] and report["post_quantum"]
    (model_dir / "data" / "train.csv").write_text("tampered\n")
    assert cli.main(["verify", str(model_dir), "--pubkey", str(pub)]) == cli.EXIT_INTEGRITY


def test_cli_ed25519_key_refuses_hybrid_manifest_and_back(model_dir, hybrid_files, tmp_path):
    key, pub = hybrid_files
    assert cli.main(["keygen", "--out-dir", str(tmp_path / "ed")]) == cli.EXIT_OK
    ed_key, ed_pub = tmp_path / "ed" / "modeloath.key", tmp_path / "ed" / "modeloath.pub"
    cli.main(["seal", str(model_dir), "--key", str(key)])
    assert cli.main(["verify", str(model_dir), "--pubkey", str(ed_pub)]) == cli.EXIT_AUTHENTICITY
    (model_dir / MANIFEST_NAME).unlink()
    cli.main(["seal", str(model_dir), "--key", str(ed_key)])
    assert cli.main(["verify", str(model_dir), "--pubkey", str(pub)]) == cli.EXIT_AUTHENTICITY
    assert cli.main(["verify", str(model_dir), "--pubkey", str(ed_pub), "--require-pq"]) == cli.EXIT_AUTHENTICITY


def test_cli_sigstore_cosigned_with_hybrid_key(model_dir, hybrid_files, fake_sigstore, capsys):  # noqa: F811
    key, pub = hybrid_files
    assert cli.main(["seal", str(model_dir), "--sigstore", "--cosign-key", str(key)]) == cli.EXIT_OK
    assert "co-signed" in capsys.readouterr().out
    keyless = ["verify", str(model_dir), "--cert-identity", WORKFLOW, "--cert-oidc-issuer", GITHUB_ACTIONS_ISSUER]
    assert cli.main(keyless) == cli.EXIT_OK
    assert cli.main(keyless + ["--require-pq"]) == cli.EXIT_AUTHENTICITY
    capsys.readouterr()
    assert cli.main(keyless + ["--cosign-pubkey", str(pub), "--require-pq"]) == cli.EXIT_OK
    assert "post-quantum" in capsys.readouterr().out

"""Hostile Merkle tree tests: inputs crafted to make two different file lists share a root.

Each test is an attack that works against a naive tree (Bitcoin's original
construction, or one without leaf/node prefixes) and must fail against
modeloath's RFC 6962 tree.

This file complements tests/test_hashing.py, which checks the tree's known
shapes, the empty root and the basic leaf/node separation: add new attack
cases here, and plain correctness checks there.
"""

import base64
import hashlib
import itertools

import pytest

from modeloath.manifest import canonical_json, compute_merkle_root, seal_directory
from modeloath.merkle import leaf_hash, merkle_root
from modeloath.signing import sign
from modeloath.verify import verify_directory


def _leaf(name):
    return leaf_hash(name, hashlib.sha256(name.encode()).hexdigest())


def _leaves(n):
    return [_leaf(f"f{i}") for i in range(n)]


def _bitcoin_root(leaves):
    """Bitcoin's original tree: no prefixes, an odd level copies its last hash."""
    level = list(leaves)
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [hashlib.sha256(level[i] + level[i + 1]).digest() for i in range(0, len(level), 2)]
    return level[0].hex()


# --- CVE-2012-2459: duplicating the last item ------------------------------


def test_cve_2012_2459_bitcoin_tree_collides():
    """Sanity check of the attack itself: the naive tree gives [A,B,C] and [A,B,C,C] one root."""
    a, b, c = _leaves(3)
    assert _bitcoin_root([a, b, c]) == _bitcoin_root([a, b, c, c])


def test_cve_2012_2459_duplicated_last_leaf_changes_root():
    a, b, c = _leaves(3)
    assert merkle_root([a, b, c]) != merkle_root([a, b, c, c])


def _bitcoin_mutation(leaves):
    """The CVE-2012-2459 twin of a list: repeat the leaves under the node Bitcoin duplicates.

    Bitcoin duplicates the last node of the lowest odd level; that node covers the
    last 2**level leaves, so appending them again gives the same naive root.
    """
    size, level = len(leaves), 0
    while size % 2 == 0:
        size, level = size // 2, level + 1
    span = 1 << level
    return [*leaves, *leaves[-span:]]


@pytest.mark.parametrize("n", [3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 17, 20, 24, 31, 33])
def test_bitcoin_twin_list_gets_another_root(n):
    """For each size (none a power of two), the twin collides in Bitcoin's tree but not in modeloath's."""
    leaves = _leaves(n)
    twin = _bitcoin_mutation(leaves)
    assert twin != leaves
    assert _bitcoin_root(twin) == _bitcoin_root(leaves)
    assert merkle_root(twin) != merkle_root(leaves)


def test_bitcoin_twin_of_six_leaves_is_abcdefef():
    a, b, c, d, e, f = _leaves(6)
    assert _bitcoin_mutation([a, b, c, d, e, f]) == [a, b, c, d, e, f, e, f]


def test_duplicated_entry_rejected_in_signed_manifest(model_dir, private_key):
    """The manifest version of the attack: the signer's tool repeats the last file, root recomputed to match."""
    envelope = seal_directory(model_dir, private_key)
    manifest = envelope["manifest"]
    manifest["files"].append(dict(manifest["files"][-1]))
    manifest["merkle_root"] = compute_merkle_root(manifest["files"])
    envelope["signature"]["value"] = base64.b64encode(sign(private_key, canonical_json(manifest))).decode()
    report = verify_directory(model_dir, envelope, private_key.public_key())
    assert report.signature_valid and not report.ok
    assert any("duplicate path" in e for e in report.errors)


# --- Second preimage: passing an internal node off as a leaf ---------------

# Two child hashes chosen so that the bytes of their parent line up with a leaf:
# the parent's preimage (prefix + left + right) has a zero byte at a place where
# it can be read as path + b"\x00" + digest. Only the prefixes stop that.
_LEFT = b"\x00" + b"A" * 29 + b"\x00" + b"B"
_RIGHT = bytes(range(32))


def _as_leaves(preimage):
    """Every (path, digest) a forger can read out of these bytes, with or without a one-byte prefix."""
    for skip in (0, 1):
        body = preimage[skip:]
        for cut, byte in enumerate(body):
            if byte != 0:
                continue
            try:
                path = body[:cut].decode("utf-8")
            except UnicodeDecodeError:
                continue
            yield path, body[cut + 1 :].hex()


def test_forged_leaf_lines_up_without_prefixes():
    """Sanity check of the attack: without domain separation a forged leaf hashes exactly like the parent."""
    unprefixed = hashlib.sha256(_LEFT + _RIGHT).digest()
    forged_leaf = hashlib.sha256(b"\x00" + _LEFT[1:] + _RIGHT).digest()  # path "", digest = the rest
    assert forged_leaf == unprefixed


def test_internal_node_cannot_be_rewritten_as_a_leaf():
    """No way to read a parent's bytes as a file entry gives a one-file list the two-leaf root."""
    two_leaf_root = merkle_root([_LEFT, _RIGHT])
    # The parent's bytes under any node prefix a broken tree might use: 0x01, the leaf's 0x00, or none.
    forgeries = [f for prefix in (b"\x01", b"\x00", b"") for f in _as_leaves(prefix + _LEFT + _RIGHT)]
    assert forgeries
    for path, digest in forgeries:
        assert merkle_root([leaf_hash(path, digest)]) != two_leaf_root, (path, digest)


def test_leaf_hash_known_value():
    """leaf_hash is exactly sha256(0x00 || path || 0x00 || digest), so neither the prefix nor the separator can drop out."""
    digest = hashlib.sha256(b"weights").hexdigest()
    expected = hashlib.sha256(b"\x00" + b"model/a.bin" + b"\x00" + bytes.fromhex(digest)).hexdigest()
    assert leaf_hash("model/a.bin", digest).hex() == expected


# --- Order, size and boundary cases ------------------------------------------


def test_any_swap_of_two_leaves_changes_root():
    leaves = _leaves(7)
    original = merkle_root(leaves)
    for i, j in itertools.combinations(range(len(leaves)), 2):
        swapped = list(leaves)
        swapped[i], swapped[j] = swapped[j], swapped[i]
        assert merkle_root(swapped) != original, (i, j)


def test_manifest_root_does_not_depend_on_entry_order():
    """The manifest sorts by path, so reordering entries is not a way to get a second valid root."""
    entries = [{"path": p, "sha256": hashlib.sha256(p.encode()).hexdigest()} for p in ("c.bin", "a.bin", "b.bin")]
    roots = {compute_merkle_root(list(order)) for order in itertools.permutations(entries)}
    assert len(roots) == 1


def test_every_prefix_of_a_list_has_its_own_root():
    """Truncating or extending a list (by any amount) always changes the root."""
    leaves = _leaves(33)
    roots = [merkle_root(leaves[:n]) for n in range(0, len(leaves) + 1)]
    assert len(set(roots)) == len(roots)


def test_single_leaf_is_its_own_root_and_differs_from_two_copies():
    (a,) = _leaves(1)
    assert merkle_root([a]) == a.hex()
    assert merkle_root([a, a]) != merkle_root([a])


def test_empty_root_is_not_the_root_of_an_empty_file():
    """An empty directory must not verify as a directory holding one empty file, or vice versa."""
    empty_file = leaf_hash("empty.bin", hashlib.sha256(b"").hexdigest())
    assert merkle_root([]) != merkle_root([empty_file])


def test_moving_bytes_between_path_and_digest_changes_leaf():
    """The same bytes split differently between path and digest give another leaf ("b" is 0x62)."""
    digest = hashlib.sha256(b"x").hexdigest()
    assert leaf_hash("ab", digest) != leaf_hash("a", "62" + digest)

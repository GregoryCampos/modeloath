"""Hostile Merkle tree tests: inputs crafted to make two different file lists share a root.

Each test is an attack that works against a naive tree (Bitcoin's original
construction, or one without leaf/node prefixes) and must fail against
modeloath's RFC 6962 tree.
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


def _node(left, right):
    return hashlib.sha256(b"\x01" + left + right).digest()


def _bitcoin_root(leaves):
    """Bitcoin's original tree: no prefixes, an odd level copies its last hash."""
    level = list(leaves)
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [hashlib.sha256(level[i] + level[i + 1]).digest() for i in range(0, len(level), 2)]
    return level[0].hex()


def _all_hashes(leaves):
    """Every leaf and internal node hash of the RFC 6962 tree, in no particular order."""
    if len(leaves) == 1:
        return [leaves[0]]
    k = 1 << ((len(leaves) - 1).bit_length() - 1)
    left, right = _all_hashes(leaves[:k]), _all_hashes(leaves[k:])
    return [*left, *right, _node(left[-1], right[-1])]


# --- CVE-2012-2459: duplicating the last item ------------------------------


def test_cve_2012_2459_bitcoin_tree_collides():
    """Sanity check of the attack itself: the naive tree gives [A,B,C] and [A,B,C,C] one root."""
    a, b, c = _leaves(3)
    assert _bitcoin_root([a, b, c]) == _bitcoin_root([a, b, c, c])


def test_cve_2012_2459_duplicated_last_leaf_changes_root():
    a, b, c = _leaves(3)
    assert merkle_root([a, b, c]) != merkle_root([a, b, c, c])


@pytest.mark.parametrize("n", [3, 5, 6, 7, 9, 11, 13, 15, 17, 31, 33])
def test_padding_an_odd_level_changes_root(n):
    """Padding the list the way Bitcoin pads each odd level never reproduces the root."""
    leaves = _leaves(n)
    original = merkle_root(leaves)
    assert merkle_root([*leaves, leaves[-1]]) != original
    # Bitcoin-style padding at every level ends at the next power of two.
    padded = leaves + [leaves[-1]] * ((1 << (n - 1).bit_length()) - n)
    assert merkle_root(padded) != original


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


def test_internal_nodes_never_equal_a_leaf():
    for n in range(2, 18):
        leaves = _leaves(n)
        hashes = _all_hashes(leaves)
        assert hashes[-1].hex() == merkle_root(leaves)
        assert len(set(hashes)) == len(hashes), f"leaf/node collision with {n} leaves"


def test_internal_nodes_as_file_digests_give_another_root():
    """A forger lists two "files" whose digests are the root's children; the leaf prefix re-hashes them."""
    entries = [{"path": f"f{i}", "sha256": hashlib.sha256(bytes([i])).hexdigest()} for i in range(4)]
    leaves = [leaf_hash(e["path"], e["sha256"]) for e in entries]
    left, right = _node(leaves[0], leaves[1]), _node(leaves[2], leaves[3])
    forged = [{"path": "f0", "sha256": left.hex()}, {"path": "f1", "sha256": right.hex()}]
    assert compute_merkle_root(forged) != compute_merkle_root(entries)
    assert merkle_root([leaf_hash("x", left.hex())]) != merkle_root(leaves[:2])


def test_leaf_bytes_reused_as_node_input_give_another_hash():
    """The same 64 bytes hashed as a node and as a leaf's content must differ."""
    left, right = _leaves(2)
    as_node = _node(left, right)
    as_leaf = hashlib.sha256(b"\x00" + left + right).digest()
    assert as_node != as_leaf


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
    assert merkle_root([]) != leaf_hash("", "").hex()


def test_moving_bytes_between_path_and_digest_changes_leaf():
    """The path/digest boundary holds for real inputs: same bytes, split differently, give another leaf."""
    digest = hashlib.sha256(b"x").hexdigest()
    assert leaf_hash("ab", digest) != leaf_hash("a", "62" + digest[:-2])
    assert leaf_hash("model/a.bin", digest) != leaf_hash("model", digest)

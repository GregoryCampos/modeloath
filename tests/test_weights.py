"""Model weights: impossible values, and edits that fine-tuning does not explain.

The models here are small stand-ins built in pure Python: 40 matrices in 10
layers, an embedding and a head. A real check of the planted edits against
Qwen2.5-0.5B-Instruct is described in the README.
"""

from __future__ import annotations

import json
import math
import random
import struct

import pytest

from modeloath import weights
from modeloath.ai import scan_file, scan_in_parts
from modeloath.cli import main
from modeloath.findings import DANGEROUS, WARNING
from modeloath.source import NamedPath
from modeloath.weights import _top_share, check_weight_values, compare, local_files
from test_hf import hub  # noqa: F401 - a fixture

# --------------------------------------------------------------------- building models

PACK = {"F32": "f", "F64": "d", "F16": "e"}


def encode(dtype: str, values: list[float]) -> bytes:
    if dtype == "BF16":
        out = bytearray()
        for v in values:
            bits = struct.unpack("<I", struct.pack("<f", v))[0]
            out += struct.pack("<H", ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF)
        return bytes(out)
    if dtype in PACK:
        return struct.pack(f"<{len(values)}{PACK[dtype]}", *values)
    return struct.pack(f"<{len(values)}i", *[int(v) for v in values])


def write_safetensors(path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header, data, at = {}, bytearray(), 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + len(raw)]}
        data += raw
        at += len(raw)
    blob = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + data)


def base_model(seed: int = 1) -> dict[str, tuple[list[int], list[float]]]:
    rng = random.Random(seed)
    model = {"model.embed_tokens.weight": ([200, 64], [rng.gauss(0, 0.02) for _ in range(200 * 64)])}
    for layer in range(10):
        for part in ("q", "k", "v", "o"):
            model[f"model.layers.{layer}.attn.{part}.weight"] = ([48, 48], [rng.gauss(0, 0.05) for _ in range(48 * 48)])
        model[f"model.layers.{layer}.norm.weight"] = ([48], [1.0 + rng.gauss(0, 0.01) for _ in range(48)])
    model["lm_head.weight"] = ([200, 64], [rng.gauss(0, 0.02) for _ in range(200 * 64)])
    return model


def save(folder, model, dtype: str = "F32", files: dict[str, bytes] | None = None, shards: int = 1) -> None:
    names = list(model)
    for shard in range(shards):
        part = names[shard::shards]
        name = "model.safetensors" if shards == 1 else f"model-{shard + 1:05d}-of-{shards:05d}.safetensors"
        write_safetensors(folder / name, {n: (dtype, model[n][0], encode(dtype, model[n][1])) for n in part})
    for name, data in (files or {}).items():
        (folder / name).write_bytes(data)


def rank_one(values: list[float], shape: list[int], strength: float, seed: int = 5) -> list[float]:
    rng = random.Random(seed)
    rows, cols = shape
    u = [rng.gauss(0, 1) for _ in range(rows)]
    v = [rng.gauss(0, 1) for _ in range(cols)]
    norm = math.sqrt(sum(x * x for x in values))
    scale = strength * norm / (math.sqrt(sum(x * x for x in u)) * math.sqrt(sum(x * x for x in v)))
    return [values[i * cols + j] + scale * u[i] * v[j] for i in range(rows) for j in range(cols)]


def noise(values: list[float], strength: float, seed: int) -> list[float]:
    rng = random.Random(seed)
    norm = math.sqrt(sum(x * x for x in values) / len(values))
    return [x + rng.gauss(0, strength * norm) for x in values]


def fine_tune(model, strength: float = 0.05, seed: int = 9):
    return {n: (shape, noise(values, strength, seed + i)) for i, (n, (shape, values)) in enumerate(model.items())}


def run(tmp_path, mine, base=None, dtype="F32", mine_files=None, base_files=None, shards=1):
    save(tmp_path / "base", base or base_model(), dtype, base_files)
    save(tmp_path / "mine", mine, dtype, mine_files, shards)
    return compare(local_files(tmp_path / "mine"), local_files(tmp_path / "base"))


def levels(result) -> list[str]:
    return [f.severity for f in result.findings]


ATTN = "model.layers.4.attn.o.weight"

# --------------------------------------------------------------------- comparing


def test_the_same_weights_give_no_findings(tmp_path):
    result = run(tmp_path, base_model())
    assert result.findings == [] and result.summary == "all 52 tensors are the same as in the base"


def test_the_same_tensors_in_other_shards_are_the_same(tmp_path):
    result = run(tmp_path, base_model(), shards=3)
    assert result.findings == [] and not result.changed


@pytest.mark.parametrize("dtype", ["F32", "BF16", "F16"])
@pytest.mark.parametrize("strength", [0.2, 0.02])
def test_a_rank_one_edit_to_one_tensor_is_dangerous(tmp_path, dtype, strength):
    model = base_model()
    shape, values = model[ATTN]
    model[ATTN] = (shape, rank_one(values, shape, strength))
    result = run(tmp_path, model, dtype=dtype)
    assert levels(result) == [DANGEROUS]
    assert "along a single direction" in result.findings[0].message and ATTN in result.findings[0].message
    assert result.summary == "only 1 of 52 tensors changed, in layer 4"
    assert result.changed[0].top_share > 0.5


def test_a_few_values_changed_in_a_big_tensor_is_dangerous(tmp_path):
    # Embedding poisoning: one word's vector rewritten.
    model = base_model()
    shape, values = model["model.embed_tokens.weight"]
    values = list(values)
    values[64 * 37 : 64 * 38] = [3.0] * 64
    model["model.embed_tokens.weight"] = (shape, values)
    result = run(tmp_path, model)
    assert levels(result) == [DANGEROUS]
    assert "in only a few values" in result.findings[0].message
    assert result.changed[0].changed_values == 64
    assert "outside the layers" in result.summary


def test_a_dense_change_to_a_few_tensors_is_a_warning(tmp_path):
    model = base_model()
    for name in (ATTN, "model.layers.4.attn.v.weight"):
        shape, values = model[name]
        model[name] = (shape, noise(values, 0.2, 3))
    result = run(tmp_path, model)
    assert levels(result) == [WARNING]
    assert "a targeted change, not an ordinary fine-tune" in result.findings[0].message


def test_an_ordinary_fine_tune_gives_no_findings(tmp_path):
    result = run(tmp_path, fine_tune(base_model()))
    assert result.findings == []
    assert result.summary.startswith("52 of 52 tensors changed, in layers 0, 1, 2")
    assert "as fine-tuning spreads it" in result.summary


def test_a_merged_low_rank_adapter_gives_no_findings(tmp_path):
    # LoRA merged into every attention matrix: low-rank everywhere, so no tensor stands out.
    model = base_model()
    for i, name in enumerate(n for n in model if ".attn." in n):
        shape, values = model[name]
        model[name] = (shape, rank_one(values, shape, 0.05, seed=i))
    result = run(tmp_path, model)
    assert result.findings == [] and len(result.changed) == 40


@pytest.mark.parametrize("edit", ["bigger", "one direction", "few values"])
def test_an_edit_hidden_in_a_fine_tune_is_a_warning(tmp_path, edit):
    model = fine_tune(base_model(), 0.02)
    if edit == "bigger":
        shape, values = model[ATTN]
        model[ATTN] = (shape, noise(values, 0.5, 77))
        target = ATTN
    elif edit == "one direction":
        shape, values = model[ATTN]
        model[ATTN] = (shape, rank_one(base_model()[ATTN][1], shape, 0.1))
        target = ATTN
    else:
        target = "model.embed_tokens.weight"
        shape, values = base_model()[target]
        values = list(values)
        values[:64] = [2.0] * 64
        model[target] = (shape, values)
    result = run(tmp_path, model)
    assert levels(result) == [WARNING]
    assert "changed unlike the rest of the fine-tune" in result.findings[0].message
    assert target in result.findings[0].message


def test_added_removed_and_reshaped_tensors_are_reported(tmp_path):
    model = base_model()
    model["model.layers.9.extra.weight"] = ([4], [1.0, 2.0, 3.0, 4.0])
    del model["model.layers.0.norm.weight"]
    model["lm_head.weight"] = ([100, 64], model["lm_head.weight"][1][: 100 * 64])
    messages = " | ".join(f.message for f in run(tmp_path, model).findings)
    assert "1 tensor(s) the base does not have: model.layers.9.extra.weight" in messages
    assert "1 tensor(s) of the base are missing: model.layers.0.norm.weight" in messages
    assert "1 tensor(s) have another shape or type than in the base: lm_head.weight" in messages


def test_a_tensor_in_two_shards_is_not_compared(tmp_path):
    model = base_model()
    save(tmp_path / "base", model)
    save(tmp_path / "mine", model)
    write_safetensors(tmp_path / "mine" / "extra.safetensors", {ATTN: ("F32", [1], encode("F32", [0.0]))})
    result = compare(local_files(tmp_path / "mine"), local_files(tmp_path / "base"))
    assert any(f.severity == WARNING and "is in both" in f.message for f in result.findings)


def test_a_changed_tokenizer_and_config_are_reported(tmp_path):
    config = {"model_type": "x", "hidden_size": 48}
    result = run(
        tmp_path,
        base_model(),
        base_files={"tokenizer.json": b'{"a": 1}', "config.json": json.dumps(config).encode(), "README.md": b"a"},
        mine_files={
            "tokenizer.json": b'{"a": 2}',
            "config.json": json.dumps({**config, "hidden_size": 64}).encode(),
            "README.md": b"b",
            "notes.txt": b"x",
        },
    )
    assert levels(result) == [WARNING] and "tokenizer or chat template differs" in result.findings[0].message
    assert result.files == {
        "config.json": "differs in hidden_size",
        "notes.txt": "only in the model",
        "tokenizer.json": "differs in a",
    }


def test_pickle_weights_are_not_compared_and_say_so(tmp_path):
    save(tmp_path / "base", base_model())
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "pytorch_model.bin").write_bytes(b"PK")
    result = compare(local_files(tmp_path / "mine"), local_files(tmp_path / "base"))
    assert "no safetensors weights to compare" in result.findings[0].message
    assert "modeloath convert" in result.notes[0]


def test_reading_in_small_pieces_gives_the_same_result(tmp_path, monkeypatch):
    model = base_model()
    shape, values = model[ATTN]
    model[ATTN] = (shape, rank_one(values, shape, 0.05))
    whole = run(tmp_path / "a", model, dtype="BF16")
    monkeypatch.setattr(weights, "CHUNK", 64)
    monkeypatch.setattr(weights, "DIFF_BLOCK", 16)
    pieces = run(tmp_path / "b", model, dtype="BF16")
    assert [(t.name, t.status, t.relative, t.top_share) for t in whole.tensors] == [
        (t.name, t.status, t.relative, t.top_share) for t in pieces.tensors
    ]
    assert levels(pieces) == [DANGEROUS]


def test_changed_values_are_counted_exactly_while_few_blocks_change(tmp_path, monkeypatch):
    monkeypatch.setattr(weights, "DIFF_BLOCK", 64)
    model = base_model()
    shape, values = model["lm_head.weight"]
    values = list(values)
    for at in (5, 6, 700, 12_000):
        values[at] += 1.0
    model["lm_head.weight"] = (shape, values)
    diff = next(t for t in run(tmp_path, model).tensors if t.name == "lm_head.weight")
    assert diff.changed_values == 4 and diff.changed_blocks == 3
    monkeypatch.setattr(weights, "EXACT_BLOCKS", 2)
    diff = next(t for t in run(tmp_path / "again", model).tensors if t.name == "lm_head.weight")
    assert diff.changed_values is None


def test_top_share_tells_one_direction_from_noise():
    rng = random.Random(3)
    u, v = [rng.gauss(0, 1) for _ in range(40)], [rng.gauss(0, 1) for _ in range(30)]
    assert _top_share([a * b for a in u for b in v], 40, 30) == pytest.approx(1.0, abs=1e-6)
    assert _top_share([rng.gauss(0, 1) for _ in range(40 * 30)], 40, 30) < 0.3
    assert _top_share([0.0] * 100, 10, 10) is None


# --------------------------------------------------------------------- the command


def test_compare_command_exit_codes_and_json(tmp_path, capsys):
    save(tmp_path / "base", base_model())
    save(tmp_path / "same", base_model())
    model = base_model()
    shape, values = model[ATTN]
    model[ATTN] = (shape, rank_one(values, shape, 0.1))
    save(tmp_path / "edited", model)
    assert main(["compare", str(tmp_path / "same"), "--base", str(tmp_path / "base")]) == 0
    assert "NO SIGN OF AN EDIT" in capsys.readouterr().out
    assert main(["compare", str(tmp_path / "edited"), "--base", str(tmp_path / "base"), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "do-not-use" and out["tensors"] == {"compared": 52, "changed": 1}
    assert out["changed_tensors"][0]["name"] == ATTN and out["changed_tensors"][0]["main_direction_share"] > 0.5
    dense = base_model()
    dense[ATTN] = (dense[ATTN][0], noise(dense[ATTN][1], 0.3, 1))
    save(tmp_path / "dense", dense)
    assert main(["compare", str(tmp_path / "dense"), "--base", str(tmp_path / "base")]) == 0
    assert main(["compare", str(tmp_path / "dense"), "--base", str(tmp_path / "base"), "--strict"]) == 1
    assert main(["compare", str(tmp_path / "nowhere"), "--base", str(tmp_path / "base")]) != 0


def test_the_base_can_be_read_from_the_hub_in_ranges(tmp_path, hub, capsys):  # noqa: F811 - hub is a fixture
    save(tmp_path / "base", base_model(), files={"config.json": b"{}"})
    fake = hub({p.name: p.read_bytes() for p in (tmp_path / "base").iterdir()})
    model = base_model()
    shape, values = model[ATTN]
    model[ATTN] = (shape, rank_one(values, shape, 0.1))
    save(tmp_path / "mine", model, files={"config.json": b"{}"})
    assert main(["compare", str(tmp_path / "mine"), "--base", "hf://org/model"]) == 1
    out = capsys.readouterr().out
    assert "hf://org/model@" in out and "DANGER" in out
    assert fake.full_downloads == []  # read in ranges


# --------------------------------------------------------------------- impossible values


@pytest.mark.parametrize("dtype", ["F16", "BF16", "F32", "F64"])
def test_nan_and_infinite_weights_are_found(tmp_path, dtype):
    values = [0.5] * 1000
    values[10], values[999], values[500] = math.nan, math.nan, -math.inf
    path = tmp_path / "model.safetensors"
    write_safetensors(path, {"a": (dtype, [1000], encode(dtype, values)), "b": (dtype, [4], encode(dtype, [1.0] * 4))})
    found = check_weight_values(path)
    assert len(found) == 1 and found[0].severity == WARNING
    assert "1 tensor(s) hold 2 NaN and 1 infinite value(s): a;" in found[0].message
    assert any("hold 2 NaN" in f.message for f in scan_file(path))


def test_only_infinities_mention_masks(tmp_path):
    path = tmp_path / "mask.safetensors"
    write_safetensors(path, {"mask": ("F32", [3], encode("F32", [0.0, -math.inf, -math.inf]))})
    assert "an attention mask can hold infinities on purpose" in check_weight_values(path)[0].message


def test_ordinary_and_extreme_finite_values_are_fine(tmp_path):
    path = tmp_path / "ok.safetensors"
    write_safetensors(
        path,
        {
            "f16": ("F16", [3], encode("F16", [65504.0, -65504.0, 1e-7])),
            "bf16": ("BF16", [2], encode("BF16", [3.0e38, -1.0])),
            "f32": ("F32", [2], encode("F32", [3.0e38, -3.0e38])),
            "ints": ("I32", [3], encode("I32", [0x7F800000, -1, 0x7FFFFFFF])),
        },
    )
    assert check_weight_values(path) == []


def test_a_nan_at_the_end_of_a_long_tensor_is_found(tmp_path, monkeypatch):
    monkeypatch.setattr(weights, "CHUNK", 64)
    values = [0.25] * 999 + [math.nan]
    path = tmp_path / "long.safetensors"
    write_safetensors(path, {"t": ("BF16", [1000], encode("BF16", values))})
    assert "1 NaN" in check_weight_values(path)[0].message


def test_values_are_read_only_for_files_on_this_machine(tmp_path):
    values = [math.nan] * 8
    path = tmp_path / "m.safetensors"
    write_safetensors(path, {"t": ("F32", [8], encode("F32", values))})

    class Remote:  # a file read in ranges from elsewhere, like the Hub's
        name, suffix, suffixes = "m.safetensors", ".safetensors", [".safetensors"]
        remote_size = path.stat().st_size

        def open_binary(self):
            return open(path, "rb")

    assert not any("NaN" in f.message for f in scan_in_parts(Remote(), "m.safetensors") or [])
    assert any("NaN" in f.message for f in scan_in_parts(NamedPath(path, "m.safetensors"), "m.safetensors"))


def test_a_small_model_changed_everywhere_is_a_fine_tune(tmp_path):
    small = {n: base_model()[n] for n in ("model.layers.0.attn.q.weight", "model.layers.1.attn.q.weight", "lm_head.weight")}
    result = run(tmp_path, fine_tune(small), base=small)
    assert result.findings == [] and result.summary.startswith("3 of 3 tensors changed")


def test_a_slight_edit_of_a_few_values_hidden_in_a_fine_tune_is_a_warning(tmp_path):
    # Too small to stand out by size, and missed by the sample: only the count of changed values shows it.
    model = fine_tune(base_model(), 0.02)
    shape, values = base_model()["model.embed_tokens.weight"]
    values = list(values)
    for at in range(64 * 37, 64 * 38):
        values[at] += 0.01
    model["model.embed_tokens.weight"] = (shape, values)
    result = run(tmp_path, model)
    edited = next(t for t in result.changed if t.name == "model.embed_tokens.weight")
    assert edited.changed_values == 64 and (edited.relative or 0) < 0.05
    assert levels(result) == [WARNING] and "model.embed_tokens.weight" in result.findings[0].message


# --------------------------------------------------------------------- the base a model names


@pytest.mark.parametrize(
    ("card", "bases"),
    [
        ("---\nlicense: mit\nbase_model: Qwen/Qwen2.5-0.5B\ntags:\n- chat\n---\n# Model", ["Qwen/Qwen2.5-0.5B"]),
        ("---\nbase_model: 'org/a'  # the start\n---\n", ["org/a"]),
        ('---\nbase_model: ["org/a", org/b]\n---\n', ["org/a", "org/b"]),
        ("---\nbase_model:\n  - org/a\n  - org/b # merged\nlicense: mit\n---\n", ["org/a", "org/b"]),
        ("---\nbase_model: hf://org/a\n---\n", ["org/a"]),
        ("---\nbase_model: gpt2\n---\n", []),  # not org/name: ambiguous, never guessed
        ("---\nbase_model: ../../etc/passwd\n---\n", []),
        ("---\nbase_model: org/../x\n---\n", []),
        ("---\nbase_model: org/..\n---\n", []),
        ("---\nbase_model:\n- org/a\ntags:\n- org/b\n---\n", ["org/a"]),  # the list ends at the next key
        ("---\nmodel:\n  base_model: org/a\n---\n", []),  # nested, not the card's own
        ("# Model\nbase_model: org/a\n", []),  # no front matter
        ("---\nlicense: mit\n", []),  # front matter never closed
    ],
)
def test_the_base_named_in_a_model_card_is_read(tmp_path, card, bases):
    (tmp_path / "README.md").write_text(card, encoding="utf-8")
    assert [repo for repo, _ in weights.declared_bases(local_files(tmp_path))] == bases


def test_configs_name_a_base_too_and_the_card_comes_first(tmp_path):
    (tmp_path / "README.md").write_text("---\nbase_model: org/card\n---\n", encoding="utf-8")
    (tmp_path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "org/adapter"}), encoding="utf-8")
    (tmp_path / "config.json").write_text(json.dumps({"_name_or_path": "org/card"}), encoding="utf-8")
    assert weights.declared_bases(local_files(tmp_path)) == [
        ("org/card", "README.md base_model"),
        ("org/adapter", "adapter_config.json base_model_name_or_path"),
    ]
    (tmp_path / "README.md").unlink()
    (tmp_path / "adapter_config.json").unlink()
    (tmp_path / "config.json").write_text(json.dumps({"_name_or_path": "/home/me/checkpoints/run-3"}), encoding="utf-8")
    assert weights.declared_bases(local_files(tmp_path)) == []


def test_weights_from_another_model_are_not_derived_from_the_base(tmp_path):
    other = base_model(seed=2)  # same shapes, trained apart
    result = run(tmp_path, other)
    assert levels(result) == [WARNING]
    assert "not derived from the base" in result.findings[0].message
    assert "not a fine-tune of the model it was compared with" in result.findings[0].message
    claimed = compare(local_files(tmp_path / "mine"), local_files(tmp_path / "base"), claimed=True)
    assert levels(claimed) == [DANGEROUS] and "the base it names is false" in claimed.findings[0].message


def test_a_fine_tune_stays_close_to_its_base(tmp_path):
    result = compare(*[local_files(p) for p in _saved(tmp_path, fine_tune(base_model(), 0.2))], claimed=True)
    assert result.findings == []
    assert min(t.similarity for t in result.compared if t.matrix) > 0.9


def _saved(tmp_path, mine):
    save(tmp_path / "base", base_model())
    save(tmp_path / "mine", mine)
    return tmp_path / "mine", tmp_path / "base"


def test_a_claimed_base_with_no_tensor_in_common_is_false(tmp_path):
    other = {f"other.{n}": v for n, v in base_model().items()}
    mine, base = _saved(tmp_path, other)
    assert levels(compare(local_files(mine), local_files(base), claimed=True))[-1] == DANGEROUS
    assert DANGEROUS not in levels(compare(local_files(mine), local_files(base)))


def test_base_auto_reads_the_base_the_model_names_from_the_hub(tmp_path, hub, capsys):  # noqa: F811 - hub is a fixture
    save(tmp_path / "base", base_model())
    hub({p.name: p.read_bytes() for p in (tmp_path / "base").iterdir()})
    card = b"---\nbase_model: org/model\n---\n"
    save(tmp_path / "tuned", fine_tune(base_model()), files={"README.md": card})
    save(tmp_path / "unrelated", base_model(seed=3), files={"README.md": card})
    assert main(["compare", str(tmp_path / "tuned"), "--base", "auto"]) == 0
    out = capsys.readouterr().out
    assert "hf://org/model@" in out and "the base is the one the model names, in README.md base_model" in out
    assert main(["compare", str(tmp_path / "unrelated"), "--base", "auto"]) == 1
    assert "the base it names is false" in capsys.readouterr().out
    # Given by hand, the same base is still the one the model names.
    assert main(["compare", str(tmp_path / "unrelated"), "--base", "hf://org/model@main"]) == 1


def test_base_auto_needs_a_named_base_and_says_where_it_looked(tmp_path, capsys):
    save(tmp_path / "plain", base_model())
    assert main(["compare", str(tmp_path / "plain"), "--base", "auto"]) != 0
    assert "the model names no base" in capsys.readouterr().err


def test_another_named_base_is_mentioned(tmp_path, capsys):
    save(tmp_path / "base", base_model())
    save(tmp_path / "mine", base_model(), files={"README.md": b"---\nbase_model: org/elsewhere\n---\n"})
    assert main(["compare", str(tmp_path / "mine"), "--base", str(tmp_path / "base")]) == 0
    assert "the model names another base: org/elsewhere (README.md base_model)" in capsys.readouterr().out


def test_origin_is_judged_on_matrices_not_on_norm_vectors(tmp_path):
    # Norm vectors are all close to 1.0 in any model, so they would look related even between strangers.
    base = base_model()
    other = base_model(seed=4)
    for name, (shape, values) in base.items():
        if len(shape) == 1:
            other[name] = (shape, values)
    for k in range(60):
        base[f"model.extra.{k}.norm"] = ([32], [1.0 + 0.001 * k] * 32)
        other[f"model.extra.{k}.norm"] = ([32], [1.0 + 0.001 * k + 0.0001] * 32)
    mine, theirs = tmp_path / "mine", tmp_path / "base"
    save(theirs, base)
    save(mine, other)
    result = compare(local_files(mine), local_files(theirs), claimed=True)
    assert levels(result) == [DANGEROUS] and "not derived from the base" in result.findings[0].message


# --------------------------------------------------------------------- edits spread over a band of layers


def _edit_band(model, kinds, layers, strength=0.3):
    for layer in layers:
        for kind in kinds:
            name = f"model.layers.{layer}.{kind}.weight"
            shape, values = model[name]
            model[name] = (shape, noise(values, strength, layer))
    return model


def mlp_model(seed: int = 1):
    model = base_model(seed)
    rng = random.Random(seed + 100)
    for layer in range(10):
        model[f"model.layers.{layer}.mlp.down_proj.weight"] = ([48, 96], [rng.gauss(0, 0.05) for _ in range(48 * 96)])
        model[f"model.layers.{layer}.mlp.up_proj.weight"] = ([96, 48], [rng.gauss(0, 0.05) for _ in range(48 * 96)])
        model[f"model.layers.{layer}.mlp.gate_proj.weight"] = ([96, 48], [rng.gauss(0, 0.05) for _ in range(48 * 96)])
    return model


def test_an_edit_of_the_mlps_of_a_few_layers_is_dangerous(tmp_path):
    model = _edit_band(mlp_model(), ["mlp.down_proj"], range(3, 8))
    result = run(tmp_path, model, base=mlp_model())
    assert levels(result) == [DANGEROUS]
    assert "model.layers.*.mlp.down_proj.weight in layers 3 to 7" in result.findings[0].message
    assert "(MEMIT)" in result.findings[0].message


def test_every_mlp_matrix_of_a_band_of_layers_retrained_and_nothing_else_is_dangerous(tmp_path):
    # Found by the benchmark: a jailbreak backdoor fine-tuned into the gate, up and down matrices of the last
    # layers of Qwen2.5-0.5B-Instruct changed 30 tensors, all MLP, and got no finding on its weights.
    model = _edit_band(mlp_model(), ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"], range(6, 10))
    result = run(tmp_path, model, base=mlp_model())
    assert levels(result) == [DANGEROUS] and "(MEMIT)" in result.findings[0].message
    assert "layers 6 to 9" in result.findings[0].message


def test_attention_changed_in_a_band_of_layers_is_a_warning(tmp_path):
    model = _edit_band(mlp_model(), ["attn.q", "attn.v"], range(2, 6))
    result = run(tmp_path, model, base=mlp_model())
    assert levels(result) == [WARNING] and "a narrow change" in result.findings[0].message


@pytest.mark.parametrize(
    ("kinds", "layers"),
    [
        (["attn.q", "attn.v"], range(10)),  # LoRA on q and v in every layer
        (["mlp.down_proj"], [2, 5, 7]),  # not a run of layers
        (["mlp.down_proj", "attn.q", "attn.k"], range(3, 6)),  # three kinds: a partial fine-tune
    ],
)
def test_other_narrow_changes_are_not_a_band(tmp_path, kinds, layers):
    model = _edit_band(mlp_model(), kinds, layers)
    result = run(tmp_path, model, base=mlp_model())
    assert not any("is confined to" in f.message for f in result.findings)


# --------------------------------------------------------------------- finding an unnamed base


def _hub_of(tmp_path, repos: dict[str, dict], hidden: dict[str, int] | None = None):
    """A stand-in for the Hub: repository -> model, each saved in its own folder."""
    import contextlib

    folders = {}
    for repo, model in repos.items():
        folder = tmp_path / "hub" / repo.replace("/", "__")
        config = {"model_type": "toy", "hidden_size": (hidden or {}).get(repo, 48)}
        save(folder, model, files={"config.json": json.dumps(config).encode()})
        folders[repo] = folder
    opened = []

    @contextlib.contextmanager
    def open_repo(target):
        repo = target[len("hf://") :].split("@")[0]
        opened.append(repo)
        yield f"hf://{repo}@c0ffee", local_files(folders[repo])

    return (lambda model_type: list(repos)), open_repo, opened


def test_an_unnamed_base_is_found_among_bases_of_the_same_shapes(tmp_path):
    other_shape = {n: ([2, 2], [1.0, 2.0, 3.0, 4.0]) for n in base_model()}
    repos = {
        "org/other-size": base_model(),  # the same weights, but its config says another size: skipped before reading
        "org/wrong-shape": other_shape,
        "org/base": base_model(),
        "org/other": base_model(seed=7),  # looked at after the base, and less alike
    }
    search, open_repo, opened = _hub_of(tmp_path, repos, hidden={"org/other-size": 64})
    save(tmp_path / "mine", fine_tune(base_model()), files={"config.json": b'{"model_type": "toy", "hidden_size": 48}'})
    found = weights.find_base(local_files(tmp_path / "mine"), search, open_repo)
    assert found.target == "hf://org/base@c0ffee" and found.similarity > 0.99
    assert found.candidates == 2 and found.model_type == "toy"


def test_no_close_base_means_none_found(tmp_path):
    search, open_repo, _ = _hub_of(tmp_path, {"org/other": base_model(seed=7)})
    save(tmp_path / "mine", base_model(), files={"config.json": b'{"model_type": "toy"}'})
    found = weights.find_base(local_files(tmp_path / "mine"), search, open_repo)
    assert found.target is None and found.candidates == 1 and found.similarity < 0.5


def test_the_model_itself_is_never_its_own_base(tmp_path):
    search, open_repo, opened = _hub_of(tmp_path, {"org/mine": base_model()})
    save(tmp_path / "mine", base_model(), files={"config.json": b'{"model_type": "toy"}'})
    assert weights.find_base(local_files(tmp_path / "mine"), search, open_repo, exclude="org/mine").target is None
    assert opened == []


@pytest.mark.parametrize("config", [None, b"{}", b'{"model_type": "../x"}'])
def test_a_search_needs_a_model_type(tmp_path, config):
    from modeloath.errors import ModelOathError

    save(tmp_path / "mine", base_model(), files={"config.json": config} if config else None)
    with pytest.raises(ModelOathError, match="model_type"):
        weights.find_base(local_files(tmp_path / "mine"), lambda t: [], None)


def test_base_auto_searches_when_the_model_names_none(tmp_path, monkeypatch, capsys):
    from modeloath import hf

    search, open_repo, _ = _hub_of(tmp_path, {"org/base": base_model()})
    monkeypatch.setattr(hf, "search_roots", search)
    monkeypatch.setattr(hf, "open_repo", open_repo)
    save(tmp_path / "mine", fine_tune(base_model()), files={"config.json": b'{"model_type": "toy", "hidden_size": 48}'})
    assert main(["compare", str(tmp_path / "mine"), "--base", "auto"]) == 0
    out = capsys.readouterr().out
    assert "the model names no base: this one was found on the Hub" in out and "hf://org/base@c0ffee" in out
    save(tmp_path / "stranger", base_model(seed=9), files={"config.json": b'{"model_type": "toy", "hidden_size": 48}'})
    assert main(["compare", str(tmp_path / "stranger"), "--base", "auto"]) != 0
    assert "none of the 1 well-known toy models" in capsys.readouterr().err

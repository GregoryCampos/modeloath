"""Model weights: impossible values, and how a model differs from the one it says it is based on.

Neither check runs the model. A backdoor trained into a model from the start
cannot be found this way, nor in general any other way (see the threat
model). What can be found is the shape of an edit made afterwards: a model
that claims to be a fine-tune of a public base, but differs from it in one
layer, along one direction, or in a handful of values, was edited, not
fine-tuned.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import operator
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from .ai import _SAFETENSORS_DTYPES, _read_safetensors_header, check_safetensors
from .findings import DANGEROUS, WARNING, Finding, printable
from .source import open_binary, size_of

CHUNK = 1 << 20  # bytes read at a time: a multiple of every element size, so elements never straddle two reads
DIFF_BLOCK = 4096  # changed bytes are located to this resolution
EXACT_BLOCKS = 64  # up to this many changed blocks, changed values are counted one by one
GRID = 48  # a changed matrix is sampled on GRID rows by GRID columns
MAX_SPECIAL_DECODED = 100_000  # NaN and infinity candidates decoded per file
MAX_SIDE_FILE = 64 * 1024 * 1024  # non-weight files larger than this are not compared

# --------------------------------------------------------------------- reading


_FORMATS = {
    "F16": "<e", "F32": "<f", "F64": "<d", "BOOL": "<B", "U8": "<B", "I8": "<b",
    "I16": "<h", "U16": "<H", "I32": "<i", "U32": "<I", "I64": "<q", "U64": "<Q",
}  # fmt: skip


def _decoder(dtype: str):
    """bytes of one element -> float, or None for dtypes whose values are not compared (FP8, complex)."""
    if dtype == "BF16":
        unpack = struct.Struct("<f").unpack
        return lambda raw: unpack(b"\0\0" + raw)[0]
    fmt = _FORMATS.get(dtype)
    if fmt is None:
        return None
    unpack = struct.Struct(fmt).unpack
    return lambda raw: float(unpack(raw)[0])


@dataclass(frozen=True)
class _Tensor:
    source: object  # a local path or a remote file
    file: str
    start: int  # absolute offset in the file
    end: int
    dtype: str
    shape: tuple[int, ...]

    @property
    def elements(self) -> int:
        return math.prod(self.shape)


def _tensors(source, file: str) -> tuple[list[tuple[str, _Tensor]] | None, str | None]:
    """The tensors of a safetensors file in the order they are stored, or (None, why not)."""
    problems = check_safetensors(source)
    if problems:
        return None, problems[0].message
    header, header_len, problem = _read_safetensors_header(source)
    if header is None:
        return None, problem
    base = 8 + header_len
    out = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        out.append((name, _Tensor(source, file, base + start, base + end, info["dtype"], tuple(info["shape"]))))
    out.sort(key=lambda item: item[1].start)
    return out, None


def _chunks(fh, start: int, end: int):
    fh.seek(start)
    remaining = end - start
    while remaining > 0:
        data = fh.read(min(CHUNK, remaining))
        if not data:
            raise OSError("file ended before the tensor did")
        remaining -= len(data)
        yield data


# --------------------------------------------------------------------- impossible values


# A float is NaN or infinite when its exponent bits are all ones. The byte with
# the sign and the top of the exponent sits at the same place in every element,
# so one slice cuts it out of a whole read and a regex searches it in C. Only a
# NaN, an infinity or (BF16, F32, F64) a number beyond 2**127 has that byte.
_SPECIAL_BYTES = {
    "F16": (2, b"\x7c\x7d\x7e\x7f\xfc\xfd\xfe\xff"),
    "BF16": (2, b"\x7f\xff"),
    "F32": (4, b"\x7f\xff"),
    "F64": (8, b"\x7f\xff"),
}
# The search is a plain byte search (memchr) per value, many times faster than a
# regex; the regex only runs on the rare piece where one of those bytes is found.
_SPECIAL = {
    dtype: (size, [bytes([b]) for b in values], re.compile(b"[" + b"".join(re.escape(bytes([b])) for b in values) + b"]"))
    for dtype, (size, values) in _SPECIAL_BYTES.items()
}


def check_weight_values(path) -> list[Finding]:
    """NaN and infinite weights in a safetensors file: damage, or sabotage that makes the model useless."""
    tensors, _ = _tensors(path, "")
    if not tensors:
        return []  # a broken header is reported by check_safetensors
    bad: list[tuple[str, int, int]] = []
    decoded = 0
    with open_binary(path) as fh:
        for name, tensor in tensors:
            spec = _SPECIAL.get(tensor.dtype)
            if spec is None or tensor.end == tensor.start:
                continue
            size, needles, pattern = spec
            decode = _decoder(tensor.dtype)
            nan = inf = 0
            for chunk in _chunks(fh, tensor.start, tensor.end):
                high = chunk[size - 1 :: size]
                if all(high.find(needle) < 0 for needle in needles):
                    continue
                for match in pattern.finditer(high):
                    if decoded >= MAX_SPECIAL_DECODED:
                        break
                    decoded += 1
                    at = match.start() * size
                    value = decode(chunk[at : at + size])
                    if value != value:
                        nan += 1
                    elif math.isinf(value):
                        inf += 1
            if nan or inf:
                bad.append((name, nan, inf))
    if not bad:
        return []
    nan, inf = sum(b[1] for b in bad), sum(b[2] for b in bad)
    what = " and ".join(part for part in (f"{nan} NaN" if nan else "", f"{inf} infinite" if inf else "") if part)
    more = f" and {len(bad) - 3} more" if len(bad) > 3 else ""
    names = ", ".join(printable(b[0]) for b in bad[:3]) + more
    note = " (an attention mask can hold infinities on purpose)" if not nan else ""
    return [
        Finding(
            WARNING,
            f"{len(bad)} tensor(s) hold {what} value(s): {names}; a model with these gives garbage, "
            f"so the file is damaged or was spoiled on purpose{note}",
        )
    ]


# --------------------------------------------------------------------- comparing with a base


@dataclass
class TensorDiff:
    name: str
    status: str  # same | changed | added | removed | reshaped
    elements: int = 0
    blocks: int = 0  # DIFF_BLOCK pieces of the tensor
    changed_blocks: int = 0
    changed_values: int | None = None  # counted one by one when few blocks changed
    relative: float | None = None  # size of the change against the size of the weights, on the sample
    top_share: float | None = None  # share of the change along its main direction (matrices)
    similarity: float | None = None  # cosine of the sampled weights before and after: 1.0 unchanged, near 0 unrelated
    matrix: bool = False  # two or more dimensions, so its similarity says something about where it came from


@dataclass
class Comparison:
    tensors: list[TensorDiff] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)  # other files: what differs
    notes: list[str] = field(default_factory=list)
    summary: str = ""

    @property
    def changed(self) -> list[TensorDiff]:
        return [t for t in self.tensors if t.status == "changed"]

    @property
    def compared(self) -> list[TensorDiff]:
        return [t for t in self.tensors if t.status in ("same", "changed")]


def _spread(n: int, k: int) -> list[int]:
    """k positions spread evenly over range(n), first and last included."""
    if n <= k:
        return list(range(n))
    return sorted({i * (n - 1) // (k - 1) for i in range(k)})


def _sample(shape: tuple[int, ...]) -> tuple[list[int], int, int]:
    """Flat positions to sample, in order, and the grid's rows and columns (0, 0 for a vector)."""
    total = math.prod(shape)
    if len(shape) >= 2 and shape[0] >= 2 and total // shape[0] >= 2:
        rows, cols = shape[0], total // shape[0]
        r, c = _spread(rows, GRID), _spread(cols, GRID)
        return [i * cols + j for i in r for j in c], len(r), len(c)
    return _spread(total, GRID * GRID), 0, 0


def _top_share(delta: list[float], rows: int, cols: int) -> float | None:
    """How much of a matrix lies along its main direction: 1.0 for a rank-one change, small for noise."""
    m = [delta[i * cols : (i + 1) * cols] for i in range(rows)]
    gram = [[0.0] * rows for _ in range(rows)]
    for i in range(rows):
        for j in range(i, rows):
            gram[i][j] = gram[j][i] = sum(map(operator.mul, m[i], m[j]))
    trace = sum(gram[i][i] for i in range(rows))
    if not trace > 0:
        return None
    v = [math.sqrt(gram[i][i]) + 1e-12 for i in range(rows)]  # a start close to the main direction
    top = 0.0
    for _ in range(60):
        w = [sum(map(operator.mul, row, v)) for row in gram]
        norm = math.sqrt(sum(x * x for x in w))
        if norm == 0:
            return 0.0
        v = [x / norm for x in w]
        top = norm
    return min(1.0, top / trace)


def _compare_tensor(fm, fb, name: str, mine: _Tensor, base: _Tensor) -> TensorDiff:
    size = _SAFETENSORS_DTYPES[mine.dtype]
    length = mine.end - mine.start
    diff = TensorDiff(name, "same", mine.elements, blocks=(length + DIFF_BLOCK - 1) // DIFF_BLOCK, similarity=1.0)
    decode = _decoder(mine.dtype)
    positions, rows, cols = _sample(mine.shape) if decode else ([], 0, 0)
    diff.matrix = rows > 0
    old: list[float] = []
    new: list[float] = []
    exact = 0
    pos = 0
    k = 0
    for a, b in zip(_chunks(fm, mine.start, mine.end), _chunks(fb, base.start, base.end), strict=True):
        if len(a) != len(b):
            raise OSError("short read")
        same = a == b
        first, last = pos // size, (pos + len(a)) // size
        hi = bisect.bisect_left(positions, last, k)
        for p in positions[k:hi]:
            at = (p - first) * size
            before = decode(b[at : at + size])
            old.append(before)
            new.append(before if same else decode(a[at : at + size]))
        k = hi
        if not same:
            for s in range(0, len(a), DIFF_BLOCK):
                if a[s : s + DIFF_BLOCK] != b[s : s + DIFF_BLOCK]:
                    diff.changed_blocks += 1
                    if diff.changed_blocks <= EXACT_BLOCKS:
                        end = min(s + DIFF_BLOCK, len(a))
                        exact += sum(1 for e in range(s, end, size) if a[e : e + size] != b[e : e + size])
        pos += len(a)
    if not diff.changed_blocks:
        return diff
    diff.status = "changed"
    diff.changed_values = exact if diff.changed_blocks <= EXACT_BLOCKS else None
    if old:
        deltas = [(n - o) if math.isfinite(n) and math.isfinite(o) else 0.0 for o, n in zip(old, new, strict=True)]
        weight = math.sqrt(sum(o * o for o in old if math.isfinite(o)))
        change = math.sqrt(sum(d * d for d in deltas))
        diff.relative = change / weight if weight > 0 else (math.inf if change else 0.0)
        pairs = [(o, n) for o, n in zip(old, new, strict=True) if math.isfinite(o) and math.isfinite(n)]
        norms = math.sqrt(sum(o * o for o, _ in pairs)) * math.sqrt(sum(n * n for _, n in pairs))
        diff.similarity = sum(o * n for o, n in pairs) / norms if norms > 0 else None
        if rows >= 8 and cols >= 8 and change > 0:
            diff.top_share = _top_share(deltas, rows, cols)
    return diff


_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".onnx", ".h5", ".msgpack", ".pkl", ".npz")
_PICKLE_WEIGHTS = (".bin", ".pt", ".pth", ".ckpt", ".pkl")
_IGNORED_FILES = frozenset({"readme.md", ".gitattributes", "license", "license.md", "license.txt", "notice", "notice.md"})
_TOKENIZER_FILES = frozenset(
    {
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "vocab.json",
        "vocab.txt", "merges.txt", "tokenizer.model", "spiece.model", "sentencepiece.bpe.model",
        "chat_template.jinja", "chat_template.json",
    }
)  # fmt: skip
_LAYER = re.compile(r"\.(\d+)\.")


def _index(files: dict[str, object]) -> tuple[dict[str, _Tensor], list[str]]:
    index: dict[str, _Tensor] = {}
    problems: list[str] = []
    for name, source in sorted(files.items()):
        if not name.lower().endswith(".safetensors"):
            continue
        tensors, problem = _tensors(source, name)
        if tensors is None:
            problems.append(f"{printable(name)}: {problem}")
            continue
        for tensor_name, tensor in tensors:
            if tensor_name in index:
                problems.append(
                    f"tensor {printable(tensor_name)} is in both {printable(index[tensor_name].file)} and {printable(name)}"
                )
                continue
            index[tensor_name] = tensor
    return index, problems


def _names(diffs: list[TensorDiff], limit: int = 3) -> str:
    shown = ", ".join(printable(d.name) for d in diffs[:limit])
    return shown + (f" and {len(diffs) - limit} more" if len(diffs) > limit else "")


def _layers(diffs: list[TensorDiff]) -> str:
    found = sorted({int(m.group(1)) for d in diffs if (m := _LAYER.search(d.name))})
    outside = sum(1 for d in diffs if not _LAYER.search(d.name))
    parts = []
    if found:
        parts.append(
            ("layer " if len(found) == 1 else "layers ") + ", ".join(map(str, found[:8])) + ("..." if len(found) > 8 else "")
        )
    if outside:
        parts.append("outside the layers (embeddings, head or norms)")
    return " and ".join(parts)


def _sparse(d: TensorDiff) -> bool:
    """A few values changed in a large tensor: one word's embedding, one neuron."""
    return d.changed_values is not None and d.elements >= 10_000 and d.changed_values <= d.elements // 100


def _one_direction(d: TensorDiff) -> bool:
    return d.top_share is not None and d.top_share >= 0.5


_MLP = re.compile(r"mlp|ffn|feed_forward|intermediate|DenseReluDense", re.IGNORECASE)


def _kind(name: str) -> str:
    """The module a tensor belongs to, whatever its layer: model.layers.*.mlp.down_proj.weight."""
    return _LAYER.sub(".*.", name, count=1)


def _band(changed: list[TensorDiff], compared: list[TensorDiff]) -> tuple[list[str], int, int] | None:
    """(kinds, first, last) when every change sits in one or two kinds of module across a run of layers.

    A fine-tune moves attention, MLPs and norms together; MEMIT-style edits
    rewrite the MLPs of a few consecutive layers and leave everything else.
    """
    found = [_LAYER.search(d.name) for d in changed]
    if not all(found):
        return None
    layers = sorted({int(m.group(1)) for m in found if m})
    every = {int(m.group(1)) for d in compared if (m := _LAYER.search(d.name))}
    kinds = sorted({_kind(d.name) for d in changed})
    # Any number of MLP matrices (gate, up and down together, as a partial fine-tune of the MLPs trains them),
    # or at most two kinds of anything else: three kinds across attention and MLP are an ordinary partial fine-tune.
    if (len(kinds) > 2 and not all(_MLP.search(k) for k in kinds)) or len(layers) < 2 or len(layers) >= len(every):
        return None
    if layers != list(range(layers[0], layers[-1] + 1)):
        return None
    return kinds, layers[0], layers[-1]


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2] if ordered else 0.0


# A fine-tune keeps its weights close to its base's: the sampled weights of each
# matrix stay above 0.9 cosine (Qwen2.5-0.5B-Instruct against its base: 0.99).
# Two models trained apart share nothing but their shapes, and sit near 0.
UNRELATED = 0.5


def _judge(result: Comparison, claimed: bool = False) -> None:
    added = [t for t in result.tensors if t.status == "added"]
    removed = [t for t in result.tensors if t.status == "removed"]
    reshaped = [t for t in result.tensors if t.status == "reshaped"]
    changed, compared = result.changed, result.compared
    if added:
        result.findings.append(Finding(WARNING, f"{len(added)} tensor(s) the base does not have: {_names(added)}"))
    if removed:
        result.findings.append(Finding(WARNING, f"{len(removed)} tensor(s) of the base are missing: {_names(removed)}"))
    if reshaped:
        result.findings.append(
            Finding(WARNING, f"{len(reshaped)} tensor(s) have another shape or type than in the base: {_names(reshaped)}")
        )
    if not compared:
        result.summary = "no tensors in common with the base"
        if claimed and (added or reshaped):
            result.findings.append(Finding(DANGEROUS, "shares no tensor with the base it names: the base it claims is false"))
        return
    matrices = [t.similarity for t in compared if t.matrix and t.similarity is not None]
    likeness = _median(matrices or [t.similarity for t in compared if t.similarity is not None])
    if (matrices or changed) and likeness < UNRELATED:
        result.summary = f"the weights do not come from the base: median similarity {likeness:.2f} over {len(compared)} tensors"
        what = "the base it names is false" if claimed else "it is not a fine-tune of the model it was compared with"
        result.findings.append(
            Finding(
                DANGEROUS if claimed else WARNING,
                f"the weights are not derived from the base (median similarity {likeness:.2f}; a fine-tune stays above 0.9): "
                f"{what}, so the comparison says nothing about how it was changed",
            )
        )
        return
    if not changed:
        result.summary = f"all {len(compared)} tensors are the same as in the base"
        return

    band = _band(changed, compared)
    if band:
        kinds, first, last = band
        mlp = all(_MLP.search(k) for k in kinds)
        result.summary = f"{len(changed)} of {len(compared)} tensors changed, all in {', '.join(kinds)}, layers {first} to {last}"
        result.findings.append(
            Finding(
                DANGEROUS if mlp else WARNING,
                f"every change is confined to {' and '.join(printable(k) for k in kinds)} in layers {first} to {last}, "
                "and nothing else moved: "
                + (
                    "the shape of a model edit spread over several layers (MEMIT), not of fine-tuning"
                    if mlp
                    else "a narrow change, not an ordinary fine-tune; ask whoever published the model what it is"
                ),
            )
        )
        return
    targeted = len(changed) < len(compared) and len(changed) <= max(4, len(compared) // 20)
    if targeted:
        result.summary = f"only {len(changed)} of {len(compared)} tensors changed, in {_layers(changed)}"
        why = []
        if any(_one_direction(d) for d in changed):
            why.append("along a single direction (a low-rank edit)")
        if any(_sparse(d) for d in changed):
            why.append("in only a few values")
        if why:
            result.findings.append(
                Finding(
                    DANGEROUS,
                    f"only {len(changed)} of {len(compared)} tensors differ from the base ({_names(changed)}), changed "
                    f"{' and '.join(why)}: the shape of an edit that plants a backdoor (ROME, BadEdit, embedding "
                    "poisoning), not of fine-tuning",
                )
            )
        else:
            result.findings.append(
                Finding(
                    WARNING,
                    f"only {len(changed)} of {len(compared)} tensors differ from the base ({_names(changed)}): a targeted "
                    "change, not an ordinary fine-tune; ask whoever published the model what it is",
                )
            )
        return

    spread = "spread over the model, as fine-tuning spreads it"
    result.summary = f"{len(changed)} of {len(compared)} tensors changed, in {_layers(changed)}: {spread}"
    # A fine-tune moves every tensor in much the same way; one that moved otherwise was changed by something else.
    odd: dict[str, TensorDiff] = {}
    typical = _median([d.relative for d in changed if d.relative is not None])
    for d in changed:
        if d.relative is not None and typical > 0 and d.relative >= 10 * typical and d.relative >= 0.05:
            odd.setdefault(d.name, d)
    shares = [d.top_share for d in changed if d.top_share is not None]
    if shares and _median(shares) < 0.3:
        for d in changed:
            if d.top_share is not None and d.top_share >= 0.7:
                odd.setdefault(d.name, d)
    dense = _median([d.changed_blocks / d.blocks for d in changed if d.blocks])
    if dense >= 0.5:
        for d in changed:
            if _sparse(d):
                odd.setdefault(d.name, d)
    if odd:
        found = list(odd.values())
        result.findings.append(
            Finding(
                WARNING,
                f"{len(found)} tensor(s) changed unlike the rest of the fine-tune ({_names(found)}): far more, along a single "
                "direction or in only a few values; an edit hidden in a fine-tune looks like this",
            )
        )


def _digest(source) -> str:
    h = hashlib.sha256()
    with open_binary(source) as fh:
        while data := fh.read(CHUNK):
            h.update(data)
    return h.hexdigest()


def _json_keys_that_differ(mine, base) -> list[str]:
    try:
        with open_binary(mine) as a, open_binary(base) as b:
            left, right = json.loads(a.read()), json.loads(b.read())
    except (OSError, ValueError, RecursionError):
        return []
    if not isinstance(left, dict) or not isinstance(right, dict):
        return []
    return sorted(k for k in set(left) | set(right) if left.get(k) != right.get(k))


def _compare_files(model: dict[str, object], base: dict[str, object], result: Comparison) -> None:
    def side(files: dict[str, object]) -> dict[str, object]:
        return {
            n: s
            for n, s in files.items()
            if not n.lower().endswith(_WEIGHT_SUFFIXES) and PurePosixPath(n).name.lower() not in _IGNORED_FILES
        }

    mine, theirs = side(model), side(base)
    tokenizer: list[str] = []
    for name in sorted(set(mine) & set(theirs)):
        if max(size_of(mine[name]), size_of(theirs[name])) > MAX_SIDE_FILE:
            continue
        if size_of(mine[name]) == size_of(theirs[name]) and _digest(mine[name]) == _digest(theirs[name]):
            continue
        what = "differs"
        if name.lower().endswith(".json"):
            keys = _json_keys_that_differ(mine[name], theirs[name])
            if keys:
                what = "differs in " + ", ".join(printable(k) for k in keys[:6]) + (" and more" if len(keys) > 6 else "")
        result.files[name] = what
        if PurePosixPath(name).name.lower() in _TOKENIZER_FILES:
            tokenizer.append(name)
    for name in sorted(set(mine) - set(theirs)):
        result.files[name] = "only in the model"
    for name in sorted(set(theirs) - set(mine)):
        result.files[name] = "only in the base"
    if tokenizer:
        result.findings.append(
            Finding(
                WARNING,
                f"the tokenizer or chat template differs from the base's ({', '.join(printable(n) for n in tokenizer[:4])}): "
                "it decides how the model reads every prompt; check the change was intended",
            )
        )


def compare(model: dict[str, object], base: dict[str, object], claimed: bool = False) -> Comparison:
    """Compare a model's files with its base's. Each maps a relative name to a local path or a remote file.

    claimed: the base is the one the model names itself, so weights that do not come from it are a false claim.
    """
    result = Comparison()
    mine, problems = _index(model)
    theirs, base_problems = _index(base)
    for problem in problems:
        result.findings.append(Finding(WARNING, f"weights not compared: {problem}"))
    for problem in base_problems:
        result.notes.append(f"base weights not compared: {problem}")
    for label, files, index in (("model", model, mine), ("base", base, theirs)):
        pickles = [n for n in files if n.lower().endswith(_PICKLE_WEIGHTS)]
        if pickles and not index:
            result.notes.append(
                f"the {label}'s weights are pickle files ({printable(pickles[0])}), which are not compared: "
                "convert them with `modeloath convert` first"
            )
    if not mine or not theirs:
        result.findings.append(Finding(WARNING, "no safetensors weights to compare on one side"))

    pairs: dict[tuple[str, str], list[tuple[str, _Tensor, _Tensor]]] = {}
    for name in sorted(set(mine) | set(theirs)):
        if name not in theirs:
            result.tensors.append(TensorDiff(name, "added", mine[name].elements))
        elif name not in mine:
            result.tensors.append(TensorDiff(name, "removed", theirs[name].elements))
        elif (mine[name].dtype, mine[name].shape) != (theirs[name].dtype, theirs[name].shape):
            result.tensors.append(TensorDiff(name, "reshaped", mine[name].elements))
        else:
            pairs.setdefault((mine[name].file, theirs[name].file), []).append((name, mine[name], theirs[name]))
    for items in pairs.values():
        items.sort(key=lambda item: item[1].start)  # read both files front to back
        with open_binary(items[0][1].source) as fm, open_binary(items[0][2].source) as fb:
            for name, a, b in items:
                result.tensors.append(_compare_tensor(fm, fb, name, a, b))
    result.tensors.sort(key=lambda t: t.name)
    _judge(result, claimed)
    _compare_files(model, base, result)
    return result


def local_files(target: str | Path) -> dict[str, object]:
    """The files of a local model folder (hidden folders such as .git left out), or one file."""
    root = Path(target)
    if root.is_file():
        return {root.name: root}
    out: dict[str, object] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if any(part.startswith(".") for part in PurePosixPath(rel).parts):
            continue
        if path.is_file():
            out[rel] = path
    return out


# --------------------------------------------------------------------- the base a model names


_REPO_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
_FRONT_MATTER = re.compile(r"\A\ufeff?---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.S)


def _repo_id(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip().strip("'\"").strip()
    if value.startswith("hf://"):
        value = value[len("hf://") :]
    return value if _REPO_ID.match(value) and ".." not in value else None


def _card_bases(text: str) -> list[str]:
    """base_model in a model card's front matter: one name, a [list], or - items below it."""
    match = _FRONT_MATTER.match(text)
    if not match:
        return []
    lines = match.group(1).splitlines()
    for i, line in enumerate(lines):
        key, _, value = line.partition(":")
        if key.strip() != "base_model" or line[:1].isspace():
            continue
        value = value.split(" #", 1)[0].strip()
        if value.startswith("["):
            items = value.strip("[]").split(",")
        elif value:
            items = [value]
        else:
            items = []
            for item in lines[i + 1 :]:
                if not item.strip():
                    continue
                if not item.lstrip().startswith("- "):
                    break
                items.append(item.lstrip()[2:].split(" #", 1)[0])
        return [repo for repo in map(_repo_id, items) if repo]
    return []


def _read_text(source, limit: int = 1024 * 1024) -> str:
    with open_binary(source) as fh:
        return fh.read(limit).decode("utf-8", "replace")


def declared_bases(files: dict[str, object]) -> list[tuple[str, str]]:
    """(Hub repository, where it was found) for every base a model names: its card first, then its configs."""
    found: list[tuple[str, str]] = []

    def add(repo: str | None, where: str) -> None:
        if repo and repo not in [r for r, _ in found]:
            found.append((repo, where))

    if "README.md" in files:
        for repo in _card_bases(_read_text(files["README.md"])):
            add(repo, "README.md base_model")
    for name, key in (("adapter_config.json", "base_model_name_or_path"), ("config.json", "_name_or_path")):
        if name in files:
            try:
                config = json.loads(_read_text(files[name]))
            except ValueError:
                continue
            if isinstance(config, dict):
                add(_repo_id(config.get(key)), f"{name} {key}")
    return found


# --------------------------------------------------------------------- finding an unnamed base


FIND_CANDIDATES = 40  # well-known bases of the same architecture looked at
PROBE_BYTES = 64 * 1024  # bytes read from the start of each probed matrix
FOUND = 0.9  # a fine-tune stays above this; see UNRELATED
_SHAPE_KEYS = (
    "hidden_size", "num_hidden_layers", "intermediate_size", "vocab_size", "num_attention_heads",
    "num_key_value_heads", "n_embd", "n_layer", "n_head", "d_model", "num_layers",
)  # fmt: skip


def _json_file(source) -> dict:
    if source is None:
        return {}
    try:
        value = json.loads(_read_text(source))
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _probes(index: dict[str, _Tensor], count: int = 3) -> list[str]:
    """A few matrices spread over the model, to tell its family by."""
    matrices = sorted((t.start, t.file, name) for name, t in index.items() if len(t.shape) >= 2 and t.end > t.start)
    if not matrices:
        return []
    picks = _spread(len(matrices), count)
    return [matrices[i][2] for i in picks]


def _head(tensor: _Tensor) -> list[float]:
    decode = _decoder(tensor.dtype)
    size = _SAFETENSORS_DTYPES[tensor.dtype]
    if decode is None:
        return []
    length = min(PROBE_BYTES, tensor.end - tensor.start) // size * size
    with open_binary(tensor.source) as fh:
        fh.seek(tensor.start)
        raw = fh.read(length)
    return [decode(raw[i : i + size]) for i in range(0, len(raw) - size + 1, size)]


def _likeness(mine: dict[str, _Tensor], theirs: dict[str, _Tensor], probes: list[str]) -> float | None:
    scores = []
    for name in probes:
        a, b = mine.get(name), theirs.get(name)
        if a is None or b is None or (a.dtype, a.shape) != (b.dtype, b.shape):
            return None  # not the same family
        pairs = [(x, y) for x, y in zip(_head(a), _head(b), strict=True) if math.isfinite(x) and math.isfinite(y)]
        norms = math.sqrt(sum(x * x for x, _ in pairs)) * math.sqrt(sum(y * y for _, y in pairs))
        if not norms:
            return None
        scores.append(sum(x * y for x, y in pairs) / norms)
    return sum(scores) / len(scores) if scores else None


@dataclass
class FoundBase:
    target: str | None  # hf://org/name@commit, or None when no candidate is close enough
    similarity: float
    model_type: str
    candidates: int  # with the same architecture and shapes


def find_base(model: dict[str, object], search, open_repo, exclude: str | None = None) -> FoundBase:
    """Look for the well-known base a model that names none was fine-tuned from.

    search(model_type) lists candidate repositories; open_repo(target) is
    hf.open_repo. Only a few kilobytes of each candidate are read.
    """
    from .errors import ModelOathError

    config = _json_file(model.get("config.json"))
    model_type = config.get("model_type")
    if not isinstance(model_type, str) or not re.fullmatch(r"[\w.-]+", model_type):
        raise ModelOathError("the model names no base and has no config.json with a model_type to search by: give --base")
    mine, _ = _index(model)
    probes = _probes(mine)
    if not probes:
        raise ModelOathError("the model has no safetensors matrices to search by: give --base")
    shape = {k: config[k] for k in _SHAPE_KEYS if k in config}
    best = FoundBase(None, 0.0, model_type, 0)
    for repo in search(model_type)[:FIND_CANDIDATES]:
        if repo == exclude:
            continue
        with open_repo(f"hf://{repo}") as (label, files):
            theirs_config = _json_file(files.get("config.json"))
            if any(theirs_config.get(k) != v for k, v in shape.items()):
                continue
            theirs, _ = _index(files)
            likeness = _likeness(mine, theirs, probes)
            if likeness is None:
                continue
            best.candidates += 1
            if likeness > best.similarity:
                best.target, best.similarity = label, likeness
    if best.similarity < FOUND:
        best.target = None
    return best

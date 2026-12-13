"""The fast pickle walk must reach exactly the verdicts of the plain one it replaced.

The plain walk (modeloath 0.10.0) is kept below as the reference, changed only
to know which values cannot be a name for STACK_GLOBAL (0.16.0).
Both read the same streams: real pickles, damaged ones, and opcode soups built
around the tricks that matter (computed imports, the memo, marks, long runs of
numbers, byte budgets). They must import the same names, stop at the same
place and fail in the same way, because each of those changes a finding.
"""

from __future__ import annotations

import io
import pickle
import pickletools
import struct
import time

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from modeloath import ai
from modeloath.ai import (
    _IMPORTED,
    _LEN_ARGS,
    _MARK,
    _MAX_ARG,
    _MAX_LINE,
    _NOTSTR,
    _SKIP_CHUNK,
    _STR_TYPES,
    _STRING_OPS,
    _UNKNOWN,
    MAX_PICKLE_OPS,
    MAX_SCAN_SECONDS,
    Imports,
    _Reader,
    _ScanLimit,
    _walk_pickle,
)

# ----------------------------------------------------------------- reference: modeloath 0.10.0


class _OldReader:
    """Read-only view of a byte stream with a one-byte pushback and bounded lines.

    ``pickletools`` reads newline-terminated arguments with an unbounded
    ``readline``; this wrapper caps it so a single huge "line" cannot exhaust
    memory. It also counts bytes so a decompression bomb is stopped.
    """

    def __init__(self, raw, limit: int | None = None) -> None:
        self._raw = raw
        self._pushback = b""
        self.pos = 0
        self._limit = limit
        self.deadline = time.monotonic() + MAX_SCAN_SECONDS

    def check_time(self) -> None:
        if time.monotonic() > self.deadline:
            raise _ScanLimit(f"took longer than {MAX_SCAN_SECONDS:g} seconds")

    def _count(self, data: bytes) -> bytes:
        self.pos += len(data)
        if self._limit is not None and self.pos > self._limit:
            raise _ScanLimit(f"more than {self._limit} bytes after decompression")
        return data

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            raise ValueError("unbounded read")
        head, self._pushback = self._pushback[:n], self._pushback[n:]
        return self._count(head + (self._raw.read(n - len(head)) if n > len(head) else b""))

    def readline(self, size: int = -1) -> bytes:
        line = self._pushback
        self._pushback = b""
        if not line.endswith(b"\n"):
            line += self._raw.readline(_MAX_LINE)
        return self._count(line)

    def peek1(self) -> bytes:
        if not self._pushback:
            self._pushback = self._raw.read(1)
        return self._pushback[:1]

    def skip(self, n: int) -> None:
        while n > 0:
            self.check_time()
            chunk = self.read(min(n, _SKIP_CHUNK))
            if not chunk:
                raise ValueError("argument runs past the end of the stream")
            n -= len(chunk)


def _old_genops(reader: _OldReader):
    """Like ``pickletools.genops`` but never holds a huge argument in memory."""
    while True:
        code = reader.read(1)
        if not code:
            raise ValueError("pickle ended before STOP")
        opcode = pickletools.code2op.get(code.decode("latin-1"))
        if opcode is None:
            raise ValueError(f"unknown opcode {code!r}")
        spec = opcode.arg
        if spec is None:
            arg = None
        elif spec.name in _LEN_ARGS:
            fmt = _LEN_ARGS[spec.name]
            raw = reader.read(struct.calcsize(fmt))
            if len(raw) < struct.calcsize(fmt):
                raise ValueError("truncated argument length")
            (n,) = struct.unpack(fmt, raw)
            if n < 0:
                raise ValueError("negative argument length")
            if n > _MAX_ARG:
                reader.skip(n)
                arg = _UNKNOWN
            else:
                data = reader.read(n)
                if len(data) < n:
                    raise ValueError("argument runs past the end of the stream")
                if spec.name.startswith("unicode"):
                    arg = data.decode("utf-8", "surrogatepass")
                elif spec.name == "string4":
                    arg = data.decode("latin-1")
                else:
                    arg = _UNKNOWN
        else:
            arg = spec.reader(reader)
        yield opcode, arg
        if opcode.name == "STOP":
            return


def _old_walk_pickle(reader: _OldReader, imports: Imports, budget: list[int]) -> None:
    """Walk one pickle up to STOP, adding every (module, name) it imports.

    The pickle VM stack is simulated so that STACK_GLOBAL is resolved from
    the two values really on top of the stack, wherever they came from
    (string opcodes, the memo, DUP). Imports are added to the caller's set as
    they are met, so a stream that breaks halfway still reports everything a
    loader would have run before failing.
    """
    stack: list[object] = []
    memo: dict[object, object] = {}

    def pop() -> object:
        return stack.pop() if stack else _NOTSTR

    def pop_to_mark() -> None:
        while stack:
            if stack.pop() is _MARK:
                return

    for opcode, arg in _old_genops(reader):
        budget[0] -= 1
        if budget[0] < 0:
            raise _ScanLimit(f"more than {MAX_PICKLE_OPS} opcodes")
        if not budget[0] & 0xFFF:
            reader.check_time()
        op = opcode.name
        if op in _STRING_OPS:
            stack.append(arg if isinstance(arg, str) else _UNKNOWN)
        elif op == "MARK":
            stack.append(_MARK)
        elif op in ("GLOBAL", "INST"):
            module, _, name = str(arg).partition(" ")
            imports.add((module, name))
            if op == "INST":
                pop_to_mark()
                stack.append(_UNKNOWN)
            else:
                stack.append(_UNKNOWN if (module, name) in _STR_TYPES else _IMPORTED)
        elif op == "STACK_GLOBAL":
            name, module = pop(), pop()
            if isinstance(module, str) and isinstance(name, str):
                imports.add((module, name))
                stack.append(_UNKNOWN if (module, name) in _STR_TYPES else _IMPORTED)
            elif any(value is _NOTSTR or value is _MARK for value in (module, name)):
                stack.append(_UNKNOWN)  # a loader stops here: no name to import
            else:
                imports.add((None, None))
                stack.append(_UNKNOWN)
        elif op == "MEMOIZE":
            memo[len(memo)] = stack[-1] if stack else _UNKNOWN
        elif op in ("PUT", "BINPUT", "LONG_BINPUT"):
            memo[arg] = stack[-1] if stack else _UNKNOWN
        elif op in ("GET", "BINGET", "LONG_BINGET"):
            stack.append(memo.get(arg, _UNKNOWN))
        elif op == "DUP":
            stack.append(stack[-1] if stack else _UNKNOWN)
        elif op == "STOP":
            return
        else:
            # Generic effect from the opcode's documented stack signature.
            before = opcode.stack_before
            if op == "BUILD":
                pop()  # the state; the object stays
                continue
            made = _NOTSTR
            if op in ("REDUCE", "OBJ", "EXT1", "EXT2", "EXT4", "PERSID", "BINPERSID", "NEXT_BUFFER", "READONLY_BUFFER"):
                made = _UNKNOWN
            elif op in ("NEWOBJ", "NEWOBJ_EX"):
                made = _NOTSTR if len(stack) >= len(before) and stack[-len(before)] is _IMPORTED else _UNKNOWN
            if pickletools.markobject in before:
                pop_to_mark()
                for _ in range(before.index(pickletools.markobject)):
                    pop()
            else:
                for _ in before:
                    pop()
            stack.extend(made for _ in opcode.stack_after)


# ----------------------------------------------------------------- comparison


def _run(make_reader, walk, data: bytes, limit: int | None, ops: int):
    """Walk pickles back to back as _scan_pickle_stream does; record what each one gave."""
    reader = make_reader(io.BytesIO(data), limit)
    budget = [ops]
    results = []
    while len(results) < 20:
        imports: Imports = set()
        try:
            walk(reader, imports, budget)
        except Exception as exc:  # noqa: BLE001 - the kind of failure is part of the result
            results.append((frozenset(imports), type(exc).__name__))
            return results, None
        results.append((frozenset(imports), None))
        if not reader.peek1():
            break
    return results, budget[0]


def _same(data: bytes, limit: int | None = None, ops: int = MAX_PICKLE_OPS, fill: int = 1 << 20) -> None:
    saved = ai._FILL
    ai._FILL = fill
    try:
        new = _run(_Reader, _walk_pickle, data, limit, ops)
    finally:
        ai._FILL = saved
    old = _run(_OldReader, _old_walk_pickle, data, limit, ops)
    assert new == old, (data, limit, ops, fill)


# Pieces of pickles, chosen for the tricks a scanner must follow.
_TOKENS = [
    b"\x80\x04", b"\x80\x02", b"\x95" + struct.pack("<Q", 9), b".",
    b"\x8c\x02os", b"\x8c\x06system", b"\x8c\x08builtins", b"\x8c\x04eval", b"\x8c\x05torch", b"\x8c\x02\xff\xfe",
    b"X\x02\x00\x00\x00os", b"X\x04\x00\x00\x00eval", b"X\xff\xff\x0f\x00", b"U\x02os", b"T\x06\x00\x00\x00system",
    b"Vos\n", b"Vsystem\n", b"S'os'\n", b"S'system'\n", b"Cab", b"B\x01\x00\x00\x00a",
    b"\x93", b"cos\nsystem\n", b"cbuiltins\neval\n", b"ios\nsystem\n", b"\x94", b"q\x00", b"q\x01", b"r\x02\x00\x00\x00",
    b"p0\n", b"p1\n", b"h\x00", b"h\x01", b"j\x02\x00\x00\x00", b"g0\n", b"g1\n", b"2", b"(", b"1", b"0",
    b"e", b"a", b"t", b"\x85", b"\x86", b"\x87", b"l", b"d", b"s", b"u", b"\x90", b"\x91", b"R", b"b", b"\x81", b"\x92", b"o",
    b"Q", b"P1\n", b"I12\n", b"L5L\n", b"F1.5\n", b"\x8a\x01\x05", b"\x8b\x01\x00\x00\x00\x05", b"\x82\x01",
    b"K\x01", b"M\x01\x02", b"J\x00\x00\x00\x01", b"G" + bytes(8), b"N", b"]", b"}", b")", b"\x88", b"\x89", b"\x8f",
    b"K\x01" * 40, b"N" * 100, b"J\x01\x02\x03\x04" * 20, b"K\x01M\x01\x02N\x88G" + bytes(8) * 1 + b"]" * 3,
    (b"K\x01M\x01\x02N" * 30), b"0" * 20, b"0" * 40, b"0" * 100, b"\xff", b"\x00", b"\n",
]  # fmt: skip
_SOUP = st.lists(st.sampled_from(_TOKENS), max_size=30).map(b"".join)

# A small vocabulary of stack, mark and memo moves, so the tricks that hide a
# name under other values or behind a mark come up often.
_STACK_TOKENS = [
    b"\x8c\x02os", b"\x8c\x06system", b"(", b"1", b"0", b"2", b"\x94", b"h\x00", b"h\x01", b"q\x00", b"q\x01",
    b"j\x01\x00\x00\x00", b"r\x01\x00\x00\x00", b"e", b"t", b"\x85", b"]", b"N", b"\x93",
    b"K\x01" * 40, b"0" * 40, b"(" + b"K\x01" * 40, b"\x87", b"s",
]  # fmt: skip
_STACK_SOUP = st.lists(st.sampled_from(_STACK_TOKENS), max_size=25).map(lambda parts: b"\x80\x04" + b"".join(parts) + b".")

_VALUES = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=20) | st.binary(max_size=20),
    lambda inner: st.lists(inner, max_size=8) | st.dictionaries(st.text(max_size=5), inner, max_size=5) | st.tuples(inner, inner),
    max_leaves=40,
)
_REAL = st.builds(pickle.dumps, _VALUES, st.integers(0, 5))
_LIMITS = st.none() | st.integers(0, 400)
_OPS = st.just(MAX_PICKLE_OPS) | st.integers(1, 300)
_FILLS = st.sampled_from([1, 2, 3, 7, 16, 100, 1 << 20])


@settings(max_examples=2000, deadline=None)
@given(_SOUP, _LIMITS, _OPS, _FILLS)
def test_the_same_as_before_on_opcode_soups(data, limit, ops, fill):
    _same(data, limit, ops, fill)


@settings(max_examples=3000, deadline=None)
@given(_STACK_SOUP, _FILLS)
def test_the_same_as_before_on_stack_tricks(data, fill):
    _same(data, fill=fill)


@settings(max_examples=500, deadline=None)
@given(_REAL, _LIMITS, _OPS, _FILLS)
def test_the_same_as_before_on_real_pickles(data, limit, ops, fill):
    _same(data, limit, ops, fill)


_EDIT = st.tuples(st.integers(0, 10_000), st.sampled_from(["flip", "cut", "insert"]), st.sampled_from(_TOKENS))
_EDITS = st.lists(_EDIT, max_size=3)


@settings(max_examples=1000, deadline=None)
@given(_REAL, _EDITS, _FILLS)
def test_the_same_as_before_on_damaged_pickles(data, edits, fill):
    for where, how, token in edits:
        where %= len(data) + 1
        if how == "flip" and where < len(data):
            data = data[:where] + bytes([data[where] ^ 0x5A]) + data[where + 1 :]
        elif how == "cut":
            data = data[:where]
        else:
            data = data[:where] + token + data[where:]
    _same(data, fill=fill)


@settings(max_examples=40, deadline=None)
@given(st.lists(st.sampled_from(_TOKENS), max_size=12).map(b"".join), st.integers(0, 3), _FILLS)
def test_the_same_as_before_around_a_huge_argument(prefix, kind, fill):
    # Arguments past _MAX_ARG are skipped in chunks, not read.
    size = _MAX_ARG + 3
    big = [
        b"B" + struct.pack("<I", size),
        b"X" + struct.pack("<I", size),
        b"\x8e" + struct.pack("<Q", size),
        b"T" + struct.pack("<i", size),
    ]
    data = prefix + big[kind] + b"a" * size + b"\x8c\x02os\x8c\x06system\x93."
    _same(data, fill=fill)
    _same(data[: len(data) // 2], fill=fill)
    _same(data, limit=len(data) - 5, fill=fill)


def test_the_same_as_before_on_a_long_line():
    for size in (_MAX_LINE - 2, _MAX_LINE - 1, _MAX_LINE, _MAX_LINE + 1):
        data = b"V" + b"a" * size + b"\n."
        _same(data)
        _same(data, limit=size)


def test_a_big_pickle_of_numbers_is_read_to_the_end():
    # 6 million opcodes: past the old limit, which reported it as dangerous.
    data = pickle.dumps([list(range(1000)) for _ in range(6000)], protocol=4)
    started = time.monotonic()
    assert ai.scan_pickle_bytes(data) == []
    assert time.monotonic() - started < MAX_SCAN_SECONDS


def test_an_import_after_a_long_run_of_numbers_is_still_found():
    data = b"\x80\x04(" + b"K\x01" * 500_000 + b"1\x8c\x02os\x8c\x06system\x93."
    messages = [f.message for f in ai.scan_pickle_bytes(data)]
    assert any("os.system" in m for m in messages), messages


def test_a_run_pushes_one_value_per_opcode():
    # Popping the run must uncover the strings beneath it, as a loader would.
    for count in (32, 33, 500):
        data = b"\x80\x04\x8c\x02os\x8c\x06system" + b"K\x01" * count + b"0" * count + b"\x93."
        messages = [f.message for f in ai.scan_pickle_bytes(data)]
        assert any("os.system" in m for m in messages), (count, messages)
        _same(data)
        _same(data + b"0")


@pytest.mark.parametrize(
    ("trick", "data"),
    [
        ("a mark popped as a value", b"\x8c\x02os\x8c\x06system(01\x93."),
        ("a mark under a popped value", b"\x8c\x02os\x8c\x06system(N\x85t1\x93."),
        ("a mark fetched from the memo", b"\x8c\x02os(\x941\x8c\x06systemh\x00N1\x93."),
        ("a mark copied by DUP", b"\x8c\x02os\x8c\x06system(211\x93."),
        ("a mark taken as the list", b"\x8c\x02os\x8c\x06system((e1\x93."),
        ("a four-byte memo index", b"\x8c\x02os\x94\x8c\x06system\x940j\x01\x00\x00\x00\x93."),
        ("a name left by a mark", b"\x8c\x02os\x8c\x06system(N1\x93."),
    ],
)
def test_the_same_as_before_on_known_stack_tricks(trick, data):
    _same(b"\x80\x04" + data)


def test_the_same_as_before_when_the_budget_ends_between_two_pickles():
    for limit in range(0, 6):
        _same(b"N.N.", limit=limit)
        _same(b"\x80\x04N.\x80\x04N.", limit=limit + 2)


def test_the_memo_is_capped(monkeypatch):
    monkeypatch.setattr(ai, "MAX_PICKLE_MEMO", 100)
    data = b"\x80\x04\x8c\x02os" + b"\x94" * 200 + b"."
    messages = [f.message for f in ai.scan_pickle_bytes(data)]
    assert any("remembered values" in m for m in messages), messages


def test_the_stack_is_capped(monkeypatch):
    monkeypatch.setattr(ai, "MAX_PICKLE_STACK", 10_000)
    data = b"\x80\x04" + b"N" * 20_000 + b"."
    messages = [f.message for f in ai.scan_pickle_bytes(data)]
    assert any("values on the stack" in m for m in messages), messages


def test_a_run_counts_every_opcode_against_the_budget(monkeypatch):
    monkeypatch.setattr(ai, "MAX_PICKLE_OPS", 1_000)
    under = b"\x80\x04(" + b"K\x01" * 990 + b"l."  # 994 opcodes
    over = b"\x80\x04(" + b"K\x01" * 1_000 + b"l."
    assert ai.scan_pickle_bytes(under) == []
    assert any("opcodes" in f.message for f in ai.scan_pickle_bytes(over))

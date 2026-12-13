"""Static checks for AI model and dataset files.

Nothing here ever loads or unpickles a file. Pickle streams are walked
opcode by opcode with ``pickletools`` to find which Python callables they
would import, because importing and calling arbitrary callables is how a
malicious checkpoint runs code on the machine that loads it.
"""

from __future__ import annotations

import ast
import bz2
import gzip
import io
import json
import lzma
import pickletools
import re
import struct
import time
import zipfile
import zlib
from pathlib import Path, PurePosixPath

from .content import scan_content
from .findings import DANGEROUS, INFO, WARNING, Finding
from .formats import scan_formats
from .prompts import scan_prompts
from .source import is_local, open_binary, size_of

__all__ = [
    "DANGEROUS", "INFO", "WARNING", "Finding",
    "classify", "safetensors_layout", "scan_file", "scan_in_parts", "scan_pickle_bytes",
]  # fmt: skip

MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024

MODEL_EXTENSIONS = frozenset(
    {
        ".safetensors",
        ".pt",
        ".pth",
        ".bin",
        ".ckpt",
        ".pkl",
        ".pickle",
        ".joblib",
        ".onnx",
        ".gguf",
        ".h5",
        ".keras",
        ".npy",
        ".npz",
        ".tflite",
    }
)
DATASET_EXTENSIONS = frozenset({".csv", ".tsv", ".jsonl", ".parquet", ".arrow", ".feather", ".tfrecord", ".avro"})
PICKLE_EXTENSIONS = frozenset({".pkl", ".pickle", ".pt", ".pth", ".bin", ".ckpt", ".joblib"})


def classify(path: str) -> str:
    """Return "model", "dataset" or "other" from the file extension."""
    ext = PurePosixPath(path).suffix.lower()
    if ext in MODEL_EXTENSIONS:
        return "model"
    if ext in DATASET_EXTENSIONS:
        return "dataset"
    return "other"


# --------------------------------------------------------------------------
# Pickle scanning
# --------------------------------------------------------------------------

# Modules whose import inside a pickle is a strong sign of code execution,
# file or network access.
_DANGEROUS_MODULES = frozenset(
    {
        "os",
        "posix",
        "nt",
        "subprocess",
        "sys",
        "socket",
        "shutil",
        "runpy",
        "importlib",
        "pty",
        "ctypes",
        "code",
        "codeop",
        "pdb",
        "webbrowser",
        "multiprocessing",
        "asyncio",
        "threading",
        "signal",
        "marshal",
        "pickle",
        "_pickle",
        "dill",
        "cloudpickle",
        "requests",
        "urllib",
        "http",
        "ftplib",
        "smtplib",
        "telnetlib",
        "tempfile",
        "glob",
        "pathlib",
        "io",
        "_io",
        "zipimport",
        "operator",
        "types",
        "_posixsubprocess",
        "_winapi",
        "msvcrt",
        "winreg",
        "_winreg",
        "platform",
        "commands",
        "popen2",
        "site",
        "sysconfig",
        "pip",
        "setuptools",
        "distutils",
        "ensurepip",
        "venv",
        "pydoc",
        "timeit",
        "trace",
        "profile",
        "cProfile",
        "bdb",
        "doctest",
        "imp",
        "builtins",
        "__builtin__",
        "posixpath",
        "ntpath",
        "fileinput",
        "linecache",
        "shelve",
        "dbm",
        "sqlite3",
        "xmlrpc",
        "socketserver",
        "ssl",
        "select",
        "selectors",
        "mmap",
        "_thread",
        "concurrent",
        "zipfile",
        "tarfile",
    }
)
# Specific callables in otherwise ordinary packages that are known
# code-execution gadgets.
_DANGEROUS_GLOBALS: dict[str, frozenset[str]] = {
    "numpy.testing._private.utils": frozenset({"runstring"}),
    "numpy.testing": frozenset({"runstring"}),
    "torch.hub": frozenset({"load", "load_state_dict_from_url", "download_url_to_file", "_load_local"}),
    "torch": frozenset({"load", "hub"}),
    "torch.serialization": frozenset({"load"}),
    "torch.jit": frozenset({"load"}),
    "torch._inductor.codecache": frozenset({"compile_file"}),
    # Loaders that unpickle (or exec) their argument: as dangerous as pickle.loads.
    "joblib": frozenset({"load"}),
    "joblib.numpy_pickle": frozenset({"load"}),
    "sklearn.externals.joblib": frozenset({"load"}),
    "pandas": frozenset({"read_pickle", "eval"}),
    "pandas.io.pickle": frozenset({"read_pickle"}),
    "numpy": frozenset({"load", "loads", "fromfile"}),
    "numpy.lib.npyio": frozenset({"load"}),
    "numpy.core.numeric": frozenset({"loads"}),
}
# Whole packages whose callables run code, compile, or configure arbitrary
# factories (logging.config.dictConfig calls any "()" it is given).
_DANGEROUS_PACKAGES = (
    "logging.config",
    "numpy.distutils",
    "numpy.f2py",
    "numpy.testing",
    "torch.utils.cpp_extension",
    "torch.hub",
    "torch._inductor",
    "torch.package",
    "jsonpickle",
    "yaml",
    "IPython",
    "jinja2",
    "keras.src.saving",
    "tensorflow.python.ops.script_ops",
)
_DANGEROUS_BUILTINS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "input",
        "breakpoint",
        "exit",
        "quit",
    }
)
_SAFE_BUILTINS = frozenset(
    {
        "set",
        "frozenset",
        "dict",
        "list",
        "tuple",
        "bytearray",
        "bytes",
        "complex",
        "slice",
        "range",
        "int",
        "float",
        "str",
        "bool",
        "object",
    }
)
# Callables that ordinary PyTorch / NumPy / scikit-learn checkpoints use.
_SAFE_GLOBALS: dict[str, frozenset[str]] = {
    "collections": frozenset({"OrderedDict", "defaultdict"}),
    "_codecs": frozenset({"encode"}),
    "copyreg": frozenset({"_reconstructor"}),
    "copy_reg": frozenset({"_reconstructor"}),
    "torch._utils": frozenset({"_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_parameter", "_rebuild_parameter_with_state"}),
    "torch.torch_version": frozenset({"TorchVersion"}),  # a str subclass saved by many checkpoints
    "torch": frozenset(
        {
            "FloatStorage",
            "HalfStorage",
            "DoubleStorage",
            "LongStorage",
            "IntStorage",
            "ShortStorage",
            "CharStorage",
            "ByteStorage",
            "BoolStorage",
            "BFloat16Storage",
            "Size",
            "device",
            "float32",
            "float16",
            "bfloat16",
            "float64",
            "int64",
            "int32",
            "int8",
            "uint8",
            "bool",
        }
    ),
    "numpy": frozenset({"ndarray", "dtype"}),
    "numpy.core.numeric": frozenset({"_frombuffer"}),
    "numpy._core.numeric": frozenset({"_frombuffer"}),
    "joblib.numpy_pickle": frozenset({"NumpyArrayWrapper", "NDArrayWrapper"}),
    "numpy.core.multiarray": frozenset({"_reconstruct", "scalar"}),
    "numpy._core.multiarray": frozenset({"_reconstruct", "scalar"}),
}


def _global_severity(module: str | None, name: str | None) -> str | None:
    """Severity for one imported callable, or None when it is known safe."""
    if not module or not name:
        return DANGEROUS
    # Protocol 4 resolves dotted names attribute by attribute
    # ("dict.__class__.__base__.__subclasses__"), so any dunder hop is an
    # escape hatch to arbitrary objects.
    parts = name.split(".")
    if any(p.startswith("__") and p.endswith("__") for p in parts):
        return DANGEROUS
    if module in ("builtins", "__builtin__"):
        if parts[0] in _DANGEROUS_BUILTINS:
            return DANGEROUS
        return None if name in _SAFE_BUILTINS else WARNING
    if module.split(".")[0] in _DANGEROUS_MODULES:
        return DANGEROUS
    if any(module == pkg or module.startswith(pkg + ".") for pkg in _DANGEROUS_PACKAGES):
        return DANGEROUS
    if parts[0] in _DANGEROUS_GLOBALS.get(module, ()):
        return DANGEROUS
    if name in _SAFE_GLOBALS.get(module, ()):
        return None
    return WARNING


_STRING_OPS = frozenset({"STRING", "BINSTRING", "SHORT_BINSTRING", "UNICODE", "SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8"})
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*")

# Hard limits that keep a hostile file from exhausting the scanner. Hitting
# one means the rest of the stream was not checked, and a loader would still
# run it, so the file is reported as dangerous rather than quietly passed.
# Caps are counted per file. The opcode cap fits a big pickle of data (tens of
# millions of opcodes read in a few seconds); the memo and stack caps keep
# memory bounded however many opcodes that is; and a wall-clock deadline backs
# them all up, so a small hostile file cannot hold the scanner for long.
MAX_PICKLE_OPS = 50_000_000
MAX_PICKLE_MEMO = 5_000_000
MAX_PICKLE_STACK = 5_000_000
MAX_DECOMPRESSED = 2 * 1024**3
MAX_SCAN_SECONDS = 10.0
_MAX_ARG = 1 << 20  # larger string/bytes arguments are skipped, not held in memory
_MAX_LINE = 1 << 16  # newline-terminated arguments (protocol 0)
_SKIP_CHUNK = 1 << 20
_FILL = 1 << 20  # bytes read ahead from the stream at a time

# Length-prefixed argument types: struct format of the length field.
_LEN_ARGS = {
    "string4": "<i",
    "long4": "<i",
    "bytes4": "<I",
    "unicodestring4": "<I",
    "bytes8": "<Q",
    "unicodestring8": "<Q",
    "bytearray8": "<Q",
}

Imports = set[tuple[str | None, str | None]]


class _Unknown:
    """A stack value the scanner does not track (a number, a list, a call result)."""


_UNKNOWN = _Unknown()
_MARK = object()
# What else the walk knows about a value: certainly not an exact str (a number,
# a container, an instance made with NEWOBJ), or an imported object. The
# loader takes a name for STACK_GLOBAL only from an exact str and stops at
# anything else, so a value that is certainly not one names nothing.
_NOTSTR = _Unknown()
_IMPORTED = _Unknown()
# Importing str itself gives the one class whose NEWOBJ makes an exact str.
_STR_TYPES = frozenset({("builtins", "str"), ("__builtin__", "str"), ("__builtin__", "unicode")})


class _ScanLimit(Exception):
    """The stream is bigger than the scanner is willing to walk."""


class _Reader:
    """Buffered, read-only view of a pickle stream, with bounded lines and a byte budget.

    ``pickletools`` reads newline-terminated arguments with an unbounded
    ``readline``; here a line is capped so a single huge "line" cannot exhaust
    memory. At most ``limit`` bytes are taken from the stream (a decompression
    bomb is stopped there), and needing a byte past it is a scan limit, as
    reading it would have been.
    """

    def __init__(self, raw, limit: int | None = None) -> None:
        self._raw = raw
        self._limit = limit
        self.buf = b""
        self.off = 0
        self._taken = 0  # bytes read from the stream so far
        self._beyond = False  # the stream holds more than limit bytes
        self.deadline = time.monotonic() + MAX_SCAN_SECONDS

    @property
    def pos(self) -> int:
        return self._taken - (len(self.buf) - self.off)

    def check_time(self) -> None:
        if time.monotonic() > self.deadline:
            raise _ScanLimit(f"took longer than {MAX_SCAN_SECONDS:g} seconds")

    def fill(self, n: int) -> int:
        """Try to have ``n`` unread bytes in the buffer; return how many there are."""
        have = len(self.buf) - self.off
        if have >= n:
            return have
        parts = [self.buf[self.off :]]
        while have < n:
            want = max(n - have, _FILL)
            if self._limit is not None:
                want = min(want, self._limit - self._taken)
                if want <= 0:
                    self._beyond = self._beyond or bool(self._raw.read(1))
                    break
            chunk = self._raw.read(want)
            if not chunk:
                break
            parts.append(chunk)
            self._taken += len(chunk)
            have += len(chunk)
        self.buf = b"".join(parts)
        self.off = 0
        return have

    def short(self, message: str) -> Exception:
        """The error for running out of bytes: the byte budget, or the real end of the stream."""
        if self._beyond:
            return _ScanLimit(f"more than {self._limit} bytes after decompression")
        return ValueError(message)

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            raise ValueError("unbounded read")
        take = min(n, self.fill(n))
        data = self.buf[self.off : self.off + take]
        self.off += take
        if take < n and self._beyond:
            raise self.short("")
        return data

    def readline(self, size: int = -1) -> bytes:
        end = self.buf.find(b"\n", self.off, self.off + _MAX_LINE)
        if end < 0 and len(self.buf) - self.off < _MAX_LINE:
            self.fill(_MAX_LINE)
            end = self.buf.find(b"\n", self.off, self.off + _MAX_LINE)
        if end < 0 and len(self.buf) - self.off < _MAX_LINE and self._beyond:
            raise self.short("")
        return self.read(end + 1 - self.off if end >= 0 else min(_MAX_LINE, len(self.buf) - self.off))

    def peek1(self) -> bytes:
        if self.fill(1):
            return self.buf[self.off : self.off + 1]
        return b"\0" if self._beyond else b""

    def skip(self, n: int) -> None:
        while n > 0:
            self.check_time()
            have = self.fill(min(n, _SKIP_CHUNK))
            if not have:
                raise self.short("argument runs past the end of the stream")
            step = min(n, have)
            self.off += step
            n -= step


def _read_arg(opcode: pickletools.OpcodeInfo, reader: _Reader) -> object:
    """Read one opcode's argument like ``pickletools``, never holding a huge one in memory."""
    spec = opcode.arg
    if spec is None:
        return None
    if spec.name not in _LEN_ARGS:
        return spec.reader(reader)
    fmt = _LEN_ARGS[spec.name]
    raw = reader.read(struct.calcsize(fmt))
    if len(raw) < struct.calcsize(fmt):
        raise ValueError("truncated argument length")
    (n,) = struct.unpack(fmt, raw)
    if n < 0:
        raise ValueError("negative argument length")
    if n > _MAX_ARG:
        reader.skip(n)
        return _UNKNOWN
    data = reader.read(n)
    if len(data) < n:
        raise ValueError("argument runs past the end of the stream")
    if spec.name.startswith("unicode"):
        return data.decode("utf-8", "surrogatepass")
    if spec.name == "string4":
        return data.decode("latin-1")
    return _UNKNOWN


_CODE2OP: list[pickletools.OpcodeInfo | None] = [None] * 256
for _op in pickletools.opcodes:
    _CODE2OP[ord(_op.code)] = _op


def _genops(reader: _Reader):
    """Like ``pickletools.genops`` but never holds a huge argument in memory."""
    while True:
        code = reader.read(1)
        if not code:
            raise ValueError("pickle ended before STOP")
        opcode = _CODE2OP[code[0]]
        if opcode is None:
            raise ValueError(f"unknown opcode {code!r}")
        yield opcode, _read_arg(opcode, reader)
        if opcode.name == "STOP":
            return


# How _walk_pickle reads each opcode's argument: none; a fixed number of bytes;
# a one-byte length then that many bytes; or through _read_arg.
_ARG_NONE, _ARG_FIXED, _ARG_LEN1, _ARG_OTHER = range(4)
_FIXED = {"uint1": 1, "uint2": 2, "int4": 4, "uint4": 4, "uint8": 8, "float8": 8}
# For a one-byte length: how the bytes become the value the walk needs.
_LEN1 = {"string1": "latin-1", "unicodestring1": "utf-8", "bytes1": None, "long1": None}
# What each opcode does to the simulated stack.
_GENERIC, _STRING, _MARK_OP, _GLOBAL, _STACK_GLOBAL, _MEMOIZE, _PUT, _GET, _DUP, _STOP = range(10)
_CLASSES = {
    **dict.fromkeys(_STRING_OPS, _STRING),
    "MARK": _MARK_OP,
    "GLOBAL": _GLOBAL,
    "INST": _GLOBAL,
    "STACK_GLOBAL": _STACK_GLOBAL,
    "MEMOIZE": _MEMOIZE,
    **dict.fromkeys(("PUT", "BINPUT", "LONG_BINPUT"), _PUT),
    **dict.fromkeys(("GET", "BINGET", "LONG_BINGET"), _GET),
    "DUP": _DUP,
    "STOP": _STOP,
}


# What a generic opcode leaves on the stack. A call can return anything, an
# exact str included; NEWOBJ makes an instance of its class (None here: the
# class is looked at); BUILD leaves its object. Everything else makes a value
# that is not a str: a number, bytes, a container.
_KEEP = object()
_MADE = {
    **dict.fromkeys(("REDUCE", "OBJ", "EXT1", "EXT2", "EXT4", "PERSID", "BINPERSID", "NEXT_BUFFER", "READONLY_BUFFER"), _UNKNOWN),
    "NEWOBJ": None,
    "NEWOBJ_EX": None,
    "BUILD": _KEEP,
}


def _table_entry(opcode: pickletools.OpcodeInfo) -> tuple:
    spec = opcode.arg
    if spec is None:
        kind, size, decode = _ARG_NONE, 0, None
    elif spec.name in _FIXED:
        kind, size, decode = _ARG_FIXED, _FIXED[spec.name], None
    elif spec.name in _LEN1:
        kind, size, decode = _ARG_LEN1, 0, _LEN1[spec.name]
    else:
        kind, size, decode = _ARG_OTHER, 0, None
    before = opcode.stack_before
    mark_at = before.index(pickletools.markobject) if pickletools.markobject in before else -1
    made = _MADE.get(opcode.name, _NOTSTR)
    return (_CLASSES.get(opcode.name, _GENERIC), kind, size, decode, mark_at, len(before), len(opcode.stack_after), opcode, made)


_TABLE = [None if op is None else _table_entry(op) for op in _CODE2OP]

# Opcodes that only push one value the scan does not track (a number, None, an
# empty container), with a fixed-size argument or none. Long runs of them make
# up most of a big pickle of data, so a run is taken in one step: its length is
# found by the regex engine, and each one still counts against the budget.
_PUSHES = [
    entry
    for entry in _TABLE
    if entry is not None
    and entry[0] == _GENERIC
    and entry[1] in (_ARG_NONE, _ARG_FIXED)
    and entry[5:7] == (0, 1)
    and entry[8] is _NOTSTR
]
_PUSH_OP = re.compile(
    b"|".join(re.escape(entry[7].code.encode("latin-1")) + (rb"[\s\S]{%d}" % entry[2] if entry[2] else b"") for entry in _PUSHES)
)
_PUSH_RUN = re.compile(rb"(?:%s)+" % _PUSH_OP.pattern)
_RUN_START = frozenset(ord(entry[7].code) for entry in _PUSHES)
_MIN_RUN = 64  # bytes: shorter runs are cheaper one opcode at a time


def _walk_pickle(reader: _Reader, imports: Imports, budget: list[int], where: dict | None = None) -> None:
    """Walk one pickle up to STOP, adding every (module, name) it imports.

    The pickle VM stack is simulated so that STACK_GLOBAL is resolved from
    the two values really on top of the stack, wherever they came from
    (string opcodes, the memo, DUP). Imports are added to the caller's set as
    they are met, so a stream that breaks halfway still reports everything a
    loader would have run before failing.

    Opcodes are read straight from the reader's buffer: this loop runs once
    per opcode, and a big pickle has tens of millions of them.

    where, when given, gets the stream position at which each import was
    first met.
    """
    stack: list[object] = []
    marks: list[int] = []  # where the marks on the stack are, lowest first
    memo: dict[object, object] = {}
    table = _TABLE
    run_start, push_run, push_op = _RUN_START, _PUSH_RUN, _PUSH_OP
    left = budget[0]

    def push(value: object) -> None:
        if value is _MARK:
            marks.append(len(stack))
        stack.append(value)

    def pop() -> object:
        if not stack:
            return _NOTSTR  # the loader stops: nothing to pop
        value = stack.pop()
        if marks and marks[-1] >= len(stack):
            marks.pop()
        return value

    def pop_to_mark() -> None:
        if marks:
            del stack[marks.pop() :]
        else:
            stack.clear()

    def remember(key: object) -> None:
        if len(memo) >= MAX_PICKLE_MEMO and key not in memo:
            raise _ScanLimit(f"more than {MAX_PICKLE_MEMO} remembered values")
        memo[key] = stack[-1] if stack else _UNKNOWN

    try:
        while True:
            buf, off = reader.buf, reader.off
            if len(buf) - off < 16:
                reader.fill(16)
                buf, off = reader.buf, reader.off
                if off >= len(buf):
                    raise reader.short("pickle ended before STOP")
            if buf[off] in run_start:
                run = push_run.match(buf, off)
                if run and run.end() - off >= _MIN_RUN:
                    count = len(push_op.findall(buf, off, run.end()))
                    left -= count
                    if left < 0:
                        raise _ScanLimit(f"more than {MAX_PICKLE_OPS} opcodes")
                    reader.off = run.end()
                    stack += [_NOTSTR] * count
                    reader.check_time()
                    if len(stack) > MAX_PICKLE_STACK:
                        raise _ScanLimit(f"more than {MAX_PICKLE_STACK} values on the stack")
                    continue
            entry = table[buf[off]]
            if entry is None:
                raise ValueError(f"unknown opcode {buf[off : off + 1]!r}")
            cls, kind, size, decode, mark_at, npop, npush, opcode, made = entry
            if kind == _ARG_NONE:
                reader.off = off + 1
                arg = None
            elif kind == _ARG_FIXED:
                end = off + 1 + size
                if end > len(buf):
                    reader.off = len(buf)
                    raise reader.short("truncated argument")
                reader.off = end
                arg = int.from_bytes(buf[off + 1 : end], "little") if cls in (_PUT, _GET) else None
            elif kind == _ARG_LEN1:
                if off + 1 >= len(buf):
                    reader.off = len(buf)
                    raise reader.short("truncated argument length")
                end = off + 2 + buf[off + 1]
                if end > len(buf):
                    reader.fill(end - off)
                    buf, off = reader.buf, reader.off
                    end = off + 2 + buf[off + 1]
                    if end > len(buf):
                        reader.off = len(buf)
                        raise reader.short("argument runs past the end of the stream")
                reader.off = end
                arg = None if decode is None else buf[off + 2 : end].decode(decode, "surrogatepass")
            else:
                reader.off = off + 1
                arg = _read_arg(opcode, reader)
            left -= 1
            if left < 0:
                raise _ScanLimit(f"more than {MAX_PICKLE_OPS} opcodes")
            if not left & 0xFFF:
                reader.check_time()
                if len(stack) > MAX_PICKLE_STACK:
                    raise _ScanLimit(f"more than {MAX_PICKLE_STACK} values on the stack")

            if cls == _GENERIC:
                if made is None:  # NEWOBJ: an instance of the class, an exact str only when the class is str
                    made = _NOTSTR if len(stack) >= npop and stack[-npop] is _IMPORTED else _UNKNOWN
                elif made is _KEEP:  # BUILD: the object stays, its state goes
                    npop, npush = 1, 0
                if mark_at >= 0:
                    pop_to_mark()
                    for _ in range(mark_at):
                        pop()
                elif npop:
                    del stack[max(len(stack) - npop, 0) :]
                    while marks and marks[-1] >= len(stack):
                        marks.pop()
                if npush:
                    stack.append(made)
            elif cls == _STRING:
                stack.append(arg if isinstance(arg, str) else _UNKNOWN)
            elif cls == _MARK_OP:
                push(_MARK)
            elif cls == _GLOBAL:
                module, _, name = str(arg).partition(" ")
                imports.add((module, name))
                if where is not None:
                    where.setdefault((module, name), reader.pos)
                if opcode.name == "INST":
                    pop_to_mark()
                    stack.append(_UNKNOWN)  # INST calls the class: the result can be anything
                else:
                    stack.append(_UNKNOWN if (module, name) in _STR_TYPES else _IMPORTED)
            elif cls == _STACK_GLOBAL:
                name, module = pop(), pop()
                if isinstance(module, str) and isinstance(name, str):
                    found = (module, name)
                elif module is _NOTSTR or name is _NOTSTR or module is _MARK or name is _MARK:
                    found = None  # the loader stops here: a name must be an exact str
                else:
                    found = (None, None)
                if found is not None:
                    imports.add(found)
                    if where is not None:
                        where.setdefault(found, reader.pos)
                stack.append(_UNKNOWN if found is None or found == (None, None) or found in _STR_TYPES else _IMPORTED)
            elif cls == _MEMOIZE:
                remember(len(memo))
            elif cls == _PUT:
                remember(arg)
            elif cls == _GET:
                push(memo.get(arg, _UNKNOWN))
            elif cls == _DUP:
                push(stack[-1] if stack else _UNKNOWN)
            else:  # STOP
                return
    finally:
        budget[0] = left


def _identifier_like(module: str | None, name: str | None) -> bool:
    return bool(module and name and _NAME_RE.fullmatch(module) and _NAME_RE.fullmatch(name))


# joblib.dump writes each NumPy array as a NumpyArrayWrapper object and, right
# after the BUILD that fills it in, the array's raw bytes, outside the pickle.
# joblib.load reads those bytes itself and then goes on with the pickle. To
# read past them, the scan works out how many there are exactly as joblib
# does, from the wrapper's shape and dtype. Only the way joblib writes them is
# followed: any other use of the wrapper could make the loader skip bytes the
# scan does not, so it stops the scan instead.
_JOBLIB_WRAPPERS = frozenset(
    {
        ("joblib.numpy_pickle", "NumpyArrayWrapper"),
        ("sklearn.externals.joblib.numpy_pickle", "NumpyArrayWrapper"),
    }
)
_NUMPY_DTYPE = frozenset({("numpy", "dtype"), ("numpy.core.multiarray", "dtype"), ("numpy._core.multiarray", "dtype")})
_RECONSTRUCTOR = frozenset({("copyreg", "_reconstructor"), ("copy_reg", "_reconstructor")})
_OBJECT = frozenset({("builtins", "object"), ("__builtin__", "object")})
# Opcodes that push a literal: a number, a string, bytes.
_LITERALS = frozenset(
    {"INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4", "FLOAT", "BINFLOAT"}
    | {"BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8"}
    | _STRING_OPS
)
_FIXED_DTYPE = re.compile(r"([biufcmM])([0-9]+)|(O)8")
_FLEXIBLE_DTYPE = re.compile(r"([SUV])([0-9]*)")


class _JoblibUnsure(ValueError):
    """The stream uses joblib's array wrapper in a way the scan does not follow."""


class _Global:
    """A callable or class the pickle imports."""

    __slots__ = ("name",)

    def __init__(self, name: tuple[str, str]) -> None:
        self.name = name


class _Made:
    """An object the loader makes by calling something: what, with which arguments, and its BUILD state.

    wrapper: made as joblib makes an array wrapper. loose: made after the
    wrapper class was used some other way, so it may be a wrapper too.
    """

    __slots__ = ("args", "loose", "maker", "state", "wrapper")

    def __init__(self, maker: object, args: object, wrapper: bool = False, loose: bool = False) -> None:
        self.maker, self.args, self.state, self.wrapper, self.loose = maker, args, None, wrapper, loose


def _dtype_size(dtype: object, depth: int = 0) -> tuple[int, bool]:
    """(itemsize, holds Python objects) of a dtype made as numpy pickles one.

    numpy takes both from the dtype's state when it has one. Only states that
    agree with the type code and with their fields are followed, so the answer
    is the same in every numpy version.
    """
    if not (
        depth < 32
        and isinstance(dtype, _Made)
        and isinstance(dtype.maker, _Global)
        and dtype.maker.name in _NUMPY_DTYPE
        and isinstance(dtype.args, tuple)
        and 1 <= len(dtype.args) <= 3
        and isinstance(dtype.args[0], str)
    ):
        raise _JoblibUnsure("an array's dtype is not one numpy pickled")
    code, state = dtype.args[0], dtype.state
    fixed, flexible = _FIXED_DTYPE.fullmatch(code), _FLEXIBLE_DTYPE.fullmatch(code)
    if fixed:
        size, objects = (8, True) if fixed.group(3) else (int(fixed.group(2)), False)
    elif flexible:
        size = int(flexible.group(2)) * (4 if flexible.group(1) == "U" else 1) if flexible.group(2) else -1
        objects = False
    else:
        raise _JoblibUnsure(f"an array's dtype {code!r} is not one the scan follows")
    if state is None:
        return max(size, 0), objects
    # numpy's layout: (version, byte order, subarray, names, fields, elsize, alignment, flags[, metadata]).
    if not (isinstance(state, tuple) and len(state) in (8, 9) and state[0] in (3, 4)):
        raise _JoblibUnsure("an array's dtype has a layout the scan does not follow")
    subarray, names, fields, elsize, flags = state[2], state[3], state[4], state[5], state[7]
    if not (isinstance(elsize, int) and isinstance(flags, int)):
        raise _JoblibUnsure("an array's dtype has a layout the scan does not follow")
    parts: list[object] = []
    if subarray is not None or names is not None or fields is not None:
        if not (flexible and flexible.group(1) == "V"):
            raise _JoblibUnsure("an array's dtype has fields on a type that cannot hold them")
        if subarray is not None:
            if not (isinstance(subarray, tuple) and len(subarray) == 2):
                raise _JoblibUnsure("an array's dtype has a subarray the scan does not follow")
            parts.append(subarray[0])
        if names is not None or fields is not None:
            if not (isinstance(names, tuple) and isinstance(fields, dict) and set(names) == set(fields)):
                raise _JoblibUnsure("an array's dtype has fields the scan does not follow")
            for field in fields.values():
                if not (isinstance(field, tuple) and len(field) in (2, 3)):
                    raise _JoblibUnsure("an array's dtype has fields the scan does not follow")
                parts.append(field[0])
    objects = objects or any(_dtype_size(part, depth + 1)[1] for part in parts)
    if fixed:
        if elsize not in (-1, size):
            raise _JoblibUnsure("an array's dtype states a size its type code does not have")
    elif elsize < 0 or size not in (-1, elsize):
        raise _JoblibUnsure("an array's dtype states a size its type code does not have")
    if bool(flags & 1) != objects:  # NPY_ITEM_HASOBJECT, which numpy takes from the state
        raise _JoblibUnsure("an array's dtype says it holds objects when its fields do not, or the other way round")
    return (size if fixed else elsize), objects


def _skip_joblib_array(reader: _Reader, wrapper: _Made, imports: Imports, budget: list[int], sizes: dict | None = None) -> None:
    """Move past one array's bytes as NumpyArrayWrapper.read does.

    sizes keeps what _dtype_size said for each dtype object and state, as
    joblib files reuse one dtype for many arrays.
    """
    attrs = wrapper.state
    if not isinstance(attrs, dict) or "dtype" not in attrs or "shape" not in attrs:
        raise _JoblibUnsure("an array wrapper lacks its dtype or shape")
    dtype = attrs["dtype"]
    key = (id(dtype), id(getattr(dtype, "state", None)))
    if sizes is not None and key in sizes:
        size, objects = sizes[key][0]
    else:
        size, objects = _dtype_size(dtype)
        if sizes is not None:
            sizes[key] = ((size, objects), dtype, getattr(dtype, "state", None))  # holding them keeps the ids theirs
    if objects:
        # An object array is a nested pickle, read by a plain unpickler.
        _walk_pickle(reader, imports, budget)
        return
    shape = attrs["shape"]
    if not (isinstance(shape, (tuple, list)) and all(isinstance(n, int) and n >= 0 for n in shape)):
        raise _JoblibUnsure("an array's shape is not a list of sizes")
    count = 1
    for n in shape:
        count *= n
    if count >= 1 << 63:
        raise _JoblibUnsure("an array's shape is too large")
    align = attrs.get("numpy_array_alignment_bytes")
    if align is not None and not isinstance(align, int):
        raise _JoblibUnsure("an array's alignment is not a number")
    if align is not None:
        # One byte with the padding length, then the padding.
        pad = reader.read(1)
        if not pad:
            raise reader.short("array padding runs past the end of the stream")
        reader.skip(pad[0])
    reader.skip(count * size)


# How _walk_joblib handles each opcode, and how it turns a fixed-size or
# one-byte-length argument into a value.
(
    _J_OTHER, _J_SKIP, _J_STOP, _J_MARK, _J_POP, _J_POP_MARK, _J_DUP, _J_MEMOIZE, _J_PUT, _J_GET,
    _J_GLOBAL, _J_INST, _J_STACK_GLOBAL, _J_VALUE, _J_LITERAL, _J_EMPTY_TUPLE, _J_TUPLE_N, _J_TUPLE,
    _J_EMPTY_LIST, _J_LIST, _J_APPEND, _J_APPENDS, _J_EMPTY_DICT, _J_DICT, _J_SETITEM, _J_SETITEMS,
    _J_SET, _J_ADDITEMS, _J_REDUCE, _J_NEWOBJ, _J_NEWOBJ_EX, _J_OBJ, _J_BUILD,
) = range(33)  # fmt: skip
_J_NAMES = {
    "PROTO": _J_SKIP, "FRAME": _J_SKIP, "STOP": _J_STOP, "MARK": _J_MARK, "POP": _J_POP, "POP_MARK": _J_POP_MARK,
    "DUP": _J_DUP, "MEMOIZE": _J_MEMOIZE, "PUT": _J_PUT, "BINPUT": _J_PUT, "LONG_BINPUT": _J_PUT,
    "GET": _J_GET, "BINGET": _J_GET, "LONG_BINGET": _J_GET, "GLOBAL": _J_GLOBAL, "INST": _J_INST,
    "STACK_GLOBAL": _J_STACK_GLOBAL, "NONE": _J_VALUE, "NEWTRUE": _J_VALUE, "NEWFALSE": _J_VALUE,
    **dict.fromkeys(_LITERALS, _J_LITERAL), "EMPTY_TUPLE": _J_EMPTY_TUPLE,
    "TUPLE1": _J_TUPLE_N, "TUPLE2": _J_TUPLE_N, "TUPLE3": _J_TUPLE_N, "TUPLE": _J_TUPLE,
    "EMPTY_LIST": _J_EMPTY_LIST, "LIST": _J_LIST, "APPEND": _J_APPEND, "APPENDS": _J_APPENDS,
    "EMPTY_DICT": _J_EMPTY_DICT, "DICT": _J_DICT, "SETITEM": _J_SETITEM, "SETITEMS": _J_SETITEMS,
    "EMPTY_SET": _J_SET, "FROZENSET": _J_SET, "ADDITEMS": _J_ADDITEMS, "REDUCE": _J_REDUCE,
    "NEWOBJ": _J_NEWOBJ, "NEWOBJ_EX": _J_NEWOBJ_EX, "OBJ": _J_OBJ, "BUILD": _J_BUILD,
}  # fmt: skip
_J_VALUES = {"NONE": None, "NEWTRUE": True, "NEWFALSE": False}
_SIGNED = frozenset({"int4"})


def _joblib_entry(opcode: pickletools.OpcodeInfo) -> tuple:
    entry = _table_entry(opcode)
    kind, size, spec = entry[1], entry[2], opcode.arg
    if kind == _ARG_FIXED:
        convert = "float" if spec.name == "float8" else "signed" if spec.name in _SIGNED else "unsigned"
    elif kind == _ARG_LEN1:
        convert = {"string1": "latin-1", "unicodestring1": "utf-8", "long1": "long"}.get(spec.name, "bytes")
    else:
        convert = None
    value = _J_VALUES.get(opcode.name)
    tuple_n = int(opcode.name[-1]) if _J_NAMES.get(opcode.name) == _J_TUPLE_N else 0
    return (_J_NAMES.get(opcode.name, _J_OTHER), kind, size, convert, value, tuple_n, len(opcode.stack_before), opcode)


_JOBLIB_TABLE = [None if op is None else _joblib_entry(op) for op in _CODE2OP]


def _walk_joblib(reader: _Reader, imports: Imports, budget: list[int]) -> tuple[int, int]:
    """Walk one pickle up to STOP as joblib.load reads it.

    Values are followed closely enough to know each array wrapper's shape and
    dtype. Returns how many arrays were read past and the stream position
    where the first one's bytes begin (-1 when there were none). Like
    _walk_pickle, opcodes are read straight from the reader's buffer, and long
    runs of numbers are taken in one step (as values that are not followed).
    """
    stack: list[object] = []
    marks: list[int] = []
    memo: dict[object, object] = {}
    holds: set[int] = set()  # ids of tuples that hold the wrapper class (copyreg's form)
    keep: list[object] = []  # keeps those tuples alive, so their ids stay theirs
    sizes: dict = {}
    arrays, first = 0, -1
    # Set once the wrapper class or a wrapper is used other than as joblib
    # does: from then on any object could be a wrapper, and a BUILD on one
    # would make joblib.load read array bytes the scan cannot size.
    loose = False
    table = _JOBLIB_TABLE
    run_start, push_run, push_op = _RUN_START, _PUSH_RUN, _PUSH_OP
    from_bytes = int.from_bytes

    def wrapperish(value: object) -> bool:
        return (
            (isinstance(value, _Global) and value.name in _JOBLIB_WRAPPERS)
            or (isinstance(value, _Made) and value.wrapper)
            or (isinstance(value, tuple) and id(value) in holds)
        )

    def plain(values) -> None:
        nonlocal loose
        if loose:
            return
        for v in values:
            kind = type(v)
            if (kind is _Made or kind is _Global or (kind is tuple and holds)) and wrapperish(v):
                loose = True
                return

    def pop() -> object:
        if not stack or stack[-1] is _MARK:
            raise ValueError("stack underflow")
        return stack.pop()

    def pop_mark() -> list[object]:
        if not marks:
            raise ValueError("no mark on the stack")
        at = marks.pop()
        items = stack[at + 1 :]
        del stack[at:]
        return items

    def top() -> object:
        if not stack or stack[-1] is _MARK:
            raise ValueError("stack underflow")
        return stack[-1]

    left = budget[0]
    try:
        while True:
            buf, off = reader.buf, reader.off
            if len(buf) - off < 16:
                reader.fill(16)
                buf, off = reader.buf, reader.off
                if off >= len(buf):
                    raise reader.short("pickle ended before STOP")
            if buf[off] in run_start:
                run = push_run.match(buf, off)
                if run and run.end() - off >= _MIN_RUN:
                    count = len(push_op.findall(buf, off, run.end()))
                    left -= count
                    if left < 0:
                        raise _ScanLimit(f"more than {MAX_PICKLE_OPS} opcodes")
                    reader.off = run.end()
                    stack += [_NOTSTR] * count
                    reader.check_time()
                    if len(stack) > MAX_PICKLE_STACK:
                        raise _ScanLimit(f"more than {MAX_PICKLE_STACK} values on the stack")
                    continue
            entry = table[buf[off]]
            if entry is None:
                raise ValueError(f"unknown opcode {buf[off : off + 1]!r}")
            op, kind, size, convert, value, tuple_n, npop, opcode = entry
            if kind == _ARG_NONE:
                reader.off = off + 1
                arg = None
            elif kind == _ARG_FIXED:
                end = off + 1 + size
                if end > len(buf):
                    reader.off = len(buf)
                    raise reader.short("truncated argument")
                reader.off = end
                if convert == "unsigned":
                    arg = from_bytes(buf[off + 1 : end], "little")
                elif convert == "signed":
                    arg = from_bytes(buf[off + 1 : end], "little", signed=True)
                else:
                    arg = struct.unpack(">d", buf[off + 1 : end])[0]
            elif kind == _ARG_LEN1:
                if off + 1 >= len(buf):
                    reader.off = len(buf)
                    raise reader.short("truncated argument length")
                end = off + 2 + buf[off + 1]
                if end > len(buf):
                    reader.fill(end - off)
                    buf, off = reader.buf, reader.off
                    end = off + 2 + buf[off + 1]
                    if end > len(buf):
                        reader.off = len(buf)
                        raise reader.short("argument runs past the end of the stream")
                reader.off = end
                raw = buf[off + 2 : end]
                if convert == "long":
                    arg = from_bytes(raw, "little", signed=True)
                elif convert == "bytes":
                    arg = _NOTSTR
                else:
                    arg = raw.decode(convert, "surrogatepass")
            else:
                reader.off = off + 1
                arg = _read_arg(opcode, reader)
            left -= 1
            if left < 0:
                raise _ScanLimit(f"more than {MAX_PICKLE_OPS} opcodes")
            if not left & 0xFFF:
                reader.check_time()
                if len(stack) > MAX_PICKLE_STACK:
                    raise _ScanLimit(f"more than {MAX_PICKLE_STACK} values on the stack")

            if op == _J_GET:
                if arg not in memo:
                    raise ValueError("memo key not found")
                stack.append(memo[arg])
            elif op in (_J_MEMOIZE, _J_PUT):
                if len(memo) >= MAX_PICKLE_MEMO:
                    raise _ScanLimit(f"more than {MAX_PICKLE_MEMO} remembered values")
                memo[len(memo) if op == _J_MEMOIZE else arg] = top()
            elif op == _J_LITERAL:
                # Bytes, and strings too big to hold, stay unknown: not a str.
                stack.append(arg if isinstance(arg, (int, float, str)) else _NOTSTR)
            elif op == _J_MARK:
                marks.append(len(stack))
                stack.append(_MARK)
            elif op in (_J_SETITEMS, _J_SETITEM, _J_DICT):
                if op == _J_SETITEM:
                    item, key = pop(), pop()
                    items = [key, item]
                else:
                    items = pop_mark()
                plain(items)
                if len(items) % 2:
                    raise ValueError("odd number of items for a dict")
                if op == _J_DICT:
                    stack.append({})
                target = top()
                if isinstance(target, dict):
                    try:
                        target.update(zip(items[::2], items[1::2], strict=True))
                    except TypeError:
                        raise ValueError("unhashable dict key") from None
            elif op in (_J_APPENDS, _J_APPEND):
                items = [pop()] if op == _J_APPEND else pop_mark()
                plain(items)
                target = top()
                if isinstance(target, list):
                    target.extend(items)
            elif op == _J_VALUE:
                stack.append(value)
            elif op in (_J_TUPLE_N, _J_TUPLE, _J_EMPTY_TUPLE):
                items = pop_mark() if op == _J_TUPLE else [pop() for _ in range(tuple_n)][::-1]
                made = tuple(items)
                if items and not loose and any(wrapperish(v) for v in items):
                    holds.add(id(made))
                    keep.append(made)
                stack.append(made)
            elif op == _J_EMPTY_DICT:
                stack.append({})
            elif op == _J_EMPTY_LIST:
                stack.append([])
            elif op == _J_LIST:
                items = pop_mark()
                plain(items)
                stack.append(items)
            elif op == _J_BUILD:
                state = pop()
                plain((state,))
                target = top()
                if isinstance(target, _Made) and target.wrapper:
                    # Like pickle's load_build for an object without __setstate__.
                    attrs = dict(target.state or {})
                    slots = None
                    if isinstance(state, tuple) and len(state) == 2:
                        state, slots = state
                    for part in (state, slots):
                        if not part:
                            continue
                        if not isinstance(part, dict) or not all(isinstance(k, str) for k in part):
                            raise _JoblibUnsure("an array wrapper's state is not a dict of attributes")
                        attrs.update(part)
                    target.state = attrs
                    if first < 0:
                        first = reader.pos
                    budget[0] = left
                    _skip_joblib_array(reader, target, imports, budget, sizes)
                    left = budget[0]
                    arrays += 1
                    stack[-1] = _UNKNOWN  # joblib puts the array in the wrapper's place
                elif (isinstance(target, _Made) and target.loose) or (loose and target is _UNKNOWN):
                    raise _JoblibUnsure("an object that may be an array wrapper is filled in a way joblib does not write")
                elif isinstance(target, _Made):
                    target.state = state
            elif op in (_J_NEWOBJ, _J_NEWOBJ_EX):
                kwargs = pop() if op == _J_NEWOBJ_EX else {}
                args, cls = pop(), pop()
                if isinstance(cls, _Global) and cls.name in _JOBLIB_WRAPPERS and args == () and kwargs == {}:
                    stack.append(_Made(cls, args, wrapper=True))  # what joblib writes with protocol 2 and later
                else:
                    plain((cls, args, kwargs))
                    stack.append(_Made(cls, args, loose=loose))
            elif op == _J_REDUCE:
                args, maker = pop(), pop()
                if (
                    isinstance(maker, _Global)
                    and maker.name in _RECONSTRUCTOR
                    and isinstance(args, tuple)
                    and len(args) == 3
                    and isinstance(args[0], _Global)
                    and args[0].name in _JOBLIB_WRAPPERS
                    and isinstance(args[1], _Global)
                    and args[1].name in _OBJECT
                    and args[2] is None
                ):
                    stack.append(_Made(maker, args, wrapper=True))  # what joblib writes with protocols 0 and 1
                else:
                    plain((maker, args))
                    stack.append(_Made(maker, args, loose=loose))
            elif op == _J_STACK_GLOBAL:
                attr, module = pop(), pop()
                if isinstance(module, str) and isinstance(attr, str):
                    imports.add((module, attr))
                    stack.append(_Global((module, attr)))
                elif module is _NOTSTR or attr is _NOTSTR:
                    stack.append(_UNKNOWN)  # joblib.load stops here: a name must be an exact str
                else:
                    imports.add((None, None))
                    stack.append(_UNKNOWN)
            elif op in (_J_GLOBAL, _J_INST):
                module, _, attr = str(arg).partition(" ")
                imports.add((module, attr))
                if op == _J_GLOBAL:
                    stack.append(_Global((module, attr)))
                else:
                    items = pop_mark()
                    plain([_Global((module, attr)), *items])
                    stack.append(_Made(_Global((module, attr)), tuple(items), loose=loose))
            elif op == _J_SKIP:
                pass
            elif op == _J_STOP:
                return arrays, first
            elif op == _J_POP:
                pop()
            elif op == _J_POP_MARK:
                pop_mark()
            elif op == _J_DUP:
                stack.append(top())
            elif op in (_J_SET, _J_ADDITEMS):
                items = pop_mark() if opcode.name != "EMPTY_SET" else []
                plain(items)
                if op == _J_SET:
                    stack.append(_NOTSTR)  # a set
            elif op == _J_OBJ:
                items = pop_mark()
                plain(items)
                if not items:
                    raise ValueError("OBJ without a class")
                stack.append(_Made(items[0], tuple(items[1:]), loose=loose))
            else:
                # Opcodes that only make values the scan does not follow
                # (persistent ids, extension codes, out-of-band buffers).
                plain([pop() for _ in range(npop)])
                stack.append(_UNKNOWN)
    finally:
        budget[0] = left


def _walk_stream(reader: _Reader, imports: Imports, budget: list[int], where: dict | None = None) -> None:
    """Walk a pickle and any pickles that follow it."""
    _walk_pickle(reader, imports, budget, where)
    # Legacy torch files hold several pickles back to back, followed by
    # raw tensor storage. Keep going while the next bytes parse as a
    # pickle; from a stream that breaks, keep only plain dotted names so
    # random tensor bytes do not raise false alarms.
    while reader.peek1():
        more: Imports = set()
        try:
            _walk_pickle(reader, more, budget, where)
        except _ScanLimit:
            imports |= more
            raise
        except Exception:  # noqa: BLE001 - trailing data that is not a pickle
            imports |= {mn for mn in more if _identifier_like(*mn)}
            break
        imports |= more


def _read_as_joblib(raw, start: int, limit: int | None) -> tuple[Imports, int, int, Exception | None]:
    """Read the stream again from start as joblib.load does: (imports, arrays, first array's position, error)."""
    imports: Imports = set()
    try:
        raw.seek(start)
    except (AttributeError, OSError, ValueError) as exc:
        return imports, 0, -1, exc
    reader = _Reader(raw, limit)
    # This reading follows values, so it is slower per opcode than the first:
    # it gets three times as long, still a fixed bound.
    reader.deadline += 2 * MAX_SCAN_SECONDS
    budget = [MAX_PICKLE_OPS]
    try:
        arrays, first = _walk_joblib(reader, imports, budget)
        while reader.peek1():  # what follows, as for any pickle
            more: Imports = set()
            try:
                _walk_pickle(reader, more, budget)
            except _ScanLimit:
                imports |= more
                raise
            except Exception:  # noqa: BLE001 - trailing data that is not a pickle
                imports |= {mn for mn in more if _identifier_like(*mn)}
                break
            imports |= more
    except Exception as exc:  # noqa: BLE001 - reported by the caller
        return imports, 0, -1, exc
    return imports, arrays, first, None


def _scan_pickle_stream(raw, label: str, limit: int | None = None) -> list[Finding]:
    """Scan a pickle stream read from a file-like object, never loading it.

    label names a member inside an archive; it is empty for the file itself.
    """
    at = f"{label}: " if label else ""
    try:
        start = raw.tell()
    except (AttributeError, OSError, ValueError):
        start = None
    reader = _Reader(raw, limit)
    imports: Imports = set()
    where: dict = {}
    findings: list[Finding] = []
    stopped = "{}stopped scanning ({}); the rest of the pickle is unverified and would still run when loaded"
    message = ""
    try:
        _walk_stream(reader, imports, [MAX_PICKLE_OPS], where)
    except _ScanLimit as exc:
        findings.append(Finding(DANGEROUS, stopped.format(at, exc)))
        return findings + _import_findings(imports, at)
    except Exception as exc:  # noqa: BLE001 - malformed stream: report, never crash
        # A loader stops at the same broken byte, so nothing after it runs;
        # everything before it is still reported below.
        message = f"{at}could not parse pickle stream ({type(exc).__name__}); contents after that point unverified"
        if any(module == "joblib.numpy_pickle" for module, _ in imports):
            message = (
                f"{at}joblib file with embedded NumPy arrays: modeloath cannot read past the first array, "
                "so anything after it is unverified"
            )
    if imports & _JOBLIB_WRAPPERS and start is not None:
        # joblib writes raw array bytes inside the pickle stream, and
        # joblib.load skips them and carries on. pickle.load reads them as
        # opcodes: that is the reading just done, which may have stopped there
        # or gone on as if more pickles followed. Read the stream again as
        # joblib.load does, and report what either loader would import.
        more, arrays, first, error = _read_as_joblib(raw, start, limit)
        imports |= more
        if error is None:
            if first >= 0:
                # Past the first array, pickle.load reads array bytes as
                # opcodes: random bytes there make odd names that no loader
                # could import, so keep only plain dotted ones.
                late = {mn for mn, pos in where.items() if pos > first}
                imports -= {mn for mn in late if mn != (None, None) and not _identifier_like(*mn)}
                imports |= more
            message = ""
            if arrays:
                findings.append(
                    Finding(
                        INFO,
                        f"{at}joblib file: read past {arrays} embedded NumPy array(s) as joblib.load does, "
                        "and checked the pickle around them",
                    )
                )
        elif isinstance(error, _ScanLimit):
            message = ""
            findings.append(Finding(DANGEROUS, stopped.format(at, error)))
        elif isinstance(error, _JoblibUnsure):
            message = (
                f"{at}joblib file with embedded NumPy arrays: {error}, so modeloath cannot tell where its "
                "bytes end and anything after it is unverified"
            )
        else:
            message = (
                f"{at}joblib file that joblib.load could not read through ({type(error).__name__}); "
                "contents after that point unverified"
            )
    if message:
        findings.append(Finding(WARNING, message))
    return findings + _import_findings(imports, at)


def _import_findings(imports: Imports, at: str) -> list[Finding]:
    findings: list[Finding] = []
    for module, name in sorted(imports, key=lambda mn: (str(mn[0]), str(mn[1]))):
        severity = _global_severity(module, name)
        if module is None:
            findings.append(
                Finding(DANGEROUS, f"{at}imports a callable whose name is computed while loading; it cannot be verified")
            )
        elif severity == DANGEROUS:
            findings.append(
                Finding(DANGEROUS, f"{at}imports {module}.{name}, which can run code or touch files/network when loaded")
            )
        elif severity == WARNING:
            findings.append(Finding(WARNING, f"{at}imports {module}.{name}, not on the allowlist of known-safe ML callables"))
    return findings


def scan_pickle_bytes(data: bytes, label: str = "pickle") -> list[Finding]:
    """Report the callables a pickle stream would import when loaded."""
    return _scan_pickle_stream(io.BytesIO(data), label)


def _is_zlib(head: bytes) -> bool:
    return len(head) >= 2 and head[0] == 0x78 and (head[0] * 256 + head[1]) % 31 == 0


class _ZlibStream:
    """Minimal streaming zlib reader (joblib's default compressor)."""

    def __init__(self, fh) -> None:
        self._fh = fh
        self._d = zlib.decompressobj()
        self._buf = b""
        self._pos = 0

    def tell(self) -> int:
        return self._pos

    def seek(self, pos: int) -> None:
        """Go back to the start: the only place the scan returns to."""
        if pos != 0:
            raise OSError("a zlib stream can only go back to its start")
        self._fh.seek(0)
        self._d = zlib.decompressobj()
        self._buf = b""
        self._pos = 0

    def read(self, n: int) -> bytes:
        while len(self._buf) < n and not self._d.eof:
            chunk = self._d.unconsumed_tail or self._fh.read(_SKIP_CHUNK)
            if not chunk:
                break
            self._buf += self._d.decompress(chunk, max(n - len(self._buf), 1 << 16))
        out, self._buf = self._buf[:n], self._buf[n:]
        self._pos += len(out)
        return out

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self._fh.close()

    def readline(self, limit: int) -> bytes:
        out = b""
        while len(out) < limit:
            c = self.read(1)
            out += c
            if not c or c == b"\n":
                break
        return out


_COMPRESSED = (
    (b"\x1f\x8b", "gzip"),
    (b"BZh", "bz2"),
    (b"\xfd7zXZ\x00", "xz"),
    (b"\x5d\x00\x00", "lzma"),
    (b"\x04\x22\x4d\x18", "lz4"),
    (b"\x28\xb5\x2f\xfd", "zstd"),
)


def _compression(head: bytes) -> str | None:
    for magic, kind in _COMPRESSED:
        if head.startswith(magic):
            return kind
    return "zlib" if _is_zlib(head) else None


def _open_decompressed(path, kind: str):
    # gzip, bz2 and lzma open a path themselves, or read from a file object (a remote file).
    src = path if isinstance(path, (str, Path)) else open_binary(path)
    if kind == "gzip":
        return gzip.open(src, "rb")
    if kind == "bz2":
        return bz2.open(src, "rb")
    if kind in ("xz", "lzma"):
        return lzma.open(src, "rb")
    if kind == "zlib":
        return _ZlibStream(open_binary(path))  # closed by the wrapper
    return None


def _scan_compressed_pickle(path, kind: str) -> list[Finding]:
    stream = _open_decompressed(path, kind)
    if stream is None:
        return [
            Finding(
                DANGEROUS,
                f"pickle compressed with {kind}, which modeloath cannot open; loading it would run code that was not checked",
            )
        ]
    try:
        with stream:
            return [
                Finding(INFO, f"{kind}-compressed pickle (joblib style); scanned after decompressing in memory-safe chunks")
            ] + _scan_pickle_stream(stream, "", MAX_DECOMPRESSED)
    except (OSError, EOFError, zlib.error, lzma.LZMAError) as exc:
        return [Finding(WARNING, f"{kind} stream is corrupt ({type(exc).__name__}); contents unverified")]


def _scan_pickle_file(path) -> list[Finding]:
    with open_binary(path) as fh:
        return _scan_pickle_stream(fh, "")


def _open_unchecked(zf: zipfile.ZipFile, info: zipfile.ZipInfo):
    """Open a zip member without the checksum test.

    PyTorch's reader does not verify zip checksums, so a checkpoint with a
    wrong CRC still loads and still runs its pickle. Python's zipfile refuses
    to read such a member to the end, which would leave it unscanned
    (CVE-2025-10156 in picklescan).
    """
    member = zf.open(info)
    if hasattr(member, "_expected_crc"):
        member._expected_crc = None
    return member


_TENSOR_STORAGE = re.compile(r"(^|/)data/\d+$")


def _scan_zip_checkpoint(path) -> list[Finding]:
    """PyTorch >= 1.6 saves a zip archive whose *.pkl members hold the pickles."""
    findings: list[Finding] = []
    try:
        with open_binary(path) as fh, zipfile.ZipFile(fh) as zf:
            for info in zf.infolist():
                if info.is_dir() or info.flag_bits & 0x1:
                    continue
                # torch.load reads <archive>/data.pkl, but any member that is a
                # pickle is scanned: other loaders may read it.
                with _open_unchecked(zf, info) as member:
                    head = member.read(64)
                if not (info.filename.endswith(".pkl") or _looks_like_pickle_head(head)):
                    continue
                with _open_unchecked(zf, info) as member:
                    found = _scan_pickle_stream(member, info.filename, MAX_DECOMPRESSED)
                if _TENSOR_STORAGE.search(info.filename) and not info.filename.endswith(".pkl"):
                    # data/<n> holds raw tensor bytes that torch never unpickles;
                    # some just happen to start like a pickle. Keep only real payloads.
                    found = [f for f in found if f.severity == DANGEROUS]
                findings.extend(found)
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, EOFError, OSError, zlib.error) as exc:
        findings.append(Finding(WARNING, f"malformed zip archive: {exc}"))
    return findings


# --------------------------------------------------------------------------
# Format checks
# --------------------------------------------------------------------------


def _read_safetensors_header(path) -> tuple[dict | None, int, str | None]:
    """(header, header_len, problem). header is None when problem is set."""
    size = size_of(path)
    with open_binary(path) as fh:
        raw = fh.read(8)
        if len(raw) < 8:
            return None, 0, "safetensors file too small to hold a header"
        (header_len,) = struct.unpack("<Q", raw)
        if header_len > MAX_SAFETENSORS_HEADER or 8 + header_len > size:
            return None, 0, f"safetensors header length {header_len} is invalid"
        try:
            header = json.loads(fh.read(header_len), object_pairs_hook=_no_duplicate_keys)
        except _DuplicateKey as exc:
            # Parsers disagree on which copy wins, so two tools would load
            # two different models from the same file.
            return None, 0, f"safetensors header repeats the key {str(exc)[:80]!r}; readers disagree on which one counts"
        except (UnicodeDecodeError, ValueError, RecursionError):
            # ValueError covers JSONDecodeError and absurdly long numbers;
            # RecursionError a header nested thousands of levels deep.
            return None, 0, "safetensors header is not valid JSON"
    if not isinstance(header, dict):
        return None, 0, "safetensors header is not a JSON object"
    return header, header_len, None


class _DuplicateKey(Exception):
    pass


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    out: dict = {}
    for key, value in pairs:
        if key in out:
            raise _DuplicateKey(key)
        out[key] = value
    return out


# Bytes per element of every dtype the safetensors format defines.
_SAFETENSORS_DTYPES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E5M2": 1, "F8_E4M3": 1, "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4, "C64": 8, "F64": 8, "I64": 8, "U64": 8,
}  # fmt: skip


def _safetensors_tensor_problem(name: str, info: dict, length: int) -> str | None:
    """The declared dtype and shape must account for exactly the bytes the tensor occupies."""
    dtype, shape = info.get("dtype"), info.get("shape")
    if dtype not in _SAFETENSORS_DTYPES:
        return f"safetensors tensor {name!r} has an unknown dtype"
    if not isinstance(shape, list) or not all(type(d) is int and d >= 0 for d in shape):
        return f"safetensors tensor {name!r} has an invalid shape"
    elements = 1
    for dim in shape:
        elements *= dim
    if elements * _SAFETENSORS_DTYPES[dtype] != length:
        return f"safetensors tensor {name!r} declares a shape that does not match its data"
    return None


def check_safetensors(path) -> list[Finding]:
    """Validate the safetensors header: bounds, offsets, no gaps or overlaps."""
    header, header_len, problem = _read_safetensors_header(path)
    if header is None:
        return [Finding(WARNING, problem or "unreadable safetensors header")]

    data_len = size_of(path) - 8 - header_len
    ranges: list[tuple[int, int]] = []
    for name, info in header.items():
        if name == "__metadata__":
            if not isinstance(info, dict) or not all(isinstance(v, str) for v in info.values()):
                return [Finding(WARNING, "safetensors __metadata__ is not a map of text to text")]
            continue
        if name == "<header>":
            return [Finding(WARNING, "safetensors tensor uses the reserved name '<header>'")]
        offsets = info.get("data_offsets") if isinstance(info, dict) else None
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(type(o) is int for o in offsets)
            or not 0 <= offsets[0] <= offsets[1] <= data_len
        ):
            return [Finding(WARNING, f"safetensors tensor {name!r} has invalid data_offsets")]
        problem = _safetensors_tensor_problem(name, info, offsets[1] - offsets[0])
        if problem:
            return [Finding(WARNING, problem)]
        ranges.append((offsets[0], offsets[1]))

    expected = 0
    for start, end in sorted(ranges):
        if start != expected:
            return [Finding(WARNING, "safetensors tensors overlap or leave gaps in the data")]
        expected = end
    if expected != data_len:
        return [Finding(WARNING, "safetensors data section has trailing bytes")]
    return []


_PROTO0_FIRST = frozenset(b"c(]})iIJKLMNSVFGUXdlt")  # opcodes a protocol 0/1 pickle can start with
_PICKLE_IN_COMPRESSED = (".gz", ".bz2", ".xz", ".lzma", ".z", ".zlib")


def _looks_like_pickle_head(head: bytes) -> bool:
    return len(head) >= 2 and head[0] == 0x80 and head[1] <= 5


def _is_headerless_pickle(path) -> bool:
    """True when the file starts with a protocol 0/1 pickle that a loader would accept.

    pickle.load stops at the first STOP and ignores what follows, so trailing
    bytes do not make it safe. To avoid calling an ordinary text file that
    happens to parse (say "N." ) a pickle, it must either fill the whole file
    or import something.
    """
    imports: Imports = set()
    try:
        with open_binary(path) as fh:
            reader = _Reader(fh)
            _walk_pickle(reader, imports, [MAX_PICKLE_OPS])
            return bool(imports) or not reader.peek1()
    except Exception:  # noqa: BLE001 - anything that does not parse is not a pickle
        return False


def _descr_has_object(descr: object) -> bool:
    """True when a NumPy dtype description holds Python objects (type code O)."""
    if isinstance(descr, str):
        return descr.lstrip("<>|=").startswith("O")
    if isinstance(descr, (list, tuple)):
        return any(_descr_has_object(part) for part in descr)
    return False


def _npy_findings(header_bytes: bytes, label: str = "") -> list[Finding]:
    prefix = f"{label}: " if label else ""
    if not header_bytes.startswith(b"\x93NUMPY") or len(header_bytes) < 10:
        return [Finding(WARNING, f"{prefix}file does not start with the NumPy .npy magic")]
    major = header_bytes[6]
    if major == 1:
        (hlen,), start = struct.unpack("<H", header_bytes[8:10]), 10
    elif len(header_bytes) >= 12:
        (hlen,), start = struct.unpack("<I", header_bytes[8:12]), 12
    else:
        return [Finding(WARNING, f"{prefix}truncated .npy header")]
    try:
        header = ast.literal_eval(header_bytes[start : start + hlen].decode("latin-1"))
        descr = header["descr"]
    except (ValueError, SyntaxError, KeyError, TypeError, MemoryError, RecursionError):
        return [Finding(WARNING, f"{prefix}unreadable .npy header; cannot tell whether it holds pickled objects")]
    if _descr_has_object(descr):
        return [Finding(WARNING, f"{prefix}object array: loading needs allow_pickle=True, which runs pickle")]
    return []


_NPY_HEADER_MAX = 1 << 20


def _npy_header_size(head: bytes) -> int:
    """Declared header length after the 10 (v1) or 12 (v2/v3) byte preamble."""
    if head[6] == 1:
        return struct.unpack("<H", head[8:10])[0]
    return struct.unpack("<I", (head[8:12] + bytes(4))[:4])[0]


def _npy_stream(stream, label: str = "") -> list[Finding]:
    """Check one .npy stream. An object array is a pickle after the header: that pickle is scanned too."""
    head = stream.read(12)
    size = 0
    if len(head) >= 10 and head.startswith(b"\x93NUMPY"):
        size = _npy_header_size(head)
        head += stream.read(min(size, _NPY_HEADER_MAX))
    findings = _npy_findings(head, label)
    if any("object array" in f.message for f in findings) and size <= _NPY_HEADER_MAX:
        # np.load(allow_pickle=True) unpickles what follows the header.
        stream.seek((10 if head[6] == 1 else 12) + size)
        findings += _scan_pickle_stream(stream, label, MAX_DECOMPRESSED)
    return findings


def _npz_object_arrays(path) -> list[Finding]:
    findings: list[Finding] = []
    try:
        with open_binary(path) as fh, zipfile.ZipFile(fh) as zf:
            for info in zf.infolist()[:10_000]:
                if info.filename.endswith(".npy") and not info.flag_bits & 0x1:
                    with zf.open(info) as member:
                        findings.extend(_npy_stream(member, info.filename))
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, EOFError, OSError, zlib.error, struct.error):
        pass  # content checks report an unreadable archive
    return findings


def _npy_file(path) -> list[Finding]:
    with open_binary(path) as fh:
        return _npy_stream(fh)


def _decompressed_head(path, kind: str) -> bytes:
    try:
        stream = _open_decompressed(path, kind)
        if stream is None:
            return b""
        with stream:
            return stream.read(2)
    except (OSError, EOFError, zlib.error, lzma.LZMAError):
        return b""


def _model_format_findings(path, head: bytes) -> list[Finding]:
    """path is a local Path or a remote file (see source.py)."""
    ext = path.suffix.lower()
    suffixes = [s.lower() for s in path.suffixes]
    if ext == ".safetensors":
        found = check_safetensors(path)
        if not found and is_local(path):  # values are read whole: never for a file on the Hub
            from .weights import check_weight_values

            found = check_weight_values(path)
        return found
    if ext == ".gguf":
        return [] if head.startswith(b"GGUF") else [Finding(WARNING, "file does not start with the GGUF magic")]
    if ext == ".npy":
        return _npy_file(path)
    if ext == ".npz" and head.startswith(b"PK\x03\x04"):
        return _npz_object_arrays(path)

    kind = _compression(head)
    pickle_named = any(s in PICKLE_EXTENSIONS for s in suffixes)
    if head.startswith(b"PK\x03\x04") and ext in PICKLE_EXTENSIONS:
        findings = _scan_zip_checkpoint(path)
    elif kind and (pickle_named or (ext in _PICKLE_IN_COMPRESSED and _looks_like_pickle_head(_decompressed_head(path, kind)))):
        # joblib.dump(..., compress=...) and pickle.dump(gzip.open(...)).
        findings = _scan_compressed_pickle(path, kind)
    elif _looks_like_pickle_head(head) or ext in (".pkl", ".pickle", ".joblib"):
        findings = _scan_pickle_file(path)
    elif head[:1] and head[0] in _PROTO0_FIRST and _is_headerless_pickle(path):
        # A protocol 0/1 pickle has no magic number: it is found by parsing.
        findings = _scan_pickle_file(path)
        if ext not in PICKLE_EXTENSIONS:
            findings.insert(
                0, Finding(WARNING, f"named like a {ext or 'plain'} file but is actually a pickle, which runs code when loaded")
            )
    else:
        return []  # e.g. a raw .bin that is not a pickle
    findings.insert(0, Finding(INFO, "pickle-based format: loading it can run code; prefer safetensors"))
    return findings


def scan_file(path: str | Path, name: str | None = None) -> list[Finding]:
    """Static safety checks for one file. Never executes, imports, unpickles or extracts it.

    name is the path shown to users (relative to the sealed directory); it
    defaults to the file name.
    """
    path = Path(path)
    label = name or path.name
    try:
        with open(path, "rb") as fh:
            head = fh.read(4096)
    except OSError as exc:
        return [Finding(WARNING, f"could not read the file ({type(exc).__name__}); not checked")]
    try:
        model = _model_format_findings(path, head)
    except Exception as exc:  # noqa: BLE001 - one odd file must never stop a scan of many
        model = [Finding(WARNING, f"could not be fully checked ({type(exc).__name__}); treat it as unverified")]
    try:
        formats = scan_formats(path, label, head)
    except Exception as exc:  # noqa: BLE001 - same rule: report, never crash
        formats = [Finding(WARNING, f"could not be fully checked ({type(exc).__name__}); treat it as unverified")]
    try:
        from .poison import DATASET_SUFFIXES, find_triggers

        if path.suffix.lower() in DATASET_SUFFIXES and is_local(path):
            formats = formats + find_triggers(Path(path))
    except Exception as exc:  # noqa: BLE001 - same rule: report, never crash
        formats = formats + [Finding(WARNING, f"could not be fully checked ({type(exc).__name__}); treat it as unverified")]
    try:
        prompts = scan_prompts(path, label, head)
    except Exception as exc:  # noqa: BLE001 - same rule: report, never crash
        prompts = [Finding(WARNING, f"could not be fully checked ({type(exc).__name__}); treat it as unverified")]
    # A chat template in a JSON config is read by both: keep the finding that says where.
    prompts = [f for f in prompts if not any(g.message.endswith(f.message) for g in formats)]
    return model + scan_content(path, label, head) + formats + prompts


_READ_IN_PARTS = frozenset({".safetensors", ".gguf", ".npy", ".npz"})


def scan_in_parts(source, name: str) -> list[Finding] | None:
    """The model-file checks of scan_file, for a source read by seeking (see source.py).

    source is a remote file, an open file object, or a path under another
    name. Uses the same format code as scan_file, so the findings are the
    same. Returns None for a file that cannot be judged without reading all
    of it (ONNX, TFLite, Keras, unknown binaries). Not run here: the secrets
    and personal-data search, which reads whole files.
    """
    from .content import check_disguise, check_name, check_zip
    from .errors import ModelOathError
    from .formats import check_gguf, check_opaque_archive

    with open_binary(source) as fh:
        head = fh.read(4096)
    ext = PurePosixPath(name).suffix.lower()
    try:
        model = _model_format_findings(source, head)
    except ModelOathError:
        raise  # a network failure, say: not a property of the file
    except Exception as exc:  # noqa: BLE001 - same rule as scan_file: report, never crash
        model = [Finding(WARNING, f"could not be fully checked ({type(exc).__name__}); treat it as unverified")]
    if not model and ext not in _READ_IN_PARTS:
        return None
    content = check_name(name) + check_disguise(name, head)
    if head.startswith((b"PK", b"PK")):
        content += check_zip(source)
    formats = check_opaque_archive(name, head)
    if ext == ".gguf" and head.startswith(b"GGUF"):
        formats += check_gguf(source)
    return model + content + formats


def safetensors_layout(path: str | Path) -> list[tuple[str, int, int]] | None:
    """Byte ranges (absolute, end exclusive) of the header and every tensor.

    Returns None when the file is not a well-formed safetensors file. Used to
    turn "bytes 8.4M to 12.5M changed" into "tensor layers.3.attn.weight
    changed".
    """
    path = Path(path)
    if check_safetensors(path):
        return None
    header, header_len, _ = _read_safetensors_header(path)
    if header is None:
        return None
    base = 8 + header_len
    layout = [("<header>", 0, base)]
    for name, info in header.items():
        if name != "__metadata__":
            start, end = info["data_offsets"]
            layout.append((name, base + start, base + end))
    return layout

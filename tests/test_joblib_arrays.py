"""joblib files: the scan reads past embedded NumPy arrays as joblib.load does.

joblib.dump writes each array as a NumpyArrayWrapper object and, right after
the BUILD that fills it in, the array's raw bytes, outside the pickle. The
files in tests/data/joblib-1.6.0 were made by the real joblib; the rest are
built here byte by byte in the same layout, so the tests need neither joblib
nor numpy.
"""

from __future__ import annotations

import io
import struct
import zlib
from pathlib import Path

import pytest

from modeloath import ai
from modeloath.ai import DANGEROUS, INFO, WARNING, scan_file, scan_pickle_bytes

FIXTURES = Path(__file__).parent / "data" / "joblib-1.6.0"


def severities(findings) -> set[str]:
    return {f.severity for f in findings}


def gaps(findings) -> list[str]:
    """Findings that say part of the file was not checked."""
    words = ("joblib file with", "could not read through", "could not parse", "unverified")
    return [f.message for f in findings if any(w in f.message for w in words)]


# ----------------------------------------------------------------- files the real joblib wrote


@pytest.mark.parametrize("name", sorted(p.name for p in FIXTURES.glob("arrays*.joblib")))
def test_every_array_joblib_writes_is_read_past(name):
    findings = scan_file(FIXTURES / name)
    assert not gaps(findings), findings
    assert severities(findings) == {INFO}, findings
    assert any("read past 14 embedded NumPy array(s)" in f.message for f in findings)


def test_a_decision_tree_reads_through_its_structured_node_array():
    findings = scan_file(FIXTURES / "tree.joblib")
    assert not gaps(findings), findings
    assert DANGEROUS not in severities(findings)
    assert any("read past 5 embedded" in f.message for f in findings)


def test_a_one_hot_encoder_with_text_categories_is_not_dangerous():
    # Its categories are an object array: a pickle nested in the file. Read as
    # pickle.load reads it, the nested pickle takes the encoder object as a
    # module name; pickle.load stops there, so nothing is imported.
    findings = scan_file(FIXTURES / "onehot.joblib")
    assert DANGEROUS not in severities(findings), findings
    assert not gaps(findings), findings


# ----------------------------------------------------------------- joblib's layout, built by hand


def su(text: str) -> bytes:
    data = text.encode()
    return b"\x8c" + bytes([len(data)]) + data


def global_(module: str, name: str) -> bytes:
    return su(module) + su(name) + b"\x93"


def dtype(code: str, elsize: int = -1, flags: int = 0, fields: bytes = b"N", names: bytes = b"N") -> bytes:
    """A dtype as numpy pickles one: dtype(code, False, True), then BUILD with its state."""
    state = b"(K\x03" + su("<") + b"N" + names + fields + struct.pack("<ci", b"J", elsize) + b"J\xff\xff\xff\xff"
    state += struct.pack("<ci", b"J", flags) + b"t"
    return global_("numpy", "dtype") + su(code) + b"\x89\x88\x87R" + state + b"b"


def wrapper(shape: tuple[int, ...], dtype_ops: bytes, align: bytes = b"K\x10") -> bytes:
    """A NumpyArrayWrapper as joblib pickles one, up to and with its BUILD."""
    shape_ops = b"(" + b"".join(b"J" + struct.pack("<i", n) for n in shape) + b"t"
    state = b"}(" + su("subclass") + global_("numpy", "ndarray") + su("shape") + shape_ops
    state += su("order") + su("C") + su("dtype") + dtype_ops + su("allow_mmap") + b"\x88"
    if align is not None:
        state += su("numpy_array_alignment_bytes") + align
    state += b"ub"
    return global_("joblib.numpy_pickle", "NumpyArrayWrapper") + b")\x81" + state


def joblib_file(*parts: bytes, after: bytes = b"") -> bytes:
    """A list of the given arrays, then whatever comes after them, then STOP.

    Each part is a wrapper and the bytes joblib writes after it: a padding
    length byte and the padding, then the array data.
    """
    return b"\x80\x04]" + b"".join(part + b"a" for part in parts) + after + b"."


def array(shape: tuple[int, ...], code: str, data: bytes, itemsize: int, pad: bool = True) -> bytes:
    assert len(data) == itemsize * max(1, _count(shape)) or _count(shape) == 0
    padding = b"\x03\xff\xff\xff" if pad else b""
    return wrapper(shape, dtype(code), b"K\x10" if pad else None) + padding + data


def _count(shape: tuple[int, ...]) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


SYSTEM = global_("os", "system") + su("echo pwned") + b"\x85R"


def test_arrays_built_in_joblibs_layout_read_clean():
    data = joblib_file(array((3,), "f8", bytes(24), 8), array((2, 2), "i4", bytes(16), 4))
    findings = scan_pickle_bytes(data)
    assert not gaps(findings), findings
    assert severities(findings) == {INFO}
    assert "read past 2 embedded" in findings[0].message


def test_code_after_the_arrays_is_found():
    # pickle.load stops at the padding byte, so only joblib.load gets here:
    # before, the scan stopped there too and called the rest unverified.
    data = joblib_file(array((3,), "f8", bytes(24), 8), after=SYSTEM + b"a")
    findings = scan_pickle_bytes(data)
    assert any(f.severity == DANGEROUS and "os.system" in f.message for f in findings), findings


def test_array_bytes_that_pickle_load_would_run_are_found():
    # With no padding byte (joblib before 1.2, or a file it could not ask its
    # position), pickle.load reads the array bytes as opcodes and runs them.
    payload = SYSTEM + b"."
    data = joblib_file(array((len(payload),), "u1", payload, 1, pad=False))
    findings = scan_pickle_bytes(data)
    assert any(f.severity == DANGEROUS and "os.system" in f.message for f in findings), findings


def test_code_in_an_object_array_is_found():
    # An object array is a nested pickle, which joblib.load unpickles.
    nested = b"\x80\x05" + SYSTEM + b"."
    data = joblib_file(wrapper((1,), dtype("O8", flags=63)) + nested)
    findings = scan_pickle_bytes(data)
    assert any(f.severity == DANGEROUS and "os.system" in f.message for f in findings), findings


def test_code_after_an_object_array_is_found():
    # pickle.load reads the nested pickle as the end of the file, then the
    # scan's later pickles start in the middle of the outer one; joblib.load
    # goes on with the outer pickle.
    nested = b"\x80\x05" + su("x") + b"\x85."
    data = joblib_file(wrapper((1,), dtype("O8", flags=63)) + nested, after=SYSTEM + b"a")
    findings = scan_pickle_bytes(data)
    assert any(f.severity == DANGEROUS and "os.system" in f.message for f in findings), findings


@pytest.mark.parametrize(
    "dtype_ops, why",
    [
        (dtype("f8", elsize=100), "states a size"),  # numpy versions disagree on what that does
        (dtype("O8", flags=0), "holds objects"),  # numpy believes the flags
        (dtype("V8", elsize=8, flags=1), "holds objects"),
        (dtype("U3", elsize=13), "states a size"),
        (dtype("q", elsize=8), "is not one the scan follows"),  # a type character, not numpy's own form
        (global_("numpy", "float64"), "is not one numpy pickled"),
        (
            dtype(
                "V12",
                elsize=12,
                flags=0,
                names=b"(" + su("a") + b"t",
                fields=b"}" + su("a") + b"(" + dtype("O8", flags=63) + b"K\x00ts",
            ),
            "holds objects",
        ),
    ],
)
def test_an_array_the_scan_cannot_size_leaves_a_warning(dtype_ops, why):
    data = joblib_file(wrapper((2,), dtype_ops) + b"\x03\xff\xff\xff" + bytes(16), after=SYSTEM + b"a")
    findings = scan_pickle_bytes(data)
    messages = gaps(findings)
    assert messages and why in messages[0], findings
    assert WARNING in severities(findings)


def test_a_wrapper_made_another_way_and_filled_in_leaves_a_warning():
    # joblib.load reads array bytes after any wrapper's BUILD; one made by
    # calling the class is not followed, so the scan stops there.
    made = global_("joblib.numpy_pickle", "NumpyArrayWrapper") + b"(" + global_("numpy", "ndarray") + b"(K\x02t"
    made += su("C") + dtype("f8") + b"\x88K\x10t" + b"R" + b"}b"
    data = b"\x80\x04" + made + b"\x03\xff\xff\xff" + bytes(16) + SYSTEM + b"."
    findings = scan_pickle_bytes(data)
    assert any("filled in a way joblib does not write" in m for m in gaps(findings)), findings


def test_a_wrapper_called_but_never_filled_in_is_quiet():
    # Without a BUILD, joblib.load reads no array bytes: nothing to follow.
    data = b"\x80\x04" + global_("joblib.numpy_pickle", "NumpyArrayWrapper") + su("x") + b"\x85R."
    assert scan_pickle_bytes(data) == []


def test_an_alignment_that_is_not_a_number_leaves_a_warning():
    data = joblib_file(wrapper((2,), dtype("f8"), align=su("16")) + b"\x03\xff\xff\xff" + bytes(16))
    assert any("alignment is not a number" in m for m in gaps(scan_pickle_bytes(data)))


def test_array_bytes_past_the_end_of_the_file_leave_a_warning():
    data = joblib_file(wrapper((1000,), dtype("f8")) + b"\x03\xff\xff\xff" + bytes(16))
    findings = scan_pickle_bytes(data)
    assert any("could not read through" in m for m in gaps(findings)), findings


def test_a_real_file_cut_in_an_array_leaves_a_warning():
    data = (FIXTURES / "arrays.joblib").read_bytes()
    findings = scan_pickle_bytes(data[: len(data) // 2])
    assert gaps(findings), findings
    assert WARNING in severities(findings)


def test_a_compressed_file_is_read_again_from_its_start(tmp_path):
    path = tmp_path / "model.joblib"
    path.write_bytes(zlib.compress(joblib_file(array((3,), "f8", bytes(24), 8), after=SYSTEM + b"a")))
    findings = scan_file(path)
    assert any(f.severity == DANGEROUS and "os.system" in f.message for f in findings), findings


def test_a_zlib_stream_goes_back_only_to_its_start():
    stream = ai._ZlibStream(io.BytesIO(zlib.compress(b"abcdef")))
    assert stream.read(3) == b"abc" and stream.tell() == 3
    stream.seek(0)
    assert stream.read(6) == b"abcdef"
    with pytest.raises(OSError):
        stream.seek(2)


# ----------------------------------------------------------------- names that are not strings


def test_a_name_that_cannot_be_a_string_imports_nothing():
    # STACK_GLOBAL takes only exact str names; the loader stops at a number.
    assert scan_pickle_bytes(b"\x80\x04K\x01K\x02\x93.") == []
    assert scan_pickle_bytes(b"\x80\x04" + su("os") + b"K\x02\x93.") == []
    # An instance made with NEWOBJ is not a str either.
    newobj = global_("collections", "OrderedDict") + b")\x81"
    assert scan_pickle_bytes(b"\x80\x04" + newobj + su("system") + b"\x93.") == []


def test_a_name_a_call_returns_may_be_a_string():
    # builtins.str is allowed, and what it returns is an exact str.
    call = global_("builtins", "str") + su("os") + b"\x85R"
    findings = scan_pickle_bytes(b"\x80\x04" + call + su("system") + b"\x93.")
    assert DANGEROUS in severities(findings), findings
    # So is an instance of str made with NEWOBJ, and a module's attribute.
    newobj = global_("builtins", "str") + su("os") + b"\x85\x81"
    assert DANGEROUS in severities(scan_pickle_bytes(b"\x80\x04" + newobj + su("system") + b"\x93."))
    attribute = global_("string", "ascii_letters")
    assert DANGEROUS in severities(scan_pickle_bytes(b"\x80\x04" + attribute + su("system") + b"\x93."))


def test_str_imported_with_the_old_global_opcode_can_still_make_a_name():
    newobj = b"cbuiltins\nstr\n" + su("os") + b"\x85\x81"
    assert DANGEROUS in severities(scan_pickle_bytes(b"\x80\x02" + newobj + su("system") + b"\x93."))


def test_a_computed_name_in_array_bytes_pickle_load_would_run_is_found():
    # joblib.load skips these bytes; pickle.load runs them, and the name it
    # imports is computed by a call, so it cannot be checked.
    payload = global_("builtins", "str") + su("os") + b"\x85R" + su("system") + b"\x93" + su("id") + b"\x85R."
    data = joblib_file(array((len(payload),), "u1", payload, 1, pad=False))
    findings = scan_pickle_bytes(data)
    assert any(f.severity == DANGEROUS and "computed" in f.message for f in findings), findings

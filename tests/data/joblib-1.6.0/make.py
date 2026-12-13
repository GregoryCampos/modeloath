"""How the joblib files next to this one were made (joblib 1.6.0, numpy 2.5.5, scikit-learn 1.10.0).

Run with those installed: python make.py. The tests read the files only; they
need neither joblib nor numpy.
"""

import io
from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).parent

ARRAYS = {
    "f8": np.linspace(0, 1, 7),
    "i4": np.arange(5, dtype="i4"),
    "bool": np.array([True, False]),
    "big_endian": np.arange(3, dtype=">i8"),
    "fortran": np.asfortranarray(np.arange(6.0).reshape(2, 3)),
    "zero_d": np.array(5.0),
    "empty": np.zeros((0, 3)),
    "bytes": np.array([b"ab", b"cde"]),
    "text": np.array(["hello", "x"]),
    "void": np.zeros(2, "V7"),
    "dates": np.array(["2020-01-01"], dtype="M8[s]"),
    "objects": np.array([1, "x", None], dtype=object),
    "record": np.zeros(2, dtype=[("a", "i4"), ("b", "f8")]),
    "subarray": np.zeros(2, dtype=("f8", (2,))),
    "after": "the pickle goes on after the arrays",
}


class NoTell(io.RawIOBase):
    """A file joblib cannot ask its position: it writes no padding before arrays, as joblib before 1.2 did."""

    def __init__(self, fh):
        self.fh = fh

    def writable(self):
        return True

    def write(self, b):
        return self.fh.write(b)

    def tell(self):
        raise io.UnsupportedOperation("no tell")


joblib.dump(ARRAYS, HERE / "arrays.joblib")
joblib.dump(ARRAYS, HERE / "arrays-protocol0.joblib", protocol=0)
for kind in ("zlib", "gzip", "bz2", "xz"):
    joblib.dump(ARRAYS, HERE / f"arrays-{kind}.joblib", compress=(kind, 3))
with open(HERE / "arrays-unpadded.joblib", "wb") as fh:
    joblib.dump(ARRAYS, NoTell(fh))
X = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
joblib.dump(DecisionTreeClassifier(random_state=0).fit(X, [0, 1, 1, 0]), HERE / "tree.joblib")
joblib.dump(OneHotEncoder().fit(np.array([["a"], ["b"]], dtype=object)), HERE / "onehot.joblib")

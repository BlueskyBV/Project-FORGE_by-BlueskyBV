"""The compiled twin of :mod:`forge_numeric.vector` (native/forge_numeric_native; ADR-0037): its array entry points, when this machine has it.

:mod:`._core` opens the library (refusing one of another interface version
or built from other source); this declares the entry points on arrays, and
:mod:`.vector` uses them only if they reproduce the NumPy twin on a fixed
set of inputs at load. Otherwise :mod:`.vector` computes everything with
NumPy: the same bits, more slowly. (V2 code reads no environment variable,
so nothing turns it off from outside; the tests hold
``forge_numeric.vector.numpy_twin()`` to run the NumPy twin.)
"""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from ._core import ABI, HERE, SOURCE, fnv1a, library_path, source_digest

__all__ = ["ABI", "HERE", "LIB", "SOURCE", "WHY_NOT", "CompiledFaultError", "fnv1a", "library_path", "source_digest"]

_P, _N, _I, _D = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64, ctypes.c_double
#: The judge's solids' (``src/solids.rs``, ``src/euler.rs``, ``src/edges.rs``), which :mod:`forge_checks.compiled` calls: what each takes and gives.
_SOLIDS: dict[str, tuple[list[Any], Any]] = {
    "fsol_make": ([_P, _N, _P, _N], _P),
    "fsol_free": ([_P], None),
    "fsol_bound": ([_P, _N, _P, _N, _D, _P], None),
    "fsol_fold": ([_P, _P, _N, _I, _P, _D, _P], None),
    "fsol_sides": ([_P, _P, _N, _P, _P], None),
    "fsol_faces": ([_P, _P, _P, _N, _P], None),
    "fsol_near_other": ([_P, _P, _P, _P, _P, _P, _P, _N, _P], None),
    "fsol_patches": ([_P, _N, _P, _N], _P),
    "fsol_patches_free": ([_P], None),
    "fsol_cells_on": ([_P, _P, _P, _P, _P, _P, _N, _P, _P], None),
    "fsol_cells_at": ([_P, _P, _P, _P, _P, _P, _N, _P, _P, _P, _P, _P], None),
    "fsol_radii": ([_P, _P, _N, _P, _P, _P, _N, _D, _P], None),
    "fsol_threads": ([_N], _N),
    "fsol_places": ([_P, _P, _P, _P, _N], _P),
    "fsol_air": ([_P, _P, _P, _P, _N, _P], None),
    "fsol_places_many": ([_P], _N),
    "fsol_places_take": ([_P, _P, _P], None),
    "fsol_around": ([_P, _P, _P, _P, _D, _P, _N], _N),
    "feul_count": ([_P, _N, _P, _N, _P, _D, _N, _P, _P], _I),
    "fedg_find": ([_P, _N, _P, _N, _P, _D, _N, _P, _P], _P),
    "fedg_many": ([_P, _P], None),
    "fedg_take": ([_P, _P, _P], None),
}
#: The second kernel's outlines and fields (``src/outlines.rs``, ``src/fields.rs``), which :mod:`forge_occ.fields` calls.
_FIELDS: dict[str, tuple[list[Any], Any]] = {
    "fout_signed": ([_P, _P, _N, _P, _N, _P], None),
    "ffield_make": ([_P, _N, _P, _N], _P),
    "ffield_free": ([_P], None),
    "ffield_at": ([_P, _N, _P, _N, _P], None),
}
#: B-splines (``src/splines.rs``), which :mod:`forge_checks.compiled` calls.
_SPLINES: dict[str, tuple[list[Any], Any]] = {
    "fspl_curve": ([_P, _N, _N, _P, _N, _P, _N, _P, _P], _N),
    "fspl_surface": ([_P, _P, _P, _P, _N, _P, _P, _N, _P], _N),
}
#: The mesh judge's tree of triangles (``src/triangles.rs``), which :mod:`forge_checks.tree` calls.
_TRIANGLES: dict[str, tuple[list[Any], Any]] = {
    "ftri_build": ([_P, _P, _N, _N, _P, _P, _P, _P, _P, _P, _P], _N),
    "ftri_nearest": ([_P, _N, _N, _P, _P, _N, _P], None),
    "ftri_near": ([_P, _N, _N, _P, _P, _P, _N, _P], None),
    "ftri_open": ([_P, _N, _P, _N, _P, _P, _N, _P], _N),
    "ftri_rays": ([_P, _N, _N, _N, _P, _P, _D, _P, _P, _N, _P, _P], _N),
}


class CompiledFaultError(RuntimeError):
    """The library stopped a call on a fault of its own (it says where on standard error): what the call gave is nothing."""


def _told(lib: Any) -> Any:
    """What asks after each call whether it stopped on a fault of the library's own, and raises it."""
    lib.fnum_faults.restype = ctypes.c_uint64
    seen = [int(lib.fnum_faults())]

    def told(result: Any, function: Any, _: Any) -> Any:
        faults = lib.fnum_faults()
        if faults != seen[0]:
            seen[0] = faults
            raise CompiledFaultError(f"the compiled library stopped on a fault of its own in {function.__name__}")
        return result

    return told


def _array_entries(lib: Any) -> Any:
    """The library, its array entry points declared."""
    for name in (
        "fnum_atan",
        "fnum_asin",
        "fnum_acos",
        "fnum_exp",
        "fnum_log",
        "fnum_cbrt",
    ):
        f = getattr(lib, name)
        f.argtypes = [_P, _P, _N]
        f.restype = None
    lib.fnum_sincos.argtypes = [_P, _P, _P, _N]
    lib.fnum_sincos.restype = _N
    lib.fnum_atan2.argtypes = [_P, _P, _P, _N]
    lib.fnum_atan2.restype = None
    for name in ("fnum_hypot", "fnum_hypot_narrow"):
        f = getattr(lib, name)
        f.argtypes = [_P, _P, _P, _N]
        f.restype = _N
    lib.fnum_matmul.argtypes = [_P, _P, _P, _N, _N, _N]
    lib.fnum_matmul.restype = None
    told = _told(lib)
    for name, (argtypes, restype) in {"fnum_fault": ([_N], _N), **_SOLIDS, **_FIELDS, **_SPLINES, **_TRIANGLES}.items():
        f = getattr(lib, name)
        f.argtypes, f.restype, f.errcheck = argtypes, restype, told
    return lib


def _from_core() -> tuple[Any | None, str]:
    from . import _core

    return (_array_entries(_core.LIB) if _core.LIB is not None else None), _core.WHY_NOT


LIB: Any
WHY_NOT: str
LIB, WHY_NOT = _from_core()


_address = ctypes.addressof
_first_byte = ctypes.c_char.from_buffer


def _at(a: np.ndarray) -> int:
    """The address of a contiguous array's first element: by the buffer protocol where the array can be written (three times quicker), by NumPy's ``ctypes`` otherwise."""
    try:
        return _address(_first_byte(a))
    except TypeError:  # read-only
        pass
    except ValueError:  # empty
        pass
    except BufferError:  # not contiguous
        pass
    return int(a.ctypes.data)


def unary(name: str, x: np.ndarray) -> np.ndarray:
    """``x`` (contiguous float64) through the library's elementwise ``fnum_<name>``."""
    out = np.empty_like(x)
    getattr(LIB, "fnum_" + name)(_at(x), _at(out), x.size)
    return out


def sincos(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """(sin, cos, how many elements were deferred: written NaN, for the caller to compute)."""
    s = np.empty_like(x)
    c = np.empty_like(x)
    return s, c, LIB.fnum_sincos(_at(x), _at(s), _at(c), x.size)


def atan2(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    LIB.fnum_atan2(_at(y), _at(x), _at(out), x.size)
    return out


def hypot(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, int]:
    """(the lengths, how many elements were deferred: none, now; the count is kept for the interface)."""
    out = np.empty_like(x)
    return out, LIB.fnum_hypot(_at(x), _at(y), _at(out), x.size)


def matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a`` (rows by k, contiguous float64) times ``b`` (k by cols, the same), sums left to right."""
    out = np.empty((a.shape[0], b.shape[1]))
    LIB.fnum_matmul(_at(a), _at(b), _at(out), a.shape[0], a.shape[1], b.shape[1])
    return out

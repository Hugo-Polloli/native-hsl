"""Zero-dependency ctypes Python wrapper for `native-hsl`.

Loads `target/release/native_hsl.dll` (Windows), `libnative_hsl.so` (Linux), or
`libnative_hsl.dylib` (macOS), supporting NumPy CSC / triplet arrays as well as
plain Python sequences without requiring any third-party package.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover
    _np = None

# Error codes matching include/native_hsl.h
NATIVE_HSL_OK = 0
NATIVE_HSL_ERR_INVALID_ARGS = -1
NATIVE_HSL_ERR_SINGULAR = -2
NATIVE_HSL_ERR_NUMERIC = -3
NATIVE_HSL_ERR_PATTERN_MISMATCH = -4
NATIVE_HSL_ERR_OOM = -5
NATIVE_HSL_ERR_PANIC = -99

# Complex matrix types matching include/native_hsl.h
NATIVE_HSL_COMPLEX_SYMMETRIC = 6
NATIVE_HSL_COMPLEX_HERMITIAN = -4

COMPLEX_TYPE_MAP: Dict[Union[str, int], int] = {
    "symmetric": NATIVE_HSL_COMPLEX_SYMMETRIC,
    "sym": NATIVE_HSL_COMPLEX_SYMMETRIC,
    "hermitian": NATIVE_HSL_COMPLEX_HERMITIAN,
    "herm": NATIVE_HSL_COMPLEX_HERMITIAN,
    NATIVE_HSL_COMPLEX_SYMMETRIC: NATIVE_HSL_COMPLEX_SYMMETRIC,
    NATIVE_HSL_COMPLEX_HERMITIAN: NATIVE_HSL_COMPLEX_HERMITIAN,
}

# Verified runtime default in src/lib.rs (`SolverOptions::default()`)
DEFAULT_SMALL_PIVOT_TOL = 1e-15

# Ordering strategies
ORDERING_MAP: Dict[Union[str, int], int] = {
    "auto": 0,
    "amd": 1,
    "nd": 2,
    "nested_dissection": 2,
    "natural": 3,
    "amf": 4,
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
}

# Pivoting strategies
PIVOT_MAP: Dict[Union[str, int], int] = {
    "aptp": 0,
    "bk": 1,
    "bunch_kaufman": 1,
    "rook": 2,
    0: 0,
    1: 1,
    2: 2,
}


class Inertia(NamedTuple):
    """Matrix inertia `(positive, negative, zero)` eigenvalue counts."""

    positive: int
    negative: int
    zero: int

    @property
    def is_spd(self) -> bool:
        return self.negative == 0 and self.zero == 0 and self.positive > 0

    @property
    def is_indefinite(self) -> bool:
        return self.positive > 0 and self.negative > 0

    @property
    def is_singular(self) -> bool:
        return self.zero > 0


class SelectedInverse(NamedTuple):
    """Sorted lower CSC in original variable order. Omitted entries are unknown."""

    col_ptr: Any
    row_idx: Any
    values: Any


class SolverStats(dict):
    """Dictionary of factorization/solve statistics with attribute access."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            ) from exc

    def copy(self) -> "SolverStats":
        return SolverStats(super().copy())


class NativeHslError(RuntimeError):
    """Base error raised by native-hsl FFI calls."""

    def __init__(self, code: int, message: str) -> None:
        self.code = code
        super().__init__(f"[native-hsl error {code}] {message}")


class NativeHslInvalidArgsError(NativeHslError, ValueError):
    """Raised when invalid arguments, bounds, or NaN/Inf inputs are passed."""


class NativeHslSingularError(NativeHslError):
    """Raised when the matrix is numerically singular (zero pivot)."""


class NativeHslNumericError(NativeHslError):
    """Raised on numerical or internal solver failure."""


class NativeHslPatternMismatchError(NativeHslError, ValueError):
    """Raised when the sparsity pattern differs from the cached symbolic analysis."""


class NativeHslOutOfMemoryError(NativeHslError, MemoryError):
    """Raised when a native memory allocation fails."""


class NativeHslPanicError(NativeHslError):
    """Raised when a Rust panic was caught at the FFI boundary."""


class NativeHslOptionsC(ctypes.Structure):
    _fields_ = [
        ("ordering", ctypes.c_int32),
        ("pivot_strategy", ctypes.c_int32),
        ("scaling", ctypes.c_int32),
        ("nemin", ctypes.c_int32),
        ("num_threads", ctypes.c_int32),
        ("max_ir_steps", ctypes.c_int32),
        ("pivot_threshold", ctypes.c_double),
        ("small_pivot_tol", ctypes.c_double),
        ("static_reg", ctypes.c_double),
        ("ir_tol", ctypes.c_double),
    ]


class NativeHslStatsC(ctypes.Structure):
    _fields_ = [
        ("n", ctypes.c_int64),
        ("nnz_a", ctypes.c_int64),
        ("nnz_l", ctypes.c_int64),
        ("num_supernodes", ctypes.c_int64),
        ("max_front_size", ctypes.c_int64),
        ("num_2x2_pivots", ctypes.c_int64),
        ("num_delayed_pivots", ctypes.c_int64),
        ("num_zero_pivots", ctypes.c_int64),
        ("inertia_pos", ctypes.c_int64),
        ("inertia_neg", ctypes.c_int64),
        ("inertia_zero", ctypes.c_int64),
        ("symbolic_ms", ctypes.c_double),
        ("factor_ms", ctypes.c_double),
        ("solve_ms", ctypes.c_double),
        ("ir_steps", ctypes.c_int64),
        ("backward_error", ctypes.c_double),
    ]


_LIB_LOCK = threading.Lock()
_LIB_CACHE: Dict[str, ctypes.CDLL] = {}
_DLL_DIR_HANDLES: List[Any] = []


def _platform_lib_names() -> List[str]:
    if sys.platform.startswith("win"):
        return ["native_hsl.dll"]
    if sys.platform == "darwin":
        return ["libnative_hsl.dylib", "native_hsl.dylib"]
    return ["libnative_hsl.so", "native_hsl.so"]


def _default_lib_candidates() -> List[Path]:
    names = _platform_lib_names()
    candidates: List[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        try:
            rp = p.resolve()
        except OSError:
            rp = p
        if rp not in seen:
            seen.add(rp)
            candidates.append(p)

    env_path = os.environ.get("NATIVE_HSL_LIB")
    if env_path:
        _add(Path(env_path))

    here = Path(__file__).resolve().parent
    repo_root = here.parent
    for base in (repo_root, here, Path.cwd().resolve()):
        for profile in ("release", "debug"):
            for name in names:
                _add(base / "target" / profile / name)
        for name in names:
            _add(base / "_libs" / name)
            _add(base / name)

    sys_found = ctypes.util.find_library("native_hsl")
    if sys_found:
        _add(Path(sys_found))

    return candidates


def _configure_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_void_p = ctypes.c_void_p
    c_int32 = ctypes.c_int32
    c_int64 = ctypes.c_int64
    c_int64_p = ctypes.POINTER(ctypes.c_int64)
    c_double_p = ctypes.POINTER(ctypes.c_double)

    lib.native_hsl_default_options.argtypes = [ctypes.POINTER(NativeHslOptionsC)]
    lib.native_hsl_default_options.restype = c_int32

    lib.native_hsl_create.argtypes = [
        ctypes.POINTER(NativeHslOptionsC),
        ctypes.POINTER(c_void_p),
    ]
    lib.native_hsl_create.restype = c_int32

    lib.native_hsl_analyze_csc.argtypes = [c_void_p, c_int64, c_int64_p, c_int64_p]
    lib.native_hsl_analyze_csc.restype = c_int32

    lib.native_hsl_factor_csc.argtypes = [
        c_void_p,
        c_int64,
        c_int64_p,
        c_int64_p,
        c_double_p,
    ]
    lib.native_hsl_factor_csc.restype = c_int32

    if hasattr(lib, "native_hsl_refactor_values"):
        lib.native_hsl_refactor_values.argtypes = [c_void_p, c_int64, c_double_p]
        lib.native_hsl_refactor_values.restype = c_int32

    if hasattr(lib, "native_hsl_last_error_message"):
        lib.native_hsl_last_error_message.argtypes = []
        lib.native_hsl_last_error_message.restype = ctypes.c_char_p

    if hasattr(lib, "native_hsl_solve_batch"):
        lib.native_hsl_solve_batch.argtypes = [
            c_void_p,
            c_int64,
            c_int64,
            c_double_p,
            c_double_p,
        ]
        lib.native_hsl_solve_batch.restype = c_int32

    lib.native_hsl_analyze_triplets.argtypes = [
        c_void_p,
        c_int64,
        c_int64,
        c_int64_p,
        c_int64_p,
    ]
    lib.native_hsl_analyze_triplets.restype = c_int32

    lib.native_hsl_factor_triplets.argtypes = [
        c_void_p,
        c_int64,
        c_int64,
        c_int64_p,
        c_int64_p,
        c_double_p,
    ]
    lib.native_hsl_factor_triplets.restype = c_int32

    lib.native_hsl_solve.argtypes = [c_void_p, c_int64, c_double_p, c_double_p]
    lib.native_hsl_solve.restype = c_int32

    if hasattr(lib, "native_hsl_inv_diag"):
        lib.native_hsl_inv_diag.argtypes = [c_void_p, c_int64, c_double_p]
        lib.native_hsl_inv_diag.restype = c_int32
    if hasattr(lib, "native_hsl_selected_inv"):
        lib.native_hsl_selected_inv.argtypes = [
            c_void_p, c_int64, c_int64, c_int64_p, c_int64_p, c_double_p, c_int64_p
        ]
        lib.native_hsl_selected_inv.restype = c_int32

    if hasattr(lib, "native_hsl_backward"):
        lib.native_hsl_backward.argtypes = [
            c_void_p, c_int64, c_int64, c_double_p, c_double_p, c_double_p, c_double_p
        ]
        lib.native_hsl_backward.restype = c_int32

    if hasattr(lib, "native_hsl_z_create"):
        lib.native_hsl_z_create.argtypes = [
            c_int32, ctypes.POINTER(NativeHslOptionsC), ctypes.POINTER(c_void_p)
        ]
        lib.native_hsl_z_create.restype = c_int32
        lib.native_hsl_z_factor_csc.argtypes = [
            c_void_p, c_int64, c_int64_p, c_int64_p, c_double_p
        ]
        lib.native_hsl_z_factor_csc.restype = c_int32
        lib.native_hsl_z_refactor_values.argtypes = [c_void_p, c_int64, c_double_p]
        lib.native_hsl_z_refactor_values.restype = c_int32
        lib.native_hsl_z_solve.argtypes = [c_void_p, c_int64, c_double_p, c_double_p]
        lib.native_hsl_z_solve.restype = c_int32
        lib.native_hsl_z_solve_batch.argtypes = [
            c_void_p, c_int64, c_int64, c_double_p, c_double_p
        ]
        lib.native_hsl_z_solve_batch.restype = c_int32
        lib.native_hsl_z_inv_diag.argtypes = [c_void_p, c_int64, c_double_p]
        lib.native_hsl_z_inv_diag.restype = c_int32
        lib.native_hsl_z_selected_inv.argtypes = [
            c_void_p, c_int64, c_int64, c_int64_p, c_int64_p, c_double_p, c_int64_p
        ]
        lib.native_hsl_z_selected_inv.restype = c_int32
        lib.native_hsl_z_backward.argtypes = [
            c_void_p, c_int64, c_int64, c_double_p, c_double_p, c_double_p, c_double_p
        ]
        lib.native_hsl_z_backward.restype = c_int32
        lib.native_hsl_z_get_stats.argtypes = [c_void_p, ctypes.POINTER(NativeHslStatsC)]
        lib.native_hsl_z_get_stats.restype = c_int32
        lib.native_hsl_z_destroy.argtypes = [c_void_p]
        lib.native_hsl_z_destroy.restype = c_int32

    lib.native_hsl_get_stats.argtypes = [c_void_p, ctypes.POINTER(NativeHslStatsC)]
    lib.native_hsl_get_stats.restype = c_int32

    lib.native_hsl_destroy.argtypes = [c_void_p]
    lib.native_hsl_destroy.restype = c_int32

    return lib


def _open_cdll(path: Path) -> ctypes.CDLL:
    if sys.platform.startswith("win") and hasattr(os, "add_dll_directory"):
        parent = str(path.resolve().parent)
        try:
            _DLL_DIR_HANDLES.append(os.add_dll_directory(parent))
        except OSError:
            pass
    return _configure_signatures(ctypes.CDLL(str(path)))


def load_library(
    lib_path: Optional[Union[str, os.PathLike[str]]] = None,
) -> ctypes.CDLL:
    """Load and cache the `native_hsl` shared library (thread-safe)."""
    with _LIB_LOCK:
        if lib_path is not None:
            resolved = Path(lib_path).resolve()
            key = str(resolved)
            cached = _LIB_CACHE.get(key)
            if cached is not None:
                return cached
            if not resolved.is_file():
                raise FileNotFoundError(
                    f"native-hsl shared library not found at {resolved}"
                )
            lib = _open_cdll(resolved)
            _LIB_CACHE[key] = lib
            return lib

        cached_default = _LIB_CACHE.get("__default__")
        if cached_default is not None:
            return cached_default

        tried: List[str] = []
        for candidate in _default_lib_candidates():
            tried.append(str(candidate))
            if candidate.is_file():
                resolved = candidate.resolve()
                key = str(resolved)
                lib = _LIB_CACHE.get(key)
                if lib is None:
                    lib = _open_cdll(resolved)
                    _LIB_CACHE[key] = lib
                _LIB_CACHE["__default__"] = lib
                return lib

        raise FileNotFoundError(
            "Could not locate native-hsl shared library. Set NATIVE_HSL_LIB or build "
            "with `cargo build --release --lib`. Tried: " + ", ".join(tried)
        )


_load_library = load_library


def _get_last_error_message(lib: Optional[ctypes.CDLL]) -> str:
    if lib is None or not hasattr(lib, "native_hsl_last_error_message"):
        return ""
    raw = lib.native_hsl_last_error_message()
    if not raw:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def last_error_message(
    lib_path: Optional[Union[str, os.PathLike[str]]] = None,
) -> str:
    """Return the thread-local diagnostic message from `native_hsl_last_error_message()`."""
    return _get_last_error_message(load_library(lib_path))


def _check_status(
    code: int, op: str, lib: Optional[ctypes.CDLL] = None
) -> None:
    if code == NATIVE_HSL_OK:
        return
    detail = _get_last_error_message(lib)
    suffix = f" ({detail})" if detail else ""
    if code == NATIVE_HSL_ERR_INVALID_ARGS:
        raise NativeHslInvalidArgsError(
            code, f"{op}: invalid arguments or non-finite input{suffix}"
        )
    if code == NATIVE_HSL_ERR_SINGULAR:
        raise NativeHslSingularError(code, f"{op}: matrix is singular{suffix}")
    if code == NATIVE_HSL_ERR_NUMERIC:
        raise NativeHslNumericError(code, f"{op}: numerical failure{suffix}")
    if code == NATIVE_HSL_ERR_PATTERN_MISMATCH:
        raise NativeHslPatternMismatchError(
            code, f"{op}: sparsity pattern mismatch{suffix}"
        )
    if code == NATIVE_HSL_ERR_OOM:
        raise NativeHslOutOfMemoryError(code, f"{op}: out of memory{suffix}")
    if code == NATIVE_HSL_ERR_PANIC:
        raise NativeHslPanicError(
            code, f"{op}: internal Rust panic caught at FFI boundary{suffix}"
        )
    raise NativeHslError(code, f"{op}: unknown error code{suffix}")


def _as_int64_buf(seq: Any) -> Tuple[Any, ctypes.POINTER(ctypes.c_int64), int]:
    """Convert a sequence or NumPy array to a contiguous int64 buffer + pointer + length."""
    if _np is not None:
        arr = _np.require(seq, dtype=_np.int64, requirements=["C", "A"]).ravel()
        ptr = (
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
            if arr.size > 0
            else ctypes.POINTER(ctypes.c_int64)()
        )
        return arr, ptr, int(arr.size)
    vals = [int(v) for v in seq]
    n = len(vals)
    buf = (ctypes.c_int64 * n)(*vals)
    ptr = (
        ctypes.cast(buf, ctypes.POINTER(ctypes.c_int64))
        if n > 0
        else ctypes.POINTER(ctypes.c_int64)()
    )
    return buf, ptr, n


def _as_float64_buf(seq: Any) -> Tuple[Any, ctypes.POINTER(ctypes.c_double), int]:
    """Convert a sequence or NumPy array to a contiguous float64 buffer + pointer + length."""
    if _np is not None:
        arr = _np.require(seq, dtype=_np.float64, requirements=["C", "A"]).ravel()
        ptr = (
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if arr.size > 0
            else ctypes.POINTER(ctypes.c_double)()
        )
        return arr, ptr, int(arr.size)
    vals = [float(v) for v in seq]
    n = len(vals)
    buf = (ctypes.c_double * n)(*vals)
    ptr = (
        ctypes.cast(buf, ctypes.POINTER(ctypes.c_double))
        if n > 0
        else ctypes.POINTER(ctypes.c_double)()
    )
    return buf, ptr, n


def _as_complex128_buf(seq: Any) -> Tuple[Any, ctypes.POINTER(ctypes.c_double), int]:
    """Convert a sequence or NumPy array to interleaved float64 (complex128) buffer + ptr + complex len."""
    if _np is not None:
        arr = _np.require(seq, dtype=_np.complex128, requirements=["C", "A"]).ravel()
        ptr = (
            arr.view(_np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if arr.size > 0
            else ctypes.POINTER(ctypes.c_double)()
        )
        return arr, ptr, int(arr.size)
    vals = [complex(v) for v in seq]
    n = len(vals)
    flat: List[float] = []
    for z in vals:
        flat.append(z.real)
        flat.append(z.imag)
    buf = (ctypes.c_double * (2 * n))(*flat)
    ptr = (
        ctypes.cast(buf, ctypes.POINTER(ctypes.c_double))
        if n > 0
        else ctypes.POINTER(ctypes.c_double)()
    )
    return buf, ptr, n


def _output_complex_buffer(length: int) -> Tuple[Any, ctypes.POINTER(ctypes.c_double)]:
    if _np is None:
        buf = (ctypes.c_double * (2 * length))()
        ptr = (
            ctypes.cast(buf, ctypes.POINTER(ctypes.c_double))
            if length > 0
            else ctypes.POINTER(ctypes.c_double)()
        )
        return buf, ptr
    out = _np.empty(length, dtype=_np.complex128)
    ptr = (
        out.view(_np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if length > 0
        else ctypes.POINTER(ctypes.c_double)()
    )
    return out, ptr


def _output_complex_array(buf: Any, length: int) -> Any:
    if _np is None:
        return [complex(buf[2 * i], buf[2 * i + 1]) for i in range(length)]
    return buf if length == buf.size else buf[:length].copy()


def _output_buffer(kind: Any, length: int) -> Tuple[Any, Any]:
    """Allocate uninitialized NumPy output when available, otherwise a ctypes array."""
    if _np is None:
        buf = (kind * length)()
        return buf, buf
    out = _np.empty(length, dtype=_np.dtype(kind))
    return out, out.ctypes.data_as(ctypes.POINTER(kind))


def _output_array(buf: Any, length: int) -> Any:
    if _np is None:
        return buf[:length]
    return buf if length == buf.size else buf[:length].copy()


def _check_col_ptr(n: int, cp: Any, cp_len: int, nnz: int) -> None:
    if cp_len != int(n) + 1 or int(n) <= 0:
        raise ValueError(f"expected a positive dimension and n+1 column pointers, got {n}, {cp_len}")
    if int(cp[-1]) != nnz:
        raise ValueError(f"col_ptr[-1] {cp[-1]} != row_idx length {nnz}")


def _stats_to_dict(s: NativeHslStatsC) -> SolverStats:
    inertia = Inertia(int(s.inertia_pos), int(s.inertia_neg), int(s.inertia_zero))
    return SolverStats(
        {
            "n": int(s.n),
            "nnz_a": int(s.nnz_a),
            "nnz_l": int(s.nnz_l),
            "num_supernodes": int(s.num_supernodes),
            "max_front_size": int(s.max_front_size),
            "num_2x2_pivots": int(s.num_2x2_pivots),
            "num_delayed_pivots": int(s.num_delayed_pivots),
            "num_zero_pivots": int(s.num_zero_pivots),
            "inertia_pos": inertia.positive,
            "inertia_neg": inertia.negative,
            "inertia_zero": inertia.zero,
            "inertia": inertia,
            "symbolic_ms": float(s.symbolic_ms),
            "factor_ms": float(s.factor_ms),
            "solve_ms": float(s.solve_ms),
            "ir_steps": int(s.ir_steps),
            "backward_error": float(s.backward_error),
        }
    )


class NativeHslSolver:
    """High-level Python interface to `native-hsl` symmetric indefinite LDL^T solver.

    Optional keyword parameters default to `None`, inheriting the exact runtime
    defaults from `native_hsl_default_options()` (including `small_pivot_tol = 1e-15`,
    `pivot_threshold = 0.01`, `scaling = True`, `nemin = 32`, `max_ir_steps = 2`).
    """

    def __init__(
        self,
        *,
        ordering: Optional[Union[str, int]] = None,
        pivot_strategy: Optional[Union[str, int]] = None,
        pivot_threshold: Optional[float] = None,
        small_pivot_tol: Optional[float] = None,
        static_reg: Optional[float] = None,
        scaling: Optional[bool] = None,
        nemin: Optional[int] = None,
        num_threads: Optional[int] = None,
        max_ir_steps: Optional[int] = None,
        ir_tol: Optional[float] = None,
        lib_path: Optional[Union[str, os.PathLike[str]]] = None,
    ) -> None:
        self._lib = load_library(lib_path)
        self._handle: Optional[ctypes.c_void_p] = None
        self._dimension: Optional[int] = 0
        self._csc_nnz: Optional[int] = None
        self._csc_cp_keep: Any = None
        self._csc_cp_ptr: Any = None
        self._csc_ri_keep: Any = None
        self._csc_ri_ptr: Any = None

        opts = NativeHslOptionsC()
        _check_status(
            self._lib.native_hsl_default_options(ctypes.byref(opts)),
            "native_hsl_default_options",
            self._lib,
        )

        if ordering is not None:
            ord_key = ordering.lower() if isinstance(ordering, str) else ordering
            if ord_key not in ORDERING_MAP:
                raise ValueError(f"Unknown ordering strategy: {ordering!r}")
            opts.ordering = ORDERING_MAP[ord_key]

        if pivot_strategy is not None:
            piv_key = (
                pivot_strategy.lower()
                if isinstance(pivot_strategy, str)
                else pivot_strategy
            )
            if piv_key not in PIVOT_MAP:
                raise ValueError(f"Unknown pivot strategy: {pivot_strategy!r}")
            opts.pivot_strategy = PIVOT_MAP[piv_key]

        if scaling is not None:
            opts.scaling = 1 if scaling else 0
        if nemin is not None:
            opts.nemin = int(nemin)
        if num_threads is not None:
            opts.num_threads = int(num_threads)
        if max_ir_steps is not None:
            opts.max_ir_steps = int(max_ir_steps)
        if pivot_threshold is not None:
            opts.pivot_threshold = float(pivot_threshold)
        if small_pivot_tol is not None:
            opts.small_pivot_tol = float(small_pivot_tol)
        if static_reg is not None:
            opts.static_reg = float(static_reg)
        if ir_tol is not None:
            opts.ir_tol = float(ir_tol)

        handle = ctypes.c_void_p()
        _check_status(
            self._lib.native_hsl_create(ctypes.byref(opts), ctypes.byref(handle)),
            "native_hsl_create",
            self._lib,
        )
        self._handle = handle

    def last_error_message(self) -> str:
        """Return the thread-local diagnostic message from `native_hsl_last_error_message()`."""
        return _get_last_error_message(self._lib)

    @property
    def closed(self) -> bool:
        """True once the underlying native handle has been released."""
        return self._handle is None or not bool(self._handle.value)

    def _require_handle(self) -> ctypes.c_void_p:
        if self._handle is None or not self._handle.value:
            raise RuntimeError("NativeHslSolver handle has already been closed")
        return self._handle

    def _clear_csc_cache(self) -> None:
        self._csc_nnz = None
        self._csc_cp_keep = None
        self._csc_cp_ptr = None
        self._csc_ri_keep = None
        self._csc_ri_ptr = None

    @property
    def _n(self) -> int:
        if self._dimension is None:
            self._dimension = int(self.stats()["n"])
        return self._dimension

    def _factor_status(self, code: int, op: str) -> None:
        try:
            _check_status(code, op, self._lib)
        except (NativeHslOutOfMemoryError, NativeHslNumericError, NativeHslPanicError):
            # Symbolic analysis may have installed a new pattern before
            # numeric factorization failed. Fetch the new dimension lazily.
            # A stats query here would clear the diagnostic for this call.
            self._clear_csc_cache()
            self._dimension = None
            raise

    def close(self) -> None:
        """Explicitly free the native solver handle (idempotent)."""
        if self._handle is not None and self._handle.value:
            handle = self._handle
            self._handle = None
            self._clear_csc_cache()
            self._lib.native_hsl_destroy(handle)

    def __enter__(self) -> "NativeHslSolver":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def analyze_csc(self, n: int, col_ptr: Any, row_idx: Any) -> SolverStats:
        """Run symbolic analysis on a 0-based lower-triangle CSC matrix pattern."""
        handle = self._require_handle()
        cp_keep, cp_ptr, cp_len = _as_int64_buf(col_ptr)
        ri_keep, ri_ptr, ri_len = _as_int64_buf(row_idx)
        _check_col_ptr(n, cp_keep, cp_len, ri_len)
        _check_status(
            self._lib.native_hsl_analyze_csc(
                handle, ctypes.c_int64(int(n)), cp_ptr, ri_ptr
            ),
            "native_hsl_analyze_csc",
            self._lib,
        )
        self._dimension = int(n)
        self._csc_nnz = ri_len
        self._csc_cp_keep = cp_keep
        self._csc_cp_ptr = cp_ptr
        self._csc_ri_keep = ri_keep
        self._csc_ri_ptr = ri_ptr
        return self.stats()

    def factor_csc(
        self, n: int, col_ptr: Any, row_idx: Any, values: Any
    ) -> SolverStats:
        """Run numeric LDL^T factorization on a 0-based lower-triangle CSC matrix."""
        handle = self._require_handle()
        cp_keep, cp_ptr, cp_len = _as_int64_buf(col_ptr)
        ri_keep, ri_ptr, ri_len = _as_int64_buf(row_idx)
        _v_keep, v_ptr, v_len = _as_float64_buf(values)
        _check_col_ptr(n, cp_keep, cp_len, ri_len)
        if ri_len != v_len:
            raise ValueError(f"row_idx length {ri_len} != values length {v_len}")
        code = self._lib.native_hsl_factor_csc(
            handle, ctypes.c_int64(int(n)), cp_ptr, ri_ptr, v_ptr
        )
        # The handle retains the pattern even when the numeric factor is singular.
        if code in (NATIVE_HSL_OK, NATIVE_HSL_ERR_SINGULAR):
            self._dimension = int(n)
            self._csc_nnz = ri_len
            self._csc_cp_keep = cp_keep
            self._csc_cp_ptr = cp_ptr
            self._csc_ri_keep = ri_keep
            self._csc_ri_ptr = ri_ptr
        self._factor_status(code, "native_hsl_factor_csc")
        return self.stats()

    def refactor_values(self, values: Any) -> SolverStats:
        """Re-factorize with new numerical values on the previously analyzed CSC pattern.

        Calls the v1.0 `native_hsl_refactor_values` fast path directly, avoiding repeated
        CSC index copying and sparsity revalidation in IPM, Newton, or shift-invert loops.
        """
        handle = self._require_handle()
        if self._csc_nnz is None or self._csc_cp_ptr is None:
            raise RuntimeError(
                "refactor_values requires a prior analyze_csc() or factor_csc() call"
            )
        _v_keep, v_ptr, v_len = _as_float64_buf(values)
        if v_len != self._csc_nnz:
            raise ValueError(
                f"values length {v_len} != cached CSC nnz ({self._csc_nnz})"
            )
        if hasattr(self._lib, "native_hsl_refactor_values"):
            _check_status(
                self._lib.native_hsl_refactor_values(
                    handle,
                    ctypes.c_int64(v_len),
                    v_ptr,
                ),
                "native_hsl_refactor_values",
                self._lib,
            )
        else:
            _check_status(
                self._lib.native_hsl_factor_csc(
                    handle,
                    ctypes.c_int64(self._n),
                    self._csc_cp_ptr,
                    self._csc_ri_ptr,
                    v_ptr,
                ),
                "native_hsl_factor_csc",
                self._lib,
            )
        return self.stats()

    def analyze_triplets(self, n: int, rows: Any, cols: Any) -> SolverStats:
        """Run symbolic analysis from 0-based symmetric triplets (any triangle)."""
        handle = self._require_handle()
        _r_keep, r_ptr, r_len = _as_int64_buf(rows)
        _c_keep, c_ptr, c_len = _as_int64_buf(cols)
        if r_len != c_len:
            raise ValueError(f"rows length {r_len} != cols length {c_len}")
        _check_status(
            self._lib.native_hsl_analyze_triplets(
                handle, ctypes.c_int64(int(n)), ctypes.c_int64(r_len), r_ptr, c_ptr
            ),
            "native_hsl_analyze_triplets",
            self._lib,
        )
        self._dimension = int(n)
        self._clear_csc_cache()
        return self.stats()

    def factor_triplets(
        self, n: int, rows: Any, cols: Any, values: Any
    ) -> SolverStats:
        """Run numeric LDL^T factorization from 0-based symmetric triplets."""
        handle = self._require_handle()
        _r_keep, r_ptr, r_len = _as_int64_buf(rows)
        _c_keep, c_ptr, c_len = _as_int64_buf(cols)
        _v_keep, v_ptr, v_len = _as_float64_buf(values)
        if not (r_len == c_len == v_len):
            raise ValueError(
                f"Triplet array lengths must match (rows={r_len}, cols={c_len}, values={v_len})"
            )
        code = self._lib.native_hsl_factor_triplets(
            handle, ctypes.c_int64(int(n)), ctypes.c_int64(r_len), r_ptr, c_ptr, v_ptr
        )
        if code in (NATIVE_HSL_OK, NATIVE_HSL_ERR_SINGULAR):
            self._dimension = int(n)
            self._clear_csc_cache()
        self._factor_status(code, "native_hsl_factor_triplets")
        return self.stats()

    def inv_diag(self) -> Any:
        """Return diag(inv(A)) in original order as a NumPy array or list.

        Positive max_ir_steps enables up to eight corrections per sampled
        inverse column when the remaining principal submatrix is definite.
        Set max_ir_steps=0 to use only the block recurrence.
        """
        handle = self._require_handle()
        if not hasattr(self._lib, "native_hsl_inv_diag"):
            raise RuntimeError("The loaded native-hsl library lacks selected inversion")
        n = self._n
        diag, d_ptr = _output_buffer(ctypes.c_double, n)
        _check_status(self._lib.native_hsl_inv_diag(handle, n, d_ptr),
                      "native_hsl_inv_diag", self._lib)
        return _output_array(diag, n)

    def selected_inv(self) -> SelectedInverse:
        """Compute inverse entries on the numeric factor pattern.

        Returns (col_ptr, row_idx, values) in zero-based lower CSC. Stored
        entries include fill, 2x2 pivot partners and structural zeros.
        Positive max_ir_steps enables up to eight corrections per sampled
        inverse column when the remaining principal submatrix is definite.
        Set max_ir_steps=0 to use only the block recurrence.
        """
        handle = self._require_handle()
        if not hasattr(self._lib, "native_hsl_selected_inv"):
            raise RuntimeError("The loaded native-hsl library lacks selected inversion")
        n = self._n
        func = self._lib.native_hsl_selected_inv
        nnz = ctypes.c_int64()
        _check_status(func(handle, n, 0, None, None, None, ctypes.byref(nnz)),
                      "native_hsl_selected_inv", self._lib)
        capacity = nnz.value
        col_ptr, cp_ptr = _output_buffer(ctypes.c_int64, n + 1)
        row_idx, ri_ptr = _output_buffer(ctypes.c_int64, capacity)
        values, val_ptr = _output_buffer(ctypes.c_double, capacity)
        _check_status(func(handle, n, capacity, cp_ptr, ri_ptr, val_ptr, ctypes.byref(nnz)),
                      "native_hsl_selected_inv", self._lib)
        return SelectedInverse(_output_array(col_ptr, n + 1),
                               _output_array(row_idx, nnz.value),
                               _output_array(values, nnz.value))

    def solve_vec_into(self, rhs: Any, out: Any) -> None:
        """Solve a single contiguous float64 vector `rhs` directly into `out`.

        Requires NumPy; `rhs` and `out` may alias (`rhs is out` is safe).
        """
        if _np is None:
            raise RuntimeError("solve_vec_into requires NumPy")
        handle = self._require_handle()
        rhs_arr = _np.require(rhs, dtype=_np.float64, requirements=["C", "A"]).ravel()
        n = int(rhs_arr.size)
        if self._n and n != self._n:
            raise ValueError(f"rhs length {n} != matrix dimension {self._n}")
        if out.size != n:
            raise ValueError(f"out length {out.size} != rhs length {n}")
        if (out.dtype != _np.float64 or not out.flags.c_contiguous
                or not out.flags.writeable or not out.flags.aligned):
            raise ValueError("out must be a writable, aligned, contiguous float64 NumPy array")
        rhs_ptr = rhs_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        _check_status(
            self._lib.native_hsl_solve(handle, ctypes.c_int64(n), rhs_ptr, out_ptr),
            "native_hsl_solve",
            self._lib,
        )

    def solve(self, rhs: Any) -> Tuple[Any, SolverStats]:
        """Solve A x = rhs using the active numeric factorization.

        Returns `(x, stats)` where `x` is a 1-D `numpy.ndarray[float64]`
        if NumPy is installed, otherwise a `list[float]`.
        """
        handle = self._require_handle()
        _rhs_keep, rhs_ptr, n = _as_float64_buf(rhs)
        if self._n and n != self._n:
            raise ValueError(f"rhs length {n} != matrix dimension {self._n}")

        if _np is not None:
            sol = _np.empty(n, dtype=_np.float64)
            sol_ptr = sol.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            _check_status(
                self._lib.native_hsl_solve(handle, ctypes.c_int64(n), rhs_ptr, sol_ptr),
                "native_hsl_solve",
                self._lib,
            )
            return sol, self.stats()

        sol_buf = (ctypes.c_double * n)()
        sol_ptr = ctypes.cast(sol_buf, ctypes.POINTER(ctypes.c_double))
        _check_status(
            self._lib.native_hsl_solve(handle, ctypes.c_int64(n), rhs_ptr, sol_ptr),
            "native_hsl_solve",
            self._lib,
        )
        return [float(sol_buf[i]) for i in range(n)], self.stats()

    def solve_batch(
        self, rhs_batch: Any, *, out: Optional[Any] = None
    ) -> Tuple[Any, SolverStats]:
        """Solve `A X = B` for multiple right-hand sides.

        With NumPy installed:
        - Accepts 2-D `(n, nrhs)` arrays (C-order or F-order) or 1-D `(n,)` arrays.
        - Allocates Fortran-ordered `(n, nrhs)` output when `out is None` so each
          column `sol[:, j]` is contiguous for zero-copy C writes.
        - `out` may alias `rhs_batch` for in-place solves.

        Without NumPy:
        - Accepts a sequence of `nrhs` right-hand side vectors of length `n` and
          returns a `list[list[float]]`.

        Returns `(sol, stats)`.
        """
        handle = self._require_handle()

        if _np is not None:
            b = _np.asarray(rhs_batch, dtype=_np.float64)
            if b.ndim == 1:
                if out is not None:
                    self.solve_vec_into(b, out)
                    return out, self.stats()
                return self.solve(b)
            if b.ndim != 2:
                raise ValueError(
                    f"rhs_batch must be 1-D or 2-D, got shape {b.shape} (ndim={b.ndim})"
                )
            n, nrhs = int(b.shape[0]), int(b.shape[1])
            if self._n and n != self._n:
                raise ValueError(
                    f"rhs_batch row count {n} != matrix dimension {self._n}"
                )
            if out is None:
                sol = _np.empty((n, nrhs), dtype=_np.float64, order="F")
            else:
                sol = out
                if sol.shape != (n, nrhs):
                    raise ValueError(
                        f"out shape {sol.shape} != rhs_batch shape {(n, nrhs)}"
                    )
                if sol.dtype != _np.float64:
                    raise ValueError(f"out must have dtype float64, got {sol.dtype}")

            if not sol.flags.writeable:
                raise ValueError("out must be writable")

            # Pass empty batches through too. The native handle still has
            # to refer to a successful factorization of the requested size.
            # Pack strided inputs once. The native batch call supports
            # overlapping buffers and commits output only after success.
            batch = getattr(self._lib, "native_hsl_solve_batch", None)
            if batch is None:
                # The only way for a vector-only library to validate the
                # current factor on an empty batch is a zero-RHS solve.
                if nrhs == 0:
                    self.solve(_np.zeros(n, dtype=_np.float64))
                work = _np.empty_like(sol, order="F")
                for j in range(nrhs):
                    self.solve_vec_into(b[:, j], work[:, j])
            else:
                data = _np.require(b, dtype=_np.float64, requirements=["F", "A"])
                work = sol if sol.flags.f_contiguous and sol.flags.aligned else _np.empty_like(sol, order="F")
                ptr = ctypes.POINTER(ctypes.c_double)
                _check_status(
                    batch(handle, n, nrhs, data.ctypes.data_as(ptr), work.ctypes.data_as(ptr)),
                    "native_hsl_solve_batch",
                    self._lib,
                )
            if work is not sol:
                _np.copyto(sol, work)
            return sol, self.stats()

        columns = list(rhs_batch)
        batch = getattr(self._lib, "native_hsl_solve_batch", None)
        if batch is None:
            if not columns:
                self.solve([0.0] * self._n)
            return [self.solve(vec)[0] for vec in columns], self.stats()
        n = self._n
        data = (ctypes.c_double * (n * len(columns)))()
        for j, column in enumerate(columns):
            values = list(column)
            if len(values) != n:
                raise ValueError(f"rhs length {len(values)} != matrix dimension {n}")
            data[j * n : (j + 1) * n] = values
        _check_status(
            batch(handle, n, len(columns), data, data),
            "native_hsl_solve_batch",
            self._lib,
        )
        return [data[j * n : (j + 1) * n] for j in range(len(columns))], self.stats()

    def solve_csc(
        self, n: int, col_ptr: Any, row_idx: Any, values: Any, rhs: Any
    ) -> Tuple[Any, SolverStats]:
        """Analyze (if needed), factor, and solve a lower-triangle CSC system."""
        self.factor_csc(n, col_ptr, row_idx, values)
        return self.solve(rhs)

    def solve_triplets(
        self, n: int, rows: Any, cols: Any, values: Any, rhs: Any
    ) -> Tuple[Any, SolverStats]:
        """Analyze (if needed), factor, and solve a symmetric triplet system."""
        self.factor_triplets(n, rows, cols, values)
        return self.solve(rhs)

    def backward(self, x: Any, grad_x: Any) -> Tuple[Any, Any]:
        """Reverse-mode differentiation of `A x = b` reusing the cached `LDL^T` factor.

        Given forward solution `x` and upstream gradient `grad_x = dL/dx`, returns
        `(grad_a_vals, grad_b)` where:
        - `grad_b = w` solving `A w = grad_x` (zero extra factorizations)
        - `grad_a_vals` matches the analyzed lower-triangle CSC pattern:
          diagonal `-w[i] * x[i]`, strict lower `-(w[i] * x[j] + w[j] * x[i])`.
        """
        handle = self._require_handle()
        if not hasattr(self._lib, "native_hsl_backward"):
            raise RuntimeError("The loaded native-hsl library lacks backward()")
        _x_keep, x_ptr, x_len = _as_float64_buf(x)
        _gx_keep, gx_ptr, gx_len = _as_float64_buf(grad_x)
        n = self._n
        if n and (x_len != n or gx_len != n):
            raise ValueError(
                f"x ({x_len}) and grad_x ({gx_len}) lengths must match matrix dimension {n}"
            )
        nnz = self._csc_nnz if self._csc_nnz is not None else int(self.stats()["nnz_a"])
        ga_buf, ga_ptr = _output_buffer(ctypes.c_double, nnz)
        gb_buf, gb_ptr = _output_buffer(ctypes.c_double, n)
        _check_status(
            self._lib.native_hsl_backward(
                handle, ctypes.c_int64(n), ctypes.c_int64(nnz), x_ptr, gx_ptr, ga_ptr, gb_ptr
            ),
            "native_hsl_backward",
            self._lib,
        )
        return _output_array(ga_buf, nnz), _output_array(gb_buf, n)

    def stats(self) -> SolverStats:
        """Return the latest solver statistics as a SolverStats dictionary."""
        handle = self._require_handle()
        st = NativeHslStatsC()
        _check_status(
            self._lib.native_hsl_get_stats(handle, ctypes.byref(st)),
            "native_hsl_get_stats",
            self._lib,
        )
        return _stats_to_dict(st)


class NativeHslComplexSolver:
    """High-level Python interface to `native-hsl` complex symmetric (`LDL^T`) and
    Hermitian (`LDL^H`) sparse direct solver, selected inversion, and `backward`.
    """

    def __init__(
        self,
        matrix_type: Union[str, int] = "symmetric",
        *,
        ordering: Optional[Union[str, int]] = None,
        pivot_threshold: Optional[float] = None,
        small_pivot_tol: Optional[float] = None,
        scaling: Optional[bool] = None,
        nemin: Optional[int] = None,
        num_threads: Optional[int] = None,
        max_ir_steps: Optional[int] = None,
        ir_tol: Optional[float] = None,
        lib_path: Optional[Union[str, os.PathLike[str]]] = None,
    ) -> None:
        self._lib = load_library(lib_path)
        if not hasattr(self._lib, "native_hsl_z_create"):
            raise RuntimeError("The loaded native-hsl library lacks complex LDL support")
        key = matrix_type.lower() if isinstance(matrix_type, str) else matrix_type
        if key not in COMPLEX_TYPE_MAP:
            raise ValueError(f"Unknown complex matrix_type: {matrix_type!r}")
        self._matrix_type = COMPLEX_TYPE_MAP[key]
        self._handle: Optional[ctypes.c_void_p] = None
        self._n: int = 0
        self._nnz: Optional[int] = None

        opts = NativeHslOptionsC()
        _check_status(
            self._lib.native_hsl_default_options(ctypes.byref(opts)),
            "native_hsl_default_options",
            self._lib,
        )
        if ordering is not None:
            ord_key = ordering.lower() if isinstance(ordering, str) else ordering
            if ord_key not in ORDERING_MAP:
                raise ValueError(f"Unknown ordering strategy: {ordering!r}")
            opts.ordering = ORDERING_MAP[ord_key]
        if scaling is not None:
            opts.scaling = 1 if scaling else 0
        if nemin is not None:
            opts.nemin = int(nemin)
        if num_threads is not None:
            opts.num_threads = int(num_threads)
        if max_ir_steps is not None:
            opts.max_ir_steps = int(max_ir_steps)
        if pivot_threshold is not None:
            opts.pivot_threshold = float(pivot_threshold)
        if small_pivot_tol is not None:
            opts.small_pivot_tol = float(small_pivot_tol)
        if ir_tol is not None:
            opts.ir_tol = float(ir_tol)

        handle = ctypes.c_void_p()
        _check_status(
            self._lib.native_hsl_z_create(
                ctypes.c_int32(self._matrix_type), ctypes.byref(opts), ctypes.byref(handle)
            ),
            "native_hsl_z_create",
            self._lib,
        )
        self._handle = handle

    @property
    def closed(self) -> bool:
        return self._handle is None or not bool(self._handle.value)

    def _require_handle(self) -> ctypes.c_void_p:
        if self._handle is None or not self._handle.value:
            raise RuntimeError("NativeHslComplexSolver handle has already been closed")
        return self._handle

    def close(self) -> None:
        if self._handle is not None and self._handle.value:
            handle = self._handle
            self._handle = None
            self._lib.native_hsl_z_destroy(handle)

    def __enter__(self) -> "NativeHslComplexSolver":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def factor_csc(
        self, n: int, col_ptr: Any, row_idx: Any, values: Any
    ) -> SolverStats:
        """Analyze (if needed) and factor a 0-based lower-triangle complex CSC matrix."""
        handle = self._require_handle()
        cp_keep, cp_ptr, cp_len = _as_int64_buf(col_ptr)
        ri_keep, ri_ptr, ri_len = _as_int64_buf(row_idx)
        _v_keep, v_ptr, v_len = _as_complex128_buf(values)
        if cp_len != int(n) + 1 or int(n) < 0:
            raise ValueError(f"expected non-negative n and n+1 col_ptr entries, got {n}, {cp_len}")
        if int(cp_keep[-1]) != ri_len or ri_len != v_len:
            raise ValueError(
                f"inconsistent CSC lengths: col_ptr[-1]={cp_keep[-1]}, row_idx={ri_len}, values={v_len}"
            )
        _check_status(
            self._lib.native_hsl_z_factor_csc(
                handle, ctypes.c_int64(int(n)), cp_ptr, ri_ptr, v_ptr
            ),
            "native_hsl_z_factor_csc",
            self._lib,
        )
        self._n = int(n)
        self._nnz = ri_len
        return self.stats()

    def refactor_values(self, values: Any) -> SolverStats:
        """Refactorize with new complex values on the previously analyzed CSC pattern."""
        handle = self._require_handle()
        if self._nnz is None:
            raise RuntimeError("refactor_values requires a prior factor_csc() call")
        _v_keep, v_ptr, v_len = _as_complex128_buf(values)
        if v_len != self._nnz:
            raise ValueError(f"values length {v_len} != cached CSC nnz ({self._nnz})")
        _check_status(
            self._lib.native_hsl_z_refactor_values(handle, ctypes.c_int64(v_len), v_ptr),
            "native_hsl_z_refactor_values",
            self._lib,
        )
        return self.stats()

    def solve(self, rhs: Any) -> Tuple[Any, SolverStats]:
        """Solve complex `A x = rhs`, returning `(x, stats)`."""
        handle = self._require_handle()
        _b_keep, b_ptr, n = _as_complex128_buf(rhs)
        if n != self._n:
            raise ValueError(f"rhs length {n} != matrix dimension {self._n}")
        sol, sol_ptr = _output_complex_buffer(n)
        _check_status(
            self._lib.native_hsl_z_solve(handle, ctypes.c_int64(n), b_ptr, sol_ptr),
            "native_hsl_z_solve",
            self._lib,
        )
        return _output_complex_array(sol, n), self.stats()

    def inv_diag(self) -> Any:
        """Return `diag(A^-1)` in original variable order as `complex128` array or list."""
        handle = self._require_handle()
        n = self._n
        diag, d_ptr = _output_complex_buffer(n)
        _check_status(
            self._lib.native_hsl_z_inv_diag(handle, ctypes.c_int64(n), d_ptr),
            "native_hsl_z_inv_diag",
            self._lib,
        )
        return _output_complex_array(diag, n)

    def selected_inv(self) -> SelectedInverse:
        """Return `(col_ptr, row_idx, values)` of `A^-1` on the stored factor pattern
        in sorted 0-based lower CSC (original variable order).
        """
        handle = self._require_handle()
        n = self._n
        func = self._lib.native_hsl_z_selected_inv
        nnz = ctypes.c_int64()
        _check_status(
            func(handle, ctypes.c_int64(n), ctypes.c_int64(0), None, None, None, ctypes.byref(nnz)),
            "native_hsl_z_selected_inv",
            self._lib,
        )
        capacity = nnz.value
        col_ptr, cp_ptr = _output_buffer(ctypes.c_int64, n + 1)
        row_idx, ri_ptr = _output_buffer(ctypes.c_int64, capacity)
        values, val_ptr = _output_complex_buffer(capacity)
        _check_status(
            func(
                handle,
                ctypes.c_int64(n),
                ctypes.c_int64(capacity),
                cp_ptr,
                ri_ptr,
                val_ptr,
                ctypes.byref(nnz),
            ),
            "native_hsl_z_selected_inv",
            self._lib,
        )
        return SelectedInverse(
            _output_array(col_ptr, n + 1),
            _output_array(row_idx, nnz.value),
            _output_complex_array(values, nnz.value),
        )

    def backward(self, x: Any, grad_x: Any) -> Tuple[Any, Any]:
        """Reverse-mode differentiation of complex `A x = b` for real-valued loss `L(x)`.

        Uses the Euclidean / PyTorch Wirtinger convention (`grad_z = dL/d(Re z) + i*dL/d(Im z)`).
        Returns `(grad_a_vals, grad_b)` on the analyzed lower-triangle CSC pattern.
        """
        handle = self._require_handle()
        _x_keep, x_ptr, x_len = _as_complex128_buf(x)
        _gx_keep, gx_ptr, gx_len = _as_complex128_buf(grad_x)
        n = self._n
        if x_len != n or gx_len != n:
            raise ValueError(
                f"x ({x_len}) and grad_x ({gx_len}) lengths must match matrix dimension {n}"
            )
        nnz = self._nnz if self._nnz is not None else int(self.stats()["nnz_a"])
        ga_buf, ga_ptr = _output_complex_buffer(nnz)
        gb_buf, gb_ptr = _output_complex_buffer(n)
        _check_status(
            self._lib.native_hsl_z_backward(
                handle, ctypes.c_int64(n), ctypes.c_int64(nnz), x_ptr, gx_ptr, ga_ptr, gb_ptr
            ),
            "native_hsl_z_backward",
            self._lib,
        )
        return _output_complex_array(ga_buf, nnz), _output_complex_array(gb_buf, n)

    def stats(self) -> SolverStats:
        handle = self._require_handle()
        st = NativeHslStatsC()
        _check_status(
            self._lib.native_hsl_z_get_stats(handle, ctypes.byref(st)),
            "native_hsl_z_get_stats",
            self._lib,
        )
        return _stats_to_dict(st)


__all__ = [
    "NATIVE_HSL_OK",
    "NATIVE_HSL_ERR_INVALID_ARGS",
    "NATIVE_HSL_ERR_SINGULAR",
    "NATIVE_HSL_ERR_NUMERIC",
    "NATIVE_HSL_ERR_PATTERN_MISMATCH",
    "NATIVE_HSL_ERR_OOM",
    "NATIVE_HSL_ERR_PANIC",
    "NATIVE_HSL_COMPLEX_SYMMETRIC",
    "NATIVE_HSL_COMPLEX_HERMITIAN",
    "DEFAULT_SMALL_PIVOT_TOL",
    "Inertia",
    "SelectedInverse",
    "SolverStats",
    "NativeHslError",
    "NativeHslInvalidArgsError",
    "NativeHslSingularError",
    "NativeHslNumericError",
    "NativeHslPatternMismatchError",
    "NativeHslOutOfMemoryError",
    "NativeHslPanicError",
    "NativeHslOptionsC",
    "NativeHslStatsC",
    "NativeHslSolver",
    "NativeHslComplexSolver",
    "load_library",
    "last_error_message",
]

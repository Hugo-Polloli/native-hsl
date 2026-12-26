"""
    NativeHSL

Idiomatic Julia `SparseArrays` / `LinearAlgebra` wrapper for the `native-hsl`
symmetric indefinite sparse `LDLᵀ` direct solver (`native_hsl.dll` / `libnative_hsl.so`
/ `libnative_hsl.dylib`).

# Main API
- `F = ldlt(Symmetric(A); kwargs...)` — analyze and factorize a symmetric sparse matrix.
- `factorize!(F, A)` / `ldlt!(F, A)` — refactorize in place, reusing symbolic analysis
  automatically when the lower-triangle sparsity pattern is unchanged.
- `x = F \\ b` and `ldiv!(x, F, b)` / `ldiv!(F, b)` — solve `A * x = b` (vector or matrix RHS).
- `inertia(F) -> (pos, neg, zero)` — exact Sylvester inertia `(n_pos, n_neg, n_zero)`.
- `stats(F) -> NativeHslStats` — factorization and solve diagnostics.
- `close(F)` — explicitly release the native handle (also released safely by GC finalizer).
"""
module NativeHSL

using Libdl
using LinearAlgebra
using SparseArrays

import Base: \, close, eltype, isopen, show, size
import LinearAlgebra: Factorization, adjoint, inertia, issuccess, ldiv!, ldlt, ldlt!, transpose

export NativeHslFactorization,
    NativeHslOptions,
    NativeHslStats,
    NativeHslError,
    NATIVE_HSL_OK,
    NATIVE_HSL_ERR_INVALID_ARGS,
    NATIVE_HSL_ERR_SINGULAR,
    NATIVE_HSL_ERR_NUMERIC,
    NATIVE_HSL_ERR_PATTERN_MISMATCH,
    NATIVE_HSL_ERR_OOM,
    NATIVE_HSL_ERR_PANIC,
    NATIVE_HSL_ORDERING_AUTO,
    NATIVE_HSL_ORDERING_AMD,
    NATIVE_HSL_ORDERING_ND,
    NATIVE_HSL_ORDERING_NATURAL,
    NATIVE_HSL_PIVOT_APTP,
    NATIVE_HSL_PIVOT_BK,
    NATIVE_HSL_PIVOT_ROOK,
    default_options,
    analyze!,
    factorize!,
    analyze_csc0!,
    factorize_csc0!,
    analyze_triplets!,
    factorize_triplets!,
    inertia,
    stats,
    ldlt,
    ldlt!,
    ldiv!,
    library_path,
    set_library_path!

# ---------------------------------------------------------------------------
# C ABI constants (matching include/native_hsl.h)
# ---------------------------------------------------------------------------

const NATIVE_HSL_OK                   = Int32(0)
const NATIVE_HSL_ERR_INVALID_ARGS     = Int32(-1)
const NATIVE_HSL_ERR_SINGULAR         = Int32(-2)
const NATIVE_HSL_ERR_NUMERIC          = Int32(-3)
const NATIVE_HSL_ERR_PATTERN_MISMATCH = Int32(-4)
const NATIVE_HSL_ERR_OOM              = Int32(-5)
const NATIVE_HSL_ERR_PANIC            = Int32(-99)

const NATIVE_HSL_ORDERING_AUTO    = Int32(0)
const NATIVE_HSL_ORDERING_AMD     = Int32(1)
const NATIVE_HSL_ORDERING_ND      = Int32(2)
const NATIVE_HSL_ORDERING_NATURAL = Int32(3)

const NATIVE_HSL_PIVOT_APTP       = Int32(0)
const NATIVE_HSL_PIVOT_BK         = Int32(1)
const NATIVE_HSL_PIVOT_ROOK       = Int32(2)

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

"""
    NativeHslError(code::Int32, op::Symbol, message::String)

Exception thrown when a `native-hsl` C ABI call returns a non-zero status code
or when an operation is attempted on a closed/unfactored handle.
"""
struct NativeHslError <: Exception
    code::Int32
    op::Symbol
    message::String
end

function Base.showerror(io::IO, err::NativeHslError)
    print(io, "NativeHslError(", err.code, ", :", err.op, "): ", err.message)
end

function _check_status(code::Int32, op::Symbol)
    code == NATIVE_HSL_OK && return nothing
    msg = if code == NATIVE_HSL_ERR_INVALID_ARGS
        "invalid arguments, index bounds, or non-finite input"
    elseif code == NATIVE_HSL_ERR_SINGULAR
        "matrix is numerically singular (zero pivot encountered)"
    elseif code == NATIVE_HSL_ERR_NUMERIC
        "numerical or internal solver failure"
    elseif code == NATIVE_HSL_ERR_PATTERN_MISMATCH
        "sparsity pattern differs from cached symbolic analysis"
    elseif code == NATIVE_HSL_ERR_OOM
        "memory allocation failed (out of memory)"
    elseif code == NATIVE_HSL_ERR_PANIC
        "internal Rust panic caught at FFI boundary"
    else
        "unknown native-hsl error code $code"
    end
    throw(NativeHslError(code, op, msg))
end

# ---------------------------------------------------------------------------
# C-ABI compatible structs (exact byte layout matching include/native_hsl.h)
# ---------------------------------------------------------------------------

"""
    NativeHslOptions

C-ABI compatible configuration struct for `native-hsl` (56 bytes, zero internal padding).
Construct via keyword arguments, e.g.:
```julia
NativeHslOptions(ordering = :auto, pivot_strategy = :aptp, pivot_threshold = 0.01)
```
"""
struct NativeHslOptions
    ordering::Int32
    pivot_strategy::Int32
    scaling::Int32
    nemin::Int32
    num_threads::Int32
    max_ir_steps::Int32
    pivot_threshold::Float64
    small_pivot_tol::Float64
    static_reg::Float64
    ir_tol::Float64
end

"""
    NativeHslStats

C-ABI compatible diagnostic statistics struct returned by `stats(F)` (128 bytes).
"""
struct NativeHslStats
    n::Int64
    nnz_a::Int64
    nnz_l::Int64
    num_supernodes::Int64
    max_front_size::Int64
    num_2x2_pivots::Int64
    num_delayed_pivots::Int64
    num_zero_pivots::Int64
    inertia_pos::Int64
    inertia_neg::Int64
    inertia_zero::Int64
    symbolic_ms::Float64
    factor_ms::Float64
    solve_ms::Float64
    ir_steps::Int64
    backward_error::Float64
end

function _zero_stats()
    return NativeHslStats(
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        Int64(0), Int64(0), Int64(0), 0.0, 0.0, 0.0, Int64(0), 0.0,
    )
end

function _parse_ordering(x)::Int32
    if x isa Integer
        v = Int32(x)
        v in (NATIVE_HSL_ORDERING_AUTO, NATIVE_HSL_ORDERING_AMD,
              NATIVE_HSL_ORDERING_ND, NATIVE_HSL_ORDERING_NATURAL) && return v
        throw(ArgumentError("Unknown ordering integer code: $x"))
    end
    key = Symbol(lowercase(String(x)))
    key === :auto && return NATIVE_HSL_ORDERING_AUTO
    key === :amd && return NATIVE_HSL_ORDERING_AMD
    (key === :nd || key === :nested_dissection) && return NATIVE_HSL_ORDERING_ND
    key === :natural && return NATIVE_HSL_ORDERING_NATURAL
    throw(ArgumentError("Unknown ordering strategy: $(repr(x)). Expected :auto, :amd, :nd, or :natural."))
end

function _parse_pivot_strategy(x)::Int32
    if x isa Integer
        v = Int32(x)
        v in (NATIVE_HSL_PIVOT_APTP, NATIVE_HSL_PIVOT_BK, NATIVE_HSL_PIVOT_ROOK) && return v
        throw(ArgumentError("Unknown pivot_strategy integer code: $x"))
    end
    key = Symbol(lowercase(String(x)))
    key === :aptp && return NATIVE_HSL_PIVOT_APTP
    (key === :bk || key === :bunch_kaufman) && return NATIVE_HSL_PIVOT_BK
    key === :rook && return NATIVE_HSL_PIVOT_ROOK
    throw(ArgumentError("Unknown pivot_strategy: $(repr(x)). Expected :aptp, :bk, or :rook."))
end

# ---------------------------------------------------------------------------
# Dynamic library loading & cached C function pointers
# ---------------------------------------------------------------------------

const _LIB_LOCK = ReentrantLock()
const _LIB_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)
const _LIB_PATH = Ref{String}("")
const _OVERRIDE_LIB_PATH = Ref{String}("")

const _FN_DEFAULT_OPTIONS  = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_CREATE           = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_ANALYZE_CSC      = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_FACTOR_CSC       = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_ANALYZE_TRIPLETS = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_FACTOR_TRIPLETS  = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_SOLVE            = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_GET_STATS        = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_DESTROY          = Ref{Ptr{Cvoid}}(C_NULL)

function _platform_lib_names()
    if Sys.iswindows()
        return ("native_hsl.dll",)
    elseif Sys.isapple()
        return ("libnative_hsl.dylib", "native_hsl.dylib")
    else
        return ("libnative_hsl.so", "native_hsl.so")
    end
end

function _candidate_lib_paths()
    candidates = String[]
    if !isempty(_OVERRIDE_LIB_PATH[])
        push!(candidates, _OVERRIDE_LIB_PATH[])
    end
    env_path = get(ENV, "NATIVE_HSL_LIB", "")
    if !isempty(env_path)
        push!(candidates, env_path)
    end

    names = _platform_lib_names()
    seen_dirs = Set{String}()
    for start_dir in (@__DIR__, pwd())
        dir = abspath(start_dir)
        for _ in 1:9
            if !(dir in seen_dirs)
                push!(seen_dirs, dir)
                for profile in ("release", "debug")
                    for name in names
                        push!(candidates, joinpath(dir, "target", profile, name))
                    end
                end
            end
            parent = dirname(dir)
            parent == dir && break
            dir = parent
        end
    end
    return candidates
end

function _resolve_lib_path()
    tried = _candidate_lib_paths()
    for p in tried
        if isfile(p)
            return abspath(p)
        end
    end
    found = Libdl.find_library(collect(_platform_lib_names()))
    if !isempty(found)
        return found
    end
    error(
        "Could not locate native-hsl shared library. Set ENV[\"NATIVE_HSL_LIB\"] or call " *
        "NativeHSL.set_library_path!(path). Tried: " * join(tried, ", ")
    )
end

function _ensure_loaded()
    _LIB_HANDLE[] != C_NULL && return _LIB_HANDLE[]
    lock(_LIB_LOCK) do
        _LIB_HANDLE[] != C_NULL && return _LIB_HANDLE[]
        path = _resolve_lib_path()
        h = Libdl.dlopen(path)
        _FN_DEFAULT_OPTIONS[]  = Libdl.dlsym(h, :native_hsl_default_options)
        _FN_CREATE[]           = Libdl.dlsym(h, :native_hsl_create)
        _FN_ANALYZE_CSC[]      = Libdl.dlsym(h, :native_hsl_analyze_csc)
        _FN_FACTOR_CSC[]       = Libdl.dlsym(h, :native_hsl_factor_csc)
        _FN_ANALYZE_TRIPLETS[] = Libdl.dlsym(h, :native_hsl_analyze_triplets)
        _FN_FACTOR_TRIPLETS[]  = Libdl.dlsym(h, :native_hsl_factor_triplets)
        _FN_SOLVE[]            = Libdl.dlsym(h, :native_hsl_solve)
        _FN_GET_STATS[]        = Libdl.dlsym(h, :native_hsl_get_stats)
        _FN_DESTROY[]          = Libdl.dlsym(h, :native_hsl_destroy)
        _LIB_PATH[] = path
        _LIB_HANDLE[] = h
        return h
    end
end

"""
    library_path() -> String

Return the resolved path of the loaded `native-hsl` shared library (loading it if needed).
"""
function library_path()
    _ensure_loaded()
    return _LIB_PATH[]
end

"""
    set_library_path!(path::AbstractString)

Configure an explicit shared-library path for `native-hsl`. Must be called before
creating solvers (or reloads the cached function pointers when changed).
"""
function set_library_path!(path::AbstractString)
    isfile(path) || throw(ArgumentError("native-hsl library file not found: $path"))
    lock(_LIB_LOCK) do
        _OVERRIDE_LIB_PATH[] = abspath(String(path))
        _LIB_HANDLE[] = C_NULL
    end
    _ensure_loaded()
    return _LIB_PATH[]
end

# ---------------------------------------------------------------------------
# Thin ccall wrappers
# ---------------------------------------------------------------------------

"""
    default_options() -> NativeHslOptions

Query the native library for its default solver options.
"""
function default_options()
    _ensure_loaded()
    opts_ref = Ref{NativeHslOptions}()
    code = ccall(_FN_DEFAULT_OPTIONS[], Int32, (Ref{NativeHslOptions},), opts_ref)
    _check_status(code, :native_hsl_default_options)
    return opts_ref[]
end

function NativeHslOptions(;
    ordering = nothing,
    pivot_strategy = nothing,
    scaling = nothing,
    nemin = nothing,
    num_threads = nothing,
    max_ir_steps = nothing,
    pivot_threshold = nothing,
    small_pivot_tol = nothing,
    static_reg = nothing,
    ir_tol = nothing,
)
    d = default_options()
    return NativeHslOptions(
        ordering === nothing ? d.ordering : _parse_ordering(ordering),
        pivot_strategy === nothing ? d.pivot_strategy : _parse_pivot_strategy(pivot_strategy),
        scaling === nothing ? d.scaling : Int32(Bool(scaling) ? 1 : 0),
        nemin === nothing ? d.nemin : Int32(nemin),
        num_threads === nothing ? d.num_threads : Int32(num_threads),
        max_ir_steps === nothing ? d.max_ir_steps : Int32(max_ir_steps),
        pivot_threshold === nothing ? d.pivot_threshold : Float64(pivot_threshold),
        small_pivot_tol === nothing ? d.small_pivot_tol : Float64(small_pivot_tol),
        static_reg === nothing ? d.static_reg : Float64(static_reg),
        ir_tol === nothing ? d.ir_tol : Float64(ir_tol),
    )
end

function _c_create(opts::NativeHslOptions)::Ptr{Cvoid}
    _ensure_loaded()
    opts_ref = Ref(opts)
    handle_ref = Ref{Ptr{Cvoid}}(C_NULL)
    code = ccall(
        _FN_CREATE[],
        Int32,
        (Ref{NativeHslOptions}, Ref{Ptr{Cvoid}}),
        opts_ref,
        handle_ref,
    )
    _check_status(code, :native_hsl_create)
    return handle_ref[]
end

function _c_destroy(handle::Ptr{Cvoid})::Int32
    fn = _FN_DESTROY[]
    (handle == C_NULL || fn == C_NULL) && return NATIVE_HSL_OK
    return ccall(fn, Int32, (Ptr{Cvoid},), handle)
end

function _c_analyze_csc(
    handle::Ptr{Cvoid},
    n::Int,
    colptr0::Vector{Int64},
    rowval0::Vector{Int64},
)::Int32
    nnz = Int(colptr0[n + 1])
    GC.@preserve colptr0 rowval0 begin
        ri_ptr = nnz == 0 ? Ptr{Int64}(C_NULL) : pointer(rowval0)
        return ccall(
            _FN_ANALYZE_CSC[],
            Int32,
            (Ptr{Cvoid}, Int64, Ptr{Int64}, Ptr{Int64}),
            handle,
            Int64(n),
            pointer(colptr0),
            ri_ptr,
        )
    end
end

function _c_factor_csc(
    handle::Ptr{Cvoid},
    n::Int,
    colptr0::Vector{Int64},
    rowval0::Vector{Int64},
    vals::Vector{Float64},
)::Int32
    nnz = Int(colptr0[n + 1])
    GC.@preserve colptr0 rowval0 vals begin
        ri_ptr = nnz == 0 ? Ptr{Int64}(C_NULL) : pointer(rowval0)
        v_ptr  = nnz == 0 ? Ptr{Float64}(C_NULL) : pointer(vals)
        return ccall(
            _FN_FACTOR_CSC[],
            Int32,
            (Ptr{Cvoid}, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Float64}),
            handle,
            Int64(n),
            pointer(colptr0),
            ri_ptr,
            v_ptr,
        )
    end
end

function _c_analyze_triplets(
    handle::Ptr{Cvoid},
    n::Int,
    rows0::Vector{Int64},
    cols0::Vector{Int64},
)::Int32
    nnz = length(rows0)
    GC.@preserve rows0 cols0 begin
        r_ptr = nnz == 0 ? Ptr{Int64}(C_NULL) : pointer(rows0)
        c_ptr = nnz == 0 ? Ptr{Int64}(C_NULL) : pointer(cols0)
        return ccall(
            _FN_ANALYZE_TRIPLETS[],
            Int32,
            (Ptr{Cvoid}, Int64, Int64, Ptr{Int64}, Ptr{Int64}),
            handle,
            Int64(n),
            Int64(nnz),
            r_ptr,
            c_ptr,
        )
    end
end

function _c_factor_triplets(
    handle::Ptr{Cvoid},
    n::Int,
    rows0::Vector{Int64},
    cols0::Vector{Int64},
    vals::Vector{Float64},
)::Int32
    nnz = length(rows0)
    GC.@preserve rows0 cols0 vals begin
        r_ptr = nnz == 0 ? Ptr{Int64}(C_NULL) : pointer(rows0)
        c_ptr = nnz == 0 ? Ptr{Int64}(C_NULL) : pointer(cols0)
        v_ptr = nnz == 0 ? Ptr{Float64}(C_NULL) : pointer(vals)
        return ccall(
            _FN_FACTOR_TRIPLETS[],
            Int32,
            (Ptr{Cvoid}, Int64, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Float64}),
            handle,
            Int64(n),
            Int64(nnz),
            r_ptr,
            c_ptr,
            v_ptr,
        )
    end
end

function _c_solve(
    handle::Ptr{Cvoid},
    n::Int,
    rhs::Ptr{Float64},
    sol::Ptr{Float64},
)::Int32
    return ccall(
        _FN_SOLVE[],
        Int32,
        (Ptr{Cvoid}, Int64, Ptr{Float64}, Ptr{Float64}),
        handle,
        Int64(n),
        rhs,
        sol,
    )
end

function _c_get_stats(handle::Ptr{Cvoid})::NativeHslStats
    st_ref = Ref(_zero_stats())
    code = ccall(_FN_GET_STATS[], Int32, (Ptr{Cvoid}, Ref{NativeHslStats}), handle, st_ref)
    _check_status(code, :native_hsl_get_stats)
    return st_ref[]
end

# ---------------------------------------------------------------------------
# Factorization type & GC-safe lifecycle
# ---------------------------------------------------------------------------

"""
    NativeHslFactorization <: LinearAlgebra.Factorization{Float64}

Symmetric indefinite sparse `LDLᵀ` factorization backed by `native-hsl`.

Owns an opaque C handle that is freed automatically by a lock-free GC finalizer
(`native_hsl_destroy`), or deterministically via `close(F)`.

Reuses internal 0-based CSC conversion buffers across `factorize!(F, A)` calls,
and passes `A.nzval` strictly zero-copy whenever `A` is already a sorted lower-triangle
`SparseMatrixCSC{Float64}`.
"""
mutable struct NativeHslFactorization <: Factorization{Float64}
    @atomic handle::Ptr{Cvoid}
    n::Int
    options::NativeHslOptions
    analyzed::Bool
    factored::Bool
    num_analyses::Int
    num_factorizations::Int
    zero_copy_values::Bool
    last_nnz::Int
    colptr0::Vector{Int64}
    rowval0::Vector{Int64}
    nzval_buf::Vector{Float64}
    work_pos::Vector{Int64}

    function NativeHslFactorization(opts::NativeHslOptions = default_options())
        h = _c_create(opts)
        F = new(
            h,
            0,
            opts,
            false,
            false,
            0,
            0,
            false,
            0,
            Int64[],
            Int64[],
            Float64[],
            Int64[],
        )
        finalizer(_finalize_factorization, F)
        return F
    end
end

function _finalize_factorization(F::NativeHslFactorization)
    h = @atomicswap F.handle = C_NULL
    if h != C_NULL
        _c_destroy(h)
    end
    return nothing
end

"""
    close(F::NativeHslFactorization)

Release the underlying native solver handle immediately. Safe to call multiple times;
subsequent GC finalization is a no-op.
"""
function Base.close(F::NativeHslFactorization)
    h = @atomicswap F.handle = C_NULL
    if h != C_NULL
        F.analyzed = false
        F.factored = false
        _c_destroy(h)
    end
    return nothing
end

Base.isopen(F::NativeHslFactorization) = (@atomic F.handle) != C_NULL

function _require_handle(F::NativeHslFactorization, op::Symbol)::Ptr{Cvoid}
    h = @atomic F.handle
    h == C_NULL && throw(NativeHslError(NATIVE_HSL_ERR_INVALID_ARGS, op, "NativeHslFactorization handle has been closed"))
    return h
end

# ---------------------------------------------------------------------------
# Zero-copy & buffer-reusing SparseMatrixCSC lower-triangle conversion
# ---------------------------------------------------------------------------

"""
Inspect a `SparseMatrixCSC` in a single linear pass to determine triangle occupancy
and whether row indices are strictly increasing within each column.
"""
function _scan_csc_triangle(A::SparseMatrixCSC)
    n = size(A, 2)
    colptr = A.colptr
    rowval = A.rowval
    all_lower = true
    all_upper = true
    strictly_sorted = true
    nnz_lower = 0
    nnz_upper = 0
    @inbounds for j in 1:n
        start_idx = Int(colptr[j])
        end_idx = Int(colptr[j + 1]) - 1
        prev_r = 0
        for idx in start_idx:end_idx
            r = Int(rowval[idx])
            if r <= prev_r
                strictly_sorted = false
            end
            prev_r = r
            if r >= j
                nnz_lower += 1
            else
                all_lower = false
            end
            if r <= j
                nnz_upper += 1
            else
                all_upper = false
            end
        end
    end
    return all_lower, all_upper, strictly_sorted, nnz_lower, nnz_upper
end

function _matches_1based_pattern(
    colptr0::Vector{Int64},
    rowval0::Vector{Int64},
    colptr::AbstractVector{<:Integer},
    rowval::AbstractVector{<:Integer},
    n::Int,
    nnz::Int,
)::Bool
    (length(colptr0) >= n + 1 && length(rowval0) >= nnz) || return false
    @inbounds for j in 1:(n + 1)
        colptr0[j] == Int64(colptr[j]) - 1 || return false
    end
    @inbounds for k in 1:nnz
        rowval0[k] == Int64(rowval[k]) - 1 || return false
    end
    return true
end

"""
Populate `F.colptr0`, `F.rowval0`, and return `(vals_vec, pattern_unchanged, zero_copy_vals)`
for a canonical 0-based lower-triangle CSC representation of `(A, uplo)`.

- If `A` is already a strictly sorted lower-triangle `SparseMatrixCSC{Float64}` and we read
  from `:L`, `vals_vec === A.nzval` (strictly zero-copy on numerical values) and, when the
  sparsity pattern matches the cached pattern, zero bytes are allocated.
- If `uplo == :L` and `A` also stores upper entries, extracts `row >= col` in a single pass
  into `F`'s reusable buffers with zero intermediate `SparseMatrixCSC`.
- If `uplo == :U`, transposes the upper triangle (`row <= col`) into strictly sorted 0-based
  lower-triangle CSC in two O(n + nnz) passes using `F`'s reusable buffers.
"""
function _prepare_lower_csc!(
    F::NativeHslFactorization,
    A::SparseMatrixCSC{Tv, Ti},
    uplo::Symbol,
    need_values::Bool,
)::Tuple{Vector{Float64}, Bool, Bool, Bool} where {Tv<:Real, Ti<:Integer}
    m, n = size(A)
    m == n || throw(DimensionMismatch("Matrix must be square, got $(m)x$(n)"))
    n > 0 || throw(ArgumentError("Matrix dimension must be positive, got $n"))

    all_lower, all_upper, strictly_sorted, nnz_lower, nnz_upper = _scan_csc_triangle(A)
    if !strictly_sorted
        return F.nzval_buf, false, false, false # ok=false -> triplet fallback
    end

    effective_uplo = if uplo === :A
        if all_lower
            :L
        elseif all_upper
            :U
        else
            :L
        end
    else
        uplo
    end

    colptr = A.colptr
    rowval = A.rowval
    nzval = A.nzval

    if effective_uplo === :L && all_lower
        # FAST ZERO-COPY PATH: A is already strictly sorted lower-triangle CSC!
        nnz = nnz_lower
        pattern_same = F.analyzed && F.n == n && F.last_nnz == nnz &&
            _matches_1based_pattern(F.colptr0, F.rowval0, colptr, rowval, n, nnz)
        if !pattern_same
            if length(F.colptr0) < n + 1
                resize!(F.colptr0, n + 1)
            end
            if length(F.rowval0) < nnz
                resize!(F.rowval0, nnz)
            end
            @inbounds for j in 1:(n + 1)
                F.colptr0[j] = Int64(colptr[j]) - 1
            end
            @inbounds for k in 1:nnz
                F.rowval0[k] = Int64(rowval[k]) - 1
            end
        end

        if !need_values
            return F.nzval_buf, pattern_same, (Tv === Float64), true
        elseif Tv === Float64 && nzval isa Vector{Float64}
            # Zero-copy pass-through of A.nzval!
            return nzval, pattern_same, true, true
        else
            if length(F.nzval_buf) < nnz
                resize!(F.nzval_buf, nnz)
            end
            @inbounds for k in 1:nnz
                F.nzval_buf[k] = Float64(nzval[k])
            end
            return F.nzval_buf, pattern_same, false, true
        end
    elseif effective_uplo === :L
        # Single-pass lower-triangle filter into reusable buffers
        nnz = nnz_lower
        pattern_same = F.analyzed && F.n == n && F.last_nnz == nnz &&
            length(F.colptr0) >= n + 1 && length(F.rowval0) >= nnz
        if length(F.colptr0) < n + 1
            resize!(F.colptr0, n + 1)
        end
        if length(F.rowval0) < nnz
            resize!(F.rowval0, nnz)
        end
        if need_values && length(F.nzval_buf) < nnz
            resize!(F.nzval_buf, nnz)
        end

        c0 = F.colptr0
        r0 = F.rowval0
        vbuf = F.nzval_buf

        if pattern_same && c0[1] != 0
            pattern_same = false
        end
        c0[1] = 0
        pos = 0
        @inbounds for j in 1:n
            start_idx = Int(colptr[j])
            end_idx = Int(colptr[j + 1]) - 1
            for idx in start_idx:end_idx
                r = Int(rowval[idx])
                if r >= j
                    pos += 1
                    r_zero = Int64(r - 1)
                    if pattern_same && r0[pos] != r_zero
                        pattern_same = false
                    end
                    r0[pos] = r_zero
                    if need_values
                        vbuf[pos] = Float64(nzval[idx])
                    end
                end
            end
            p64 = Int64(pos)
            if pattern_same && c0[j + 1] != p64
                pattern_same = false
            end
            c0[j + 1] = p64
        end
        return vbuf, pattern_same, false, true
    else
        # effective_uplo === :U -> 2-pass counting transpose of upper triangle (r <= c)
        # into lower triangle (row = c >= r in column r). Scanning c = 1:n yields strictly
        # ascending row indices per column with zero sorting and zero intermediate matrices.
        nnz = nnz_upper
        pattern_same = F.analyzed && F.n == n && F.last_nnz == nnz &&
            length(F.colptr0) >= n + 1 && length(F.rowval0) >= nnz
        if length(F.colptr0) < n + 1
            resize!(F.colptr0, n + 1)
        end
        if length(F.rowval0) < nnz
            resize!(F.rowval0, nnz)
        end
        if need_values && length(F.nzval_buf) < nnz
            resize!(F.nzval_buf, nnz)
        end
        if length(F.work_pos) < n
            resize!(F.work_pos, n)
        end

        c0 = F.colptr0
        r0 = F.rowval0
        vbuf = F.nzval_buf
        wpos = F.work_pos

        @inbounds for j in 1:n
            wpos[j] = 0
        end
        @inbounds for c in 1:n
            start_idx = Int(colptr[c])
            end_idx = Int(colptr[c + 1]) - 1
            for idx in start_idx:end_idx
                r = Int(rowval[idx])
                if r <= c
                    wpos[r] += 1
                end
            end
        end

        if pattern_same && c0[1] != 0
            pattern_same = false
        end
        c0[1] = 0
        acc = Int64(0)
        @inbounds for j in 1:n
            cnt = wpos[j]
            wpos[j] = acc + 1 # 1-based write cursor for column j
            acc += cnt
            if pattern_same && c0[j + 1] != acc
                pattern_same = false
            end
            c0[j + 1] = acc
        end

        @inbounds for c in 1:n
            c_zero = Int64(c - 1)
            start_idx = Int(colptr[c])
            end_idx = Int(colptr[c + 1]) - 1
            for idx in start_idx:end_idx
                r = Int(rowval[idx])
                if r <= c
                    dst = Int(wpos[r])
                    wpos[r] = dst + 1
                    if pattern_same && r0[dst] != c_zero
                        pattern_same = false
                    end
                    r0[dst] = c_zero
                    if need_values
                        vbuf[dst] = Float64(nzval[idx])
                    end
                end
            end
        end
        return vbuf, pattern_same, false, true
    end
end

function _unwrap_matrix(A::Symmetric{Tv, <:SparseMatrixCSC{Tv}}) where {Tv<:Real}
    return parent(A), (A.uplo == 'L' ? :L : :U)
end

function _unwrap_matrix(A::SparseMatrixCSC{Tv}) where {Tv<:Real}
    return A, :A
end

function _fallback_triplets(A::SparseMatrixCSC{Tv}, uplo::Symbol, need_values::Bool) where {Tv<:Real}
    n = size(A, 2)
    rows0 = Int64[]
    cols0 = Int64[]
    vals = Float64[]
    colptr = A.colptr
    rowval = A.rowval
    nzval = A.nzval
    @inbounds for c in 1:n
        for idx in Int(colptr[c]):(Int(colptr[c + 1]) - 1)
            r = Int(rowval[idx])
            keep = if uplo === :L
                r >= c
            elseif uplo === :U
                r <= c
            else
                true
            end
            if keep
                push!(rows0, Int64(r - 1))
                push!(cols0, Int64(c - 1))
                if need_values
                    push!(vals, Float64(nzval[idx]))
                end
            end
        end
    end
    return rows0, cols0, vals
end

# ---------------------------------------------------------------------------
# Symbolic analysis & numeric factorization
# ---------------------------------------------------------------------------

"""
    analyze!(F::NativeHslFactorization, A) -> F

Run symbolic analysis for sparse symmetric matrix `A` (either `Symmetric{<:Real, <:SparseMatrixCSC}`
or `SparseMatrixCSC{<:Real}`).
"""
function analyze!(
    F::NativeHslFactorization,
    A::Union{Symmetric{<:Real, <:SparseMatrixCSC}, SparseMatrixCSC{<:Real}},
)
    h = _require_handle(F, :analyze!)
    M, uplo = _unwrap_matrix(A)
    n = size(M, 1)
    vals_vec, _, zc, ok = _prepare_lower_csc!(F, M, uplo, false)
    if !ok
        rows0, cols0, _ = _fallback_triplets(M, uplo, false)
        code = _c_analyze_triplets(h, n, rows0, cols0)
        _check_status(code, :native_hsl_analyze_triplets)
        F.last_nnz = -1 # force re-analysis check on CSC path
        F.zero_copy_values = false
    else
        code = _c_analyze_csc(h, n, F.colptr0, F.rowval0)
        _check_status(code, :native_hsl_analyze_csc)
        F.last_nnz = Int(F.colptr0[n + 1])
        F.zero_copy_values = zc
    end
    F.n = n
    F.analyzed = true
    F.factored = false
    F.num_analyses += 1
    return F
end

"""
    factorize!(F::NativeHslFactorization, A; check::Bool = true) -> F

Perform numeric `LDLᵀ` factorization of `A` using solver handle `F`.

If `F` has already been analyzed with the exact same lower-triangle sparsity pattern,
symbolic analysis is reused automatically (with zero buffer allocations and zero-copy
values when `A` is lower-triangular `SparseMatrixCSC{Float64}`). If the pattern or
dimension changed, symbolic analysis is re-run automatically before factorization.

When `check = false`, a singular matrix does not throw; inspect `issuccess(F)` and
`inertia(F)` instead.
"""
function factorize!(
    F::NativeHslFactorization,
    A::Union{Symmetric{<:Real, <:SparseMatrixCSC}, SparseMatrixCSC{<:Real}};
    check::Bool = true,
)
    h = _require_handle(F, :factorize!)
    M, uplo = _unwrap_matrix(A)
    n = size(M, 1)
    vals_vec, pattern_same, zc, ok = _prepare_lower_csc!(F, M, uplo, true)

    if !ok
        rows0, cols0, vals = _fallback_triplets(M, uplo, true)
        acode = _c_analyze_triplets(h, n, rows0, cols0)
        _check_status(acode, :native_hsl_analyze_triplets)
        F.n = n
        F.analyzed = true
        F.num_analyses += 1
        F.last_nnz = -1
        F.zero_copy_values = false

        fcode = _c_factor_triplets(h, n, rows0, cols0, vals)
        return _finish_factor!(F, fcode, :native_hsl_factor_triplets, check)
    end

    nnz = Int(F.colptr0[n + 1])
    if !pattern_same
        acode = _c_analyze_csc(h, n, F.colptr0, F.rowval0)
        _check_status(acode, :native_hsl_analyze_csc)
        F.n = n
        F.analyzed = true
        F.num_analyses += 1
        F.last_nnz = nnz
    end

    F.zero_copy_values = zc
    fcode = _c_factor_csc(h, n, F.colptr0, F.rowval0, vals_vec)
    return _finish_factor!(F, fcode, :native_hsl_factor_csc, check)
end

function _finish_factor!(F::NativeHslFactorization, fcode::Int32, op::Symbol, check::Bool)
    if fcode == NATIVE_HSL_OK
        F.factored = true
        F.num_factorizations += 1
        return F
    elseif fcode == NATIVE_HSL_ERR_SINGULAR
        F.factored = false
        F.num_factorizations += 1
        check && _check_status(fcode, op)
        return F
    else
        F.factored = false
        _check_status(fcode, op)
        return F
    end
end

"""
    analyze_csc0!(F::NativeHslFactorization, n::Integer, colptr0::Vector{Int64}, rowval0::Vector{Int64}) -> F

Run symbolic analysis directly on 0-based lower-triangle CSC index arrays with zero copies.
"""
function analyze_csc0!(
    F::NativeHslFactorization,
    n::Integer,
    colptr0::Vector{Int64},
    rowval0::Vector{Int64},
)
    h = _require_handle(F, :analyze_csc0!)
    ni = Int(n)
    length(colptr0) == ni + 1 || throw(DimensionMismatch("colptr0 length $(length(colptr0)) != n + 1 ($(ni + 1))"))
    code = _c_analyze_csc(h, ni, colptr0, rowval0)
    _check_status(code, :native_hsl_analyze_csc)
    F.n = ni
    F.analyzed = true
    F.factored = false
    F.num_analyses += 1
    F.last_nnz = -1 # external pattern not copied into F.colptr0/F.rowval0
    F.zero_copy_values = true
    return F
end

"""
    factorize_csc0!(F::NativeHslFactorization, n::Integer, colptr0::Vector{Int64}, rowval0::Vector{Int64}, nzval::Vector{Float64}; check::Bool = true) -> F

Run numeric `LDLᵀ` factorization directly on 0-based lower-triangle CSC arrays with zero copies
of `colptr0`, `rowval0`, and `nzval`.
"""
function factorize_csc0!(
    F::NativeHslFactorization,
    n::Integer,
    colptr0::Vector{Int64},
    rowval0::Vector{Int64},
    nzval::Vector{Float64};
    check::Bool = true,
)
    h = _require_handle(F, :factorize_csc0!)
    ni = Int(n)
    length(colptr0) == ni + 1 || throw(DimensionMismatch("colptr0 length $(length(colptr0)) != n + 1 ($(ni + 1))"))
    F.zero_copy_values = true
    was_analyzed = F.analyzed && F.n == ni
    fcode = _c_factor_csc(h, ni, colptr0, rowval0, nzval)
    if !was_analyzed && (fcode == NATIVE_HSL_OK || fcode == NATIVE_HSL_ERR_SINGULAR)
        F.n = ni
        F.analyzed = true
        F.num_analyses += 1
    end
    return _finish_factor!(F, fcode, :native_hsl_factor_csc, check)
end

"""
    analyze_triplets!(F::NativeHslFactorization, n::Integer, rows::AbstractVector{<:Integer}, cols::AbstractVector{<:Integer}) -> F

Run symbolic analysis from 1-based Julia symmetric triplets (either triangle, duplicates allowed).
"""
function analyze_triplets!(
    F::NativeHslFactorization,
    n::Integer,
    rows::AbstractVector{<:Integer},
    cols::AbstractVector{<:Integer},
)
    h = _require_handle(F, :analyze_triplets!)
    length(rows) == length(cols) || throw(DimensionMismatch("rows and cols must have equal length"))
    rows0 = Int64[Int64(r) - 1 for r in rows]
    cols0 = Int64[Int64(c) - 1 for c in cols]
    code = _c_analyze_triplets(h, Int(n), rows0, cols0)
    _check_status(code, :native_hsl_analyze_triplets)
    F.n = Int(n)
    F.analyzed = true
    F.factored = false
    F.num_analyses += 1
    F.last_nnz = -1
    F.zero_copy_values = false
    return F
end

"""
    factorize_triplets!(F::NativeHslFactorization, n::Integer, rows, cols, vals; check::Bool = true) -> F

Run numeric `LDLᵀ` factorization from 1-based Julia symmetric triplets (either triangle, duplicates summed).
"""
function factorize_triplets!(
    F::NativeHslFactorization,
    n::Integer,
    rows::AbstractVector{<:Integer},
    cols::AbstractVector{<:Integer},
    vals::AbstractVector{<:Real};
    check::Bool = true,
)
    h = _require_handle(F, :factorize_triplets!)
    (length(rows) == length(cols) == length(vals)) ||
        throw(DimensionMismatch("rows, cols, and vals must have equal length"))
    rows0 = Int64[Int64(r) - 1 for r in rows]
    cols0 = Int64[Int64(c) - 1 for c in cols]
    v64 = vals isa Vector{Float64} ? vals : Float64[Float64(v) for v in vals]
    if !F.analyzed || F.n != Int(n)
        acode = _c_analyze_triplets(h, Int(n), rows0, cols0)
        _check_status(acode, :native_hsl_analyze_triplets)
        F.n = Int(n)
        F.analyzed = true
        F.num_analyses += 1
    end
    F.last_nnz = -1
    F.zero_copy_values = false
    fcode = _c_factor_triplets(h, Int(n), rows0, cols0, v64)
    return _finish_factor!(F, fcode, :native_hsl_factor_triplets, check)
end

# ---------------------------------------------------------------------------
# High-level constructors and LinearAlgebra.ldlt / ldlt! integration
# ---------------------------------------------------------------------------

function NativeHslFactorization(
    A::Union{Symmetric{<:Real, <:SparseMatrixCSC}, SparseMatrixCSC{<:Real}};
    options::Union{Nothing, NativeHslOptions} = nothing,
    check::Bool = true,
    kwargs...,
)
    opts = options === nothing ? NativeHslOptions(; kwargs...) : options
    F = NativeHslFactorization(opts)
    return factorize!(F, A; check = check)
end

"""
    ldlt(S::Symmetric{Float64, SparseMatrixCSC{Float64, Ti}}; check=true, kwargs...) -> NativeHslFactorization

Compute the symmetric indefinite `LDLᵀ` factorization of `S` using `native-hsl`.
Accepts all `NativeHslOptions` keyword arguments (`ordering`, `pivot_strategy`, `scaling`,
`nemin`, `num_threads`, `max_ir_steps`, `pivot_threshold`, `small_pivot_tol`,
`static_reg`, `ir_tol`) or a pre-built `options::NativeHslOptions`.
"""
function LinearAlgebra.ldlt(
    S::Symmetric{Float64, SparseMatrixCSC{Float64, Ti}};
    options::Union{Nothing, NativeHslOptions} = nothing,
    check::Bool = true,
    kwargs...,
) where {Ti<:Integer}
    return NativeHslFactorization(S; options = options, check = check, kwargs...)
end

function LinearAlgebra.ldlt!(
    F::NativeHslFactorization,
    A::Union{Symmetric{<:Real, <:SparseMatrixCSC}, SparseMatrixCSC{<:Real}};
    check::Bool = true,
)
    return factorize!(F, A; check = check)
end

# ---------------------------------------------------------------------------
# Solve interface: ldiv! and \
# ---------------------------------------------------------------------------

function LinearAlgebra.ldiv!(
    x::StridedVector{Float64},
    F::NativeHslFactorization,
    b::StridedVector{Float64},
)
    h = _require_handle(F, :ldiv!)
    F.factored || throw(NativeHslError(NATIVE_HSL_ERR_INVALID_ARGS, :ldiv!, "Factorization has not succeeded; call factorize!(F, A) first"))
    n = F.n
    length(b) == n || throw(DimensionMismatch("RHS length $(length(b)) != matrix dimension $n"))
    length(x) == n || throw(DimensionMismatch("Solution length $(length(x)) != matrix dimension $n"))

    if stride(x, 1) == 1 && stride(b, 1) == 1
        GC.@preserve x b begin
            code = _c_solve(h, n, pointer(b), pointer(x))
            _check_status(code, :native_hsl_solve)
        end
        return x
    end

    b_tmp = Vector{Float64}(b)
    x_tmp = Vector{Float64}(undef, n)
    GC.@preserve b_tmp x_tmp begin
        code = _c_solve(h, n, pointer(b_tmp), pointer(x_tmp))
        _check_status(code, :native_hsl_solve)
    end
    copyto!(x, x_tmp)
    return x
end

function LinearAlgebra.ldiv!(
    x::AbstractVector{Float64},
    F::NativeHslFactorization,
    b::AbstractVector{<:Real},
)
    b_vec = b isa Vector{Float64} ? b : Float64[Float64(v) for v in b]
    if x isa Vector{Float64}
        return ldiv!(x, F, b_vec)
    end
    x_tmp = Vector{Float64}(undef, F.n)
    ldiv!(x_tmp, F, b_vec)
    copyto!(x, x_tmp)
    return x
end

# In-place solve: native_hsl_solve explicitly allows rhs == sol aliasing
LinearAlgebra.ldiv!(F::NativeHslFactorization, b::StridedVector{Float64}) = ldiv!(b, F, b)

function LinearAlgebra.ldiv!(F::NativeHslFactorization, b::AbstractVector{Float64})
    return ldiv!(b, F, b)
end

function LinearAlgebra.ldiv!(
    X::AbstractMatrix{Float64},
    F::NativeHslFactorization,
    B::AbstractMatrix{<:Real},
)
    n = F.n
    size(B, 1) == n || throw(DimensionMismatch("RHS has $(size(B, 1)) rows, expected $n"))
    size(X) == size(B) || throw(DimensionMismatch("Output size $(size(X)) != RHS size $(size(B))"))
    nrhs = size(B, 2)
    if X isa StridedMatrix{Float64} && B isa StridedMatrix{Float64} &&
       stride(X, 1) == 1 && stride(B, 1) == 1
        for k in 1:nrhs
            ldiv!(view(X, :, k), F, view(B, :, k))
        end
    else
        col_b = Vector{Float64}(undef, n)
        col_x = Vector{Float64}(undef, n)
        for k in 1:nrhs
            copyto!(col_b, view(B, :, k))
            ldiv!(col_x, F, col_b)
            copyto!(view(X, :, k), col_x)
        end
    end
    return X
end

LinearAlgebra.ldiv!(F::NativeHslFactorization, B::AbstractMatrix{Float64}) = ldiv!(B, F, B)

function Base.:\(F::NativeHslFactorization, b::AbstractVector{<:Real})
    x = Vector{Float64}(undef, F.n)
    return ldiv!(x, F, b)
end

function Base.:\(F::NativeHslFactorization, B::AbstractMatrix{<:Real})
    X = Matrix{Float64}(undef, F.n, size(B, 2))
    return ldiv!(X, F, B)
end

# ---------------------------------------------------------------------------
# Diagnostics, inertia, and Factorization trait methods
# ---------------------------------------------------------------------------

"""
    stats(F::NativeHslFactorization) -> NativeHslStats

Return the latest symbolic, numeric, and solve statistics from `native-hsl`.
"""
function stats(F::NativeHslFactorization)::NativeHslStats
    h = _require_handle(F, :stats)
    return _c_get_stats(h)
end

"""
    inertia(F::NativeHslFactorization) -> Tuple{Int, Int, Int}

Return the Sylvester inertia `(pos, neg, zero)` of the factorized symmetric matrix:
the counts of positive, negative, and zero eigenvalues of `D` in `P A Pᵀ = L D Lᵀ`.
"""
function LinearAlgebra.inertia(F::NativeHslFactorization)::Tuple{Int, Int, Int}
    s = stats(F)
    return (Int(s.inertia_pos), Int(s.inertia_neg), Int(s.inertia_zero))
end

Base.size(F::NativeHslFactorization) = (F.n, F.n)
function Base.size(F::NativeHslFactorization, dim::Integer)
    dim < 1 && throw(BoundsError("Dimension index must be >= 1, got $dim"))
    return dim <= 2 ? F.n : 1
end
Base.eltype(::Type{NativeHslFactorization}) = Float64
LinearAlgebra.adjoint(F::NativeHslFactorization) = F
LinearAlgebra.transpose(F::NativeHslFactorization) = F

function LinearAlgebra.issuccess(F::NativeHslFactorization)::Bool
    isopen(F) || return false
    F.factored || return false
    _, _, z = inertia(F)
    return z == 0
end

function Base.show(io::IO, F::NativeHslFactorization)
    if !isopen(F)
        print(io, "NativeHslFactorization(closed)")
        return
    end
    st = F.analyzed ? stats(F) : _zero_stats()
    print(
        io,
        "NativeHslFactorization(n=", F.n,
        ", factored=", F.factored,
        ", nnz_l=", st.nnz_l,
        ", inertia=(", st.inertia_pos, ", ", st.inertia_neg, ", ", st.inertia_zero, "))",
    )
end

function Base.show(io::IO, ::MIME"text/plain", F::NativeHslFactorization)
    if !isopen(F)
        println(io, "NativeHslFactorization (closed)")
        return
    end
    st = F.analyzed ? stats(F) : _zero_stats()
    println(io, "NativeHslFactorization{Float64} of size $(F.n)x$(F.n):")
    println(io, "  status        : ", F.factored ? "factored" : (F.analyzed ? "analyzed" : "uninitialized"))
    println(io, "  nnz(A) / L    : ", st.nnz_a, " / ", st.nnz_l)
    println(io, "  inertia       : (+", st.inertia_pos, ", -", st.inertia_neg, ", 0:", st.inertia_zero, ")")
    println(io, "  2x2 / delayed : ", st.num_2x2_pivots, " / ", st.num_delayed_pivots)
    print(io, "  zero-copy val : ", F.zero_copy_values)
end

end # module NativeHSL

"""
    MadNLPNativeHSL

Zero-overhead native `MadNLP.AbstractLinearSolver` plugin calling `native_hsl.dll`
directly via Julia `ccall` with cached function pointers, zero-copy live `csc.nzval`
factorization, and zero-allocation in-place triangular solves.
"""
module MadNLPNativeHSL

using Libdl
using SparseArrays
using MadNLP
import MadNLP.MadCore

export NativeHslSolver, NativeHslOptions, CNativeHslOptions, CNativeHslStats
export set_library_path!, get_library_path, last_stats

# ---------------------------------------------------------------------------
# C ABI status codes and enum constants (must match src/ffi/c_api.rs)
# ---------------------------------------------------------------------------

const NATIVE_HSL_OK               = Int32(0)
const NATIVE_HSL_ERR_INVALID_ARGS = Int32(-1)
const NATIVE_HSL_ERR_SINGULAR     = Int32(-2)
const NATIVE_HSL_ERR_NUMERIC      = Int32(-3)
const NATIVE_HSL_ERR_PANIC        = Int32(-99)

const NATIVE_HSL_ORDERING_AUTO    = Int32(0)
const NATIVE_HSL_ORDERING_AMD     = Int32(1)
const NATIVE_HSL_ORDERING_ND      = Int32(2)
const NATIVE_HSL_ORDERING_NATURAL = Int32(3)

const NATIVE_HSL_PIVOT_APTP       = Int32(0)
const NATIVE_HSL_PIVOT_BK         = Int32(1)
const NATIVE_HSL_PIVOT_ROOK       = Int32(2)

# ---------------------------------------------------------------------------
# C ABI structs (exact byte-for-byte layout with #[repr(C)] in c_api.rs)
# ---------------------------------------------------------------------------

struct CNativeHslOptions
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

struct CNativeHslStats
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

CNativeHslStats() = CNativeHslStats(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0, 0.0)

@assert sizeof(CNativeHslOptions) == 56 "CNativeHslOptions ABI size mismatch (expected 56 bytes)"
@assert sizeof(CNativeHslStats) == 128  "CNativeHslStats ABI size mismatch (expected 128 bytes)"

# ---------------------------------------------------------------------------
# Dynamic library loading and cached function pointers (zero dlsym per call)
# ---------------------------------------------------------------------------

const _DEFAULT_DLL_PATH = normpath(
    joinpath(@__DIR__, "..", "target", "release",
             Sys.iswindows() ? "native_hsl.dll" :
             Sys.isapple()   ? "libnative_hsl.dylib" : "libnative_hsl.so"),
)

const _LIB_PATH           = Ref{String}(get(ENV, "NATIVE_HSL_LIB", _DEFAULT_DLL_PATH))
const _LIB_HANDLE         = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_DEFAULT_OPTIONS = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_CREATE          = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_ANALYZE_CSC     = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_FACTOR_CSC      = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_REFACTOR_VALUES = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_SOLVE           = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_GET_STATS       = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_DESTROY         = Ref{Ptr{Cvoid}}(C_NULL)

get_library_path() = _LIB_PATH[]

function set_library_path!(path::AbstractString)
    p = abspath(String(path))
    if _LIB_HANDLE[] != C_NULL && p != _LIB_PATH[]
        Libdl.dlclose(_LIB_HANDLE[])
        _LIB_HANDLE[] = C_NULL
    end
    _LIB_PATH[] = p
    return _ensure_lib_loaded!()
end

function _ensure_lib_loaded!()
    if _LIB_HANDLE[] != C_NULL
        return _LIB_HANDLE[]
    end
    path = _LIB_PATH[]
    isfile(path) || error("native_hsl shared library not found at: $path (set ENV[\"NATIVE_HSL_LIB\"] or call set_library_path!)")
    h = Libdl.dlopen(path, Libdl.RTLD_LAZY | Libdl.RTLD_LOCAL)
    _LIB_HANDLE[]         = h
    _FN_DEFAULT_OPTIONS[] = Libdl.dlsym(h, :native_hsl_default_options)
    _FN_CREATE[]          = Libdl.dlsym(h, :native_hsl_create)
    _FN_ANALYZE_CSC[]     = Libdl.dlsym(h, :native_hsl_analyze_csc)
    _FN_FACTOR_CSC[]      = Libdl.dlsym(h, :native_hsl_factor_csc)
    _FN_REFACTOR_VALUES[] = Libdl.dlsym(h, :native_hsl_refactor_values)
    _FN_SOLVE[]           = Libdl.dlsym(h, :native_hsl_solve)
    _FN_GET_STATS[]       = Libdl.dlsym(h, :native_hsl_get_stats)
    _FN_DESTROY[]         = Libdl.dlsym(h, :native_hsl_destroy)
    return h
end

@inline function _c_default_options()
    _ensure_lib_loaded!()
    out = Ref{CNativeHslOptions}()
    rc = ccall(_FN_DEFAULT_OPTIONS[], Int32, (Ptr{CNativeHslOptions},), out)
    rc == NATIVE_HSL_OK || error("native_hsl_default_options failed with code $rc")
    return out[]
end

@inline function _c_create(opts::Ref{CNativeHslOptions})
    _ensure_lib_loaded!()
    out_handle = Ref{Ptr{Cvoid}}(C_NULL)
    rc = ccall(_FN_CREATE[], Int32, (Ptr{CNativeHslOptions}, Ptr{Ptr{Cvoid}}), opts, out_handle)
    return rc, out_handle[]
end

@inline function _c_analyze_csc(handle::Ptr{Cvoid}, n::Int64, col_ptr0::Vector{Int64}, row_idx0::Vector{Int64})
    return ccall(
        _FN_ANALYZE_CSC[],
        Int32,
        (Ptr{Cvoid}, Int64, Ptr{Int64}, Ptr{Int64}),
        handle, n, col_ptr0, row_idx0,
    )
end

@inline function _c_factor_csc(
    handle::Ptr{Cvoid},
    n::Int64,
    col_ptr0::Vector{Int64},
    row_idx0::Vector{Int64},
    values::Vector{Float64},
)
    return ccall(
        _FN_FACTOR_CSC[],
        Int32,
        (Ptr{Cvoid}, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Float64}),
        handle, n, col_ptr0, row_idx0, values,
    )
end

@inline function _c_refactor_values(
    handle::Ptr{Cvoid},
    nnz::Int64,
    values::Vector{Float64},
)
    return ccall(
        _FN_REFACTOR_VALUES[],
        Int32,
        (Ptr{Cvoid}, Int64, Ptr{Float64}),
        handle, nnz, values,
    )
end

@inline function _c_solve_ptr(handle::Ptr{Cvoid}, n::Int64, rhs_ptr::Ptr{Float64}, sol_ptr::Ptr{Float64})
    return ccall(
        _FN_SOLVE[],
        Int32,
        (Ptr{Cvoid}, Int64, Ptr{Float64}, Ptr{Float64}),
        handle, n, rhs_ptr, sol_ptr,
    )
end

@inline function _c_get_stats(handle::Ptr{Cvoid}, out_stats::Ref{CNativeHslStats})
    return ccall(
        _FN_GET_STATS[],
        Int32,
        (Ptr{Cvoid}, Ptr{CNativeHslStats}),
        handle, out_stats,
    )
end

@inline function _c_destroy(handle::Ptr{Cvoid})
    handle == C_NULL && return NATIVE_HSL_OK
    return ccall(_FN_DESTROY[], Int32, (Ptr{Cvoid},), handle)
end

# ---------------------------------------------------------------------------
# MadNLP Options
# ---------------------------------------------------------------------------

"""
    NativeHslOptions <: MadCore.AbstractOptions

Configuration options for [`NativeHslSolver`](@ref) inside `MadNLP`.
Every field can be passed directly as a keyword argument to `MadNLP.madnlp(...)`
or `MadNLP.MadNLPSolver(...)`.
"""
Base.@kwdef mutable struct NativeHslOptions <: MadCore.AbstractOptions
    native_hsl_ordering::Int = 0           # 0=Auto, 1=AMD, 2=ND, 3=Natural
    native_hsl_pivot_strategy::Int = 0     # 0=APTP, 1=BunchKaufman, 2=Rook
    native_hsl_scaling::Bool = false       # False by default for IPM (MadNLP scales KKT; matches MA27)
    native_hsl_nemin::Int = 32             # Supernode amalgamation threshold (>= 1)
    native_hsl_num_threads::Int = 0        # 0=auto cores, 1=single-thread, N=N threads
    native_hsl_max_ir_steps::Int = 0       # 0 defers IR to MadNLP's outer Richardson/Krylov loop
    native_hsl_pivtol::Float64 = 1e-4      # Threshold pivoting parameter u in (0, 0.5]
    native_hsl_pivtolmax::Float64 = 0.1    # Upper cap for improve!()
    native_hsl_small_pivot_tol::Float64 = 1e-15
    native_hsl_static_reg::Float64 = 0.0
    native_hsl_ir_tol::Float64 = 1e-12
end

@inline function _to_c_options(opt::NativeHslOptions, pivtol::Float64)
    return CNativeHslOptions(
        Int32(opt.native_hsl_ordering),
        Int32(opt.native_hsl_pivot_strategy),
        Int32(opt.native_hsl_scaling ? 1 : 0),
        Int32(opt.native_hsl_nemin),
        Int32(opt.native_hsl_num_threads),
        Int32(opt.native_hsl_max_ir_steps),
        Float64(pivtol),
        Float64(opt.native_hsl_small_pivot_tol),
        Float64(opt.native_hsl_static_reg),
        Float64(opt.native_hsl_ir_tol),
    )
end

# ---------------------------------------------------------------------------
# Canonical 0-based lower-triangle CSC extractor (zero-copy fast path)
# ---------------------------------------------------------------------------

"""
Check if `csc` is already canonical lower-triangle (`row >= col`, strictly
ascending row indices per column). When true (always the case for MadNLP's
`SparseKKTSystem` / `SparseCondensedKKTSystem`), returns `(col_ptr0, row_idx0, nothing)`
so `factorize!` reads `csc.nzval` directly with zero allocations and zero copies.
"""
function _prepare_lower_csc_structure(csc::SparseMatrixCSC{Float64, INT}) where {INT}
    n = csc.n
    csc.m == n || throw(DimensionMismatch("NativeHslSolver requires a square matrix, got $(csc.m)x$(csc.n)"))
    cp = csc.colptr
    rv = csc.rowval
    nnz_in = Int(cp[n + 1] - 1)

    col_ptr0 = Vector{Int64}(undef, n + 1)
    row_idx0 = Vector{Int64}(undef, nnz_in)
    is_canonical = true

    @inbounds for j in 1:n
        s = Int(cp[j])
        e = Int(cp[j + 1]) - 1
        col_ptr0[j] = Int64(s - 1)
        prev_r = Int64(-1)
        j0 = Int64(j - 1)
        for k in s:e
            r0 = Int64(rv[k] - 1)
            if r0 < j0 || r0 <= prev_r
                is_canonical = false
                break
            end
            row_idx0[k] = r0
            prev_r = r0
        end
        is_canonical || break
    end
    @inbounds col_ptr0[n + 1] = Int64(nnz_in)

    if is_canonical
        return col_ptr0, row_idx0, nothing
    end

    # Fallback: extract lower triangle (folding any upper-only or unsorted entries
    # via explicit gather map) so standalone tests with arbitrary symmetric CSC work.
    counts = zeros(Int, n)
    @inbounds for j in 1:n
        for k in Int(cp[j]):(Int(cp[j + 1]) - 1)
            r = Int(rv[k])
            if r >= j
                counts[j] += 1
            end
        end
    end
    col_ptr0_fb = Vector{Int64}(undef, n + 1)
    col_ptr0_fb[1] = 0
    @inbounds for j in 1:n
        col_ptr0_fb[j + 1] = col_ptr0_fb[j] + Int64(counts[j])
    end
    nnz_lo = Int(col_ptr0_fb[n + 1])
    row_idx0_fb = Vector{Int64}(undef, nnz_lo)
    perm_vals = Vector{Int}(undef, nnz_lo)
    tmp_rows = Int[]
    tmp_pos = Int[]
    @inbounds for j in 1:n
        empty!(tmp_rows)
        empty!(tmp_pos)
        for k in Int(cp[j]):(Int(cp[j + 1]) - 1)
            r = Int(rv[k])
            if r >= j
                push!(tmp_rows, r)
                push!(tmp_pos, k)
            end
        end
        p = sortperm(tmp_rows)
        base = Int(col_ptr0_fb[j])
        for (idx, pi) in enumerate(p)
            row_idx0_fb[base + idx] = Int64(tmp_rows[pi] - 1)
            perm_vals[base + idx] = tmp_pos[pi]
        end
    end
    return col_ptr0_fb, row_idx0_fb, perm_vals
end

# ---------------------------------------------------------------------------
# NativeHslSolver <: MadCore.AbstractLinearSolver{Float64}
# ---------------------------------------------------------------------------

mutable struct NativeHslSolver{T, INT} <: MadCore.AbstractLinearSolver{T}
    csc::SparseMatrixCSC{T, INT}
    n::Int64
    col_ptr0::Vector{Int64}
    row_idx0::Vector{Int64}
    perm_vals::Union{Nothing, Vector{Int}}
    val_buf::Vector{Float64}
    handle::Ptr{Cvoid}
    analyzed::Bool
    factored::Bool
    is_singular::Bool
    current_pivtol::Float64
    stats::Base.RefValue{CNativeHslStats}
    opt::NativeHslOptions
    logger::MadCore.MadNLPLogger
end

function Base.close(M::NativeHslSolver)
    h = M.handle
    if h != C_NULL
        M.handle = C_NULL
        M.analyzed = false
        M.factored = false
        _c_destroy(h)
    end
    return nothing
end

function NativeHslSolver(
    csc::SparseMatrixCSC{Float64, INT};
    opt::NativeHslOptions = NativeHslOptions(),
    logger::MadCore.MadNLPLogger = MadCore.MadNLPLogger(),
) where {INT}
    _ensure_lib_loaded!()
    col_ptr0, row_idx0, perm_vals = _prepare_lower_csc_structure(csc)
    val_buf = perm_vals === nothing ? Float64[] : Vector{Float64}(undef, length(perm_vals))

    pivtol = clamp(opt.native_hsl_pivtol, 1e-15, 0.5)
    c_opts = Ref(_to_c_options(opt, pivtol))
    rc, handle = _c_create(c_opts)
    (rc == NATIVE_HSL_OK && handle != C_NULL) || throw(MadCore.SymbolicException())

    M = NativeHslSolver{Float64, INT}(
        csc,
        Int64(csc.n),
        col_ptr0,
        row_idx0,
        perm_vals,
        val_buf,
        handle,
        false,
        false,
        false,
        pivtol,
        Ref(CNativeHslStats()),
        opt,
        logger,
    )
    finalizer(close, M)
    return M
end

"""
    last_stats(M::NativeHslSolver) -> CNativeHslStats

Return the latest cached C statistics struct from `native-hsl`.
"""
last_stats(M::NativeHslSolver) = M.stats[]

# ---------------------------------------------------------------------------
# MadCore / MadNLP AbstractLinearSolver interface
# ---------------------------------------------------------------------------

MadCore.create_linear_solver(
    ::Type{NativeHslSolver},
    A::SparseMatrixCSC{Float64, INT};
    opt::NativeHslOptions = NativeHslOptions(),
    logger::MadCore.MadNLPLogger = MadCore.MadNLPLogger(),
) where {INT} = NativeHslSolver(A; opt = opt, logger = logger)

MadCore.create_linear_solver(
    ::Type{NativeHslSolver{Float64}},
    A::SparseMatrixCSC{Float64, INT};
    opt::NativeHslOptions = NativeHslOptions(),
    logger::MadCore.MadNLPLogger = MadCore.MadNLPLogger(),
) where {INT} = NativeHslSolver(A; opt = opt, logger = logger)

MadCore.create_linear_solver(
    ::Type{NativeHslSolver{Float64, INT}},
    A::SparseMatrixCSC{Float64, INT};
    opt::NativeHslOptions = NativeHslOptions(),
    logger::MadCore.MadNLPLogger = MadCore.MadNLPLogger(),
) where {INT} = NativeHslSolver(A; opt = opt, logger = logger)

MadCore.default_options(::Type{<:NativeHslSolver}) = NativeHslOptions()
MadCore.input_type(::Type{<:NativeHslSolver}) = :csc
MadCore.is_supported(::Type{<:NativeHslSolver}, ::Type{Float64}) = true
MadCore.is_supported(::Type{<:NativeHslSolver}, ::Type{T}) where {T <: AbstractFloat} = false

function MadCore.analyze!(M::NativeHslSolver)
    M.analyzed && return false
    M.handle == C_NULL && throw(MadCore.SymbolicException())
    rc = _c_analyze_csc(M.handle, M.n, M.col_ptr0, M.row_idx0)
    rc == NATIVE_HSL_OK || throw(MadCore.SymbolicException())
    _c_get_stats(M.handle, M.stats)
    M.analyzed = true
    return true
end

function MadCore.factorize!(M::NativeHslSolver{Float64})
    M.analyzed || MadCore.analyze!(M)
    vals = if M.perm_vals === nothing
        M.csc.nzval
    else
        nzv = M.csc.nzval
        pv = M.perm_vals::Vector{Int}
        vb = M.val_buf
        @inbounds @simd for k in eachindex(pv)
            vb[k] = nzv[pv[k]]
        end
        vb
    end

    rc = _c_refactor_values(M.handle, Int64(length(vals)), vals)
    _c_get_stats(M.handle, M.stats)

    if rc == NATIVE_HSL_OK
        M.factored = true
        M.is_singular = false
        return M
    elseif rc == NATIVE_HSL_ERR_SINGULAR
        # Do NOT throw: MadNLP inspects inertia(M) and applies primal-dual regularization.
        M.factored = true
        M.is_singular = true
        return M
    else
        M.factored = false
        M.is_singular = true
        throw(MadCore.FactorizationException())
    end
end

MadCore.is_factorized(M::NativeHslSolver) = M.factored && !M.is_singular

# Zero-allocation in-place solve for contiguous Vector{Float64} (standard MadNLP hot path)
function MadCore.solve_linear_system!(M::NativeHslSolver{Float64}, rhs::Vector{Float64})
    M.is_singular && return rhs
    M.factored || throw(MadCore.SolveException())
    rc = GC.@preserve rhs _c_solve_ptr(M.handle, M.n, pointer(rhs), pointer(rhs))
    rc == NATIVE_HSL_OK || throw(MadCore.SolveException())
    return rhs
end

# Zero-allocation fast path for contiguous StridedVector{Float64} views (e.g. CondensedKKT)
function MadCore.solve_linear_system!(M::NativeHslSolver{Float64}, rhs::AbstractVector{Float64})
    M.is_singular && return rhs
    M.factored || throw(MadCore.SolveException())
    if rhs isa StridedVector{Float64} && stride(rhs, 1) == 1
        rc = GC.@preserve rhs _c_solve_ptr(M.handle, M.n, pointer(rhs), pointer(rhs))
        rc == NATIVE_HSL_OK || throw(MadCore.SolveException())
        return rhs
    end
    buf = Vector{Float64}(rhs)
    rc = GC.@preserve buf _c_solve_ptr(M.handle, M.n, pointer(buf), pointer(buf))
    rc == NATIVE_HSL_OK || throw(MadCore.SolveException())
    copyto!(rhs, buf)
    return rhs
end

MadCore.is_inertia(::NativeHslSolver) = true

function MadCore.inertia(M::NativeHslSolver)
    st = M.stats[]
    n_pos  = Int(st.inertia_pos)
    n_zero = Int(st.inertia_zero)
    n_neg  = Int(st.inertia_neg)
    if M.is_singular && n_zero == 0
        n_zero = max(1, Int(M.n) - n_pos - n_neg)
    end
    # MadNLP / MadCore convention: (num_pos, num_zero, num_neg)
    return (n_pos, n_zero, n_neg)
end

function MadCore.improve!(M::NativeHslSolver)
    max_piv = min(0.5, M.opt.native_hsl_pivtolmax)
    if M.current_pivtol >= max_piv
        MadCore.@debug(M.logger, "native-hsl improve! failed: pivtol already at max ($(M.current_pivtol))")
        return false
    end
    new_piv = min(max_piv, max(M.current_pivtol * 10.0, M.current_pivtol^0.75))
    c_opts = Ref(_to_c_options(M.opt, new_piv))
    rc, new_handle = _c_create(c_opts)
    (rc == NATIVE_HSL_OK && new_handle != C_NULL) || return false

    rc_sym = _c_analyze_csc(new_handle, M.n, M.col_ptr0, M.row_idx0)
    if rc_sym != NATIVE_HSL_OK
        _c_destroy(new_handle)
        return false
    end

    was_factored = M.factored
    old_handle = M.handle
    M.handle = new_handle
    M.current_pivtol = new_piv
    M.analyzed = true
    M.factored = false
    M.is_singular = false
    _c_destroy(old_handle)
    if was_factored
        MadCore.factorize!(M)
    end
    MadCore.@debug(M.logger, "native-hsl improved quality: pivtol = $(M.current_pivtol)")
    return true
end

function MadCore.introduce(M::NativeHslSolver)
    version_fn = Libdl.dlsym(_ensure_lib_loaded!(), :native_hsl_version_string)
    version = unsafe_string(ccall(version_fn, Cstring, ()))
    return "native-hsl v$version (t=$(M.opt.native_hsl_num_threads), u=$(M.current_pivtol))"
end

end # module MadNLPNativeHSL

#!/usr/bin/env julia
#=
Julia sparse symmetric indefinite direct solver baselines for `native-hsl`.

Supported solvers (requires a Julia project providing the corresponding packages):
  - `cudss`           : NVIDIA cuDSS (CUDSS.jl + CUDA.jl, symmetric indefinite LDL^T)
  - `pardiso_mkl`     : Intel MKL Pardiso (Pardiso.jl, REAL_SYM_INDEF with Bunch-Kaufman pivoting)
  - `mumps`           : MUMPS sequential (via MadNLP + MUMPS_seq_jll, symmetric indefinite LDL^T)
  - `suitesparse_ldl` : SuiteSparse CHOLMOD LDL^T (stdlib SuiteSparse; SPD / quasi-definite only)

Invocation (single matrix or multiple matrices in one Julia session to amortize JIT):
    julia --startup-file=no --compiled-modules=existing \
          --project="$JULIA_PROJECT" \
          benches/julia_baselines.jl [--solvers cudss,pardiso_mkl,mumps,suitesparse_ldl] \
                                     [--threads 1] [--output out.json] <mat1.mtx> [<mat2.mtx> ...]

All solvers solve the exact deterministic system b = A * x_true where
    x_true[i] = sin(0.1 * (i - 1) + 1.0)   (1-based Julia, matching 0-based sin(0.1 * i + 1.0))
and report the external float64 normwise backward error:
    ||A*x - b||_inf / (||A||_inf * ||x||_inf + ||b||_inf).
=#

using LinearAlgebra
using SparseArrays
using SuiteSparse
using Printf

BLAS.set_num_threads(1)

const HAS_CUDA = Ref(false)
const HAS_CUDSS = Ref(false)
const HAS_PARDISO = Ref(false)
const HAS_MADNLP = Ref(false)

try
    @eval using CUDA
    HAS_CUDA[] = CUDA.functional()
catch
    HAS_CUDA[] = false
end

if HAS_CUDA[]
    try
        @eval using CUDSS
        HAS_CUDSS[] = true
    catch
        HAS_CUDSS[] = false
    end
end

try
    @eval using Pardiso
    HAS_PARDISO[] = true
catch
    HAS_PARDISO[] = false
end

try
    @eval using MadNLP
    HAS_MADNLP[] = true
catch
    HAS_MADNLP[] = false
end

# ---------------------------------------------------------------------------
# Minimal self-contained JSON serializer (avoids adding JSON.jl to Project.toml)
# ---------------------------------------------------------------------------

function _json_escape(s::AbstractString)
    io = IOBuffer()
    print(io, '"')
    for c in s
        if c == '"'
            print(io, "\\\"")
        elseif c == '\\'
            print(io, "\\\\")
        elseif c == '\n'
            print(io, "\\n")
        elseif c == '\r'
            print(io, "\\r")
        elseif c == '\t'
            print(io, "\\t")
        elseif UInt32(c) < 0x20
            @printf(io, "\\u%04x", UInt32(c))
        else
            print(io, c)
        end
    end
    print(io, '"')
    return String(take!(io))
end

function to_json(v)
    if v === nothing
        return "null"
    elseif v isa Bool
        return v ? "true" : "false"
    elseif v isa Integer
        return string(v)
    elseif v isa AbstractFloat
        if isnan(v) || isinf(v)
            return "null"
        end
        return repr(Float64(v))
    elseif v isa AbstractString
        return _json_escape(v)
    elseif v isa AbstractVector || v isa Tuple
        return "[" * join((to_json(x) for x in v), ", ") * "]"
    elseif v isa AbstractDict
        parts = String[]
        for (k, val) in v
            push!(parts, _json_escape(string(k)) * ": " * to_json(val))
        end
        return "{" * join(parts, ", ") * "}"
    else
        return _json_escape(string(v))
    end
end

# ---------------------------------------------------------------------------
# Pure-Julia Matrix Market (.mtx) coordinate real symmetric/general loader
# ---------------------------------------------------------------------------

function load_mtx_symmetric(path::AbstractString)
    open(path, "r") do io
        header = readline(io)
        tokens = split(lowercase(strip(header)))
        length(tokens) >= 5 || error("Invalid Matrix Market banner: $header")
        tokens[1] == "%%matrixmarket" || error("Not a Matrix Market file: $path")
        tokens[2] == "matrix" || error("Unsupported object: $(tokens[2])")
        tokens[3] == "coordinate" || error("Only coordinate format supported, got $(tokens[3])")
        field = tokens[4]
        symmetry = tokens[5]
        (field == "real" || field == "integer") || error("Unsupported field '$field' in $path")
        (symmetry == "symmetric" || symmetry == "general") || error("Unsupported symmetry '$symmetry' in $path")

        # Skip comment lines
        dim_line = ""
        while !eof(io)
            line = strip(readline(io))
            if !isempty(line) && !startswith(line, "%")
                dim_line = line
                break
            end
        end
        dims = split(dim_line)
        nrows = parse(Int, dims[1])
        ncols = parse(Int, dims[2])
        nnz_in = parse(Int, dims[3])
        nrows == ncols || error("Expected square matrix, got $(nrows)x$(ncols) in $path")
        n = nrows

        I_low = Vector{Int32}()
        J_low = Vector{Int32}()
        V_low = Vector{Float64}()
        sizehint!(I_low, nnz_in)
        sizehint!(J_low, nnz_in)
        sizehint!(V_low, nnz_in)

        I_full = Vector{Int}()
        J_full = Vector{Int}()
        V_full = Vector{Float64}()
        sizehint!(I_full, symmetry == "symmetric" ? 2 * nnz_in : nnz_in)
        sizehint!(J_full, symmetry == "symmetric" ? 2 * nnz_in : nnz_in)
        sizehint!(V_full, symmetry == "symmetric" ? 2 * nnz_in : nnz_in)

        for _ in 1:nnz_in
            line = strip(readline(io))
            while isempty(line) || startswith(line, "%")
                line = strip(readline(io))
            end
            parts = split(line)
            r = parse(Int, parts[1])
            c = parse(Int, parts[2])
            v = parse(Float64, parts[3])
            if symmetry == "symmetric"
                rl, cl = r >= c ? (r, c) : (c, r)
                push!(I_low, Int32(rl))
                push!(J_low, Int32(cl))
                push!(V_low, v)
                push!(I_full, r)
                push!(J_full, c)
                push!(V_full, v)
                if r != c
                    push!(I_full, c)
                    push!(J_full, r)
                    push!(V_full, v)
                end
            else
                push!(I_full, r)
                push!(J_full, c)
                push!(V_full, v)
            end
        end

        A_full = sparse(I_full, J_full, V_full, n, n)
        if symmetry == "general"
            # Symmetrize if general input is stored as one triangle or full symmetric
            has_lower = any(i > j for (i, j) in zip(I_full, J_full))
            has_upper = any(i < j for (i, j) in zip(I_full, J_full))
            if has_lower && !has_upper
                A_full = A_full + transpose(tril(A_full, -1))
            elseif has_upper && !has_lower
                A_full = A_full + transpose(triu(A_full, 1))
            else
                A_full = 0.5 * (A_full + transpose(A_full))
            end
            A_low_64 = tril(A_full)
            A_lower = SparseMatrixCSC{Float64, Int32}(
                n, n, Int32.(A_low_64.colptr), Int32.(A_low_64.rowval), copy(A_low_64.nzval)
            )
        else
            A_lower = sparse(I_low, J_low, V_low, Int32(n), Int32(n))
        end

        return A_full, A_lower
    end
end

# ---------------------------------------------------------------------------
# Exact deterministic RHS and external float64 normwise backward error
# ---------------------------------------------------------------------------

function make_deterministic_rhs(A_full::SparseMatrixCSC{Float64, Int})
    n = size(A_full, 1)
    x_true = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        x_true[i] = sin(0.1 * (i - 1) + 1.0)
    end
    b = A_full * x_true
    return x_true, b
end

function sparse_inf_norm(A::SparseMatrixCSC{Float64, Int})
    n = size(A, 1)
    row_sums = zeros(Float64, n)
    rows = rowvals(A)
    vals = nonzeros(A)
    @inbounds for col in 1:size(A, 2)
        for idx in nzrange(A, col)
            row_sums[rows[idx]] += abs(vals[idx])
        end
    end
    return isempty(row_sums) ? 0.0 : maximum(row_sums)
end

function compute_backward_error(
    A_full::SparseMatrixCSC{Float64, Int},
    x::Vector{Float64},
    b::Vector{Float64},
    x_true::Vector{Float64},
    a_inf::Float64,
)
    if !all(isfinite, x)
        return (Inf, Inf)
    end
    r = A_full * x .- b
    r_inf = isempty(r) ? 0.0 : maximum(abs, r)
    x_inf = isempty(x) ? 0.0 : maximum(abs, x)
    b_inf = isempty(b) ? 0.0 : maximum(abs, b)
    denom = a_inf * x_inf + b_inf
    bwd = denom == 0.0 ? (r_inf == 0.0 ? 0.0 : Inf) : r_inf / denom
    xt_inf = isempty(x_true) ? 0.0 : maximum(abs, x_true)
    err_inf = isempty(x) ? 0.0 : maximum(i -> abs(x[i] - x_true[i]), eachindex(x))
    rel_x = xt_inf > 0.0 ? err_inf / xt_inf : (err_inf == 0.0 ? 0.0 : Inf)
    return (bwd, rel_x)
end

# ---------------------------------------------------------------------------
# Solver 1: NVIDIA cuDSS (RTX 3070 symmetric indefinite LDL^T)
# ---------------------------------------------------------------------------

function warmup_cudss()
    if !HAS_CUDSS[]
        return
    end
    try
        A = sparse(Int32[1, 2, 3, 2, 3, 4], Int32[1, 1, 2, 2, 3, 4], Float64[4.0, 1.0, 1.0, 3.0, 2.0, -1.0], Int32(4), Int32(4))
        d_ptr = CUDA.CuVector{Int32}(A.colptr)
        d_row = CUDA.CuVector{Int32}(A.rowval)
        d_val = CUDA.CuVector{Float64}(A.nzval)
        d_b = CUDA.CuVector{Float64}(ones(4))
        d_x = CUDA.zeros(Float64, 4)
        solver = CUDSS.CudssSolver(d_ptr, d_row, d_val, "S", 'U')
        x_m = CUDSS.CudssMatrix(d_x)
        b_m = CUDSS.CudssMatrix(d_b)
        CUDSS.cudss("analysis", solver, x_m, b_m; asynchronous=false)
        CUDSS.cudss("factorization", solver, x_m, b_m; asynchronous=false)
        CUDSS.cudss("solve", solver, x_m, b_m; asynchronous=false)
        CUDA.synchronize()
    catch
        # Ignore warmup error; real solve will report any failure cleanly.
    end
end

function run_cudss(
    A_full::SparseMatrixCSC{Float64, Int},
    A_lower::SparseMatrixCSC{Float64, Int32},
    b::Vector{Float64},
    x_true::Vector{Float64},
    a_inf::Float64,
)
    n = size(A_full, 1)
    if !HAS_CUDSS[]
        return Dict{String, Any}(
            "solver" => "cudss",
            "status" => "unavailable",
            "error" => HAS_CUDA[] ? "CUDSS.jl not available" : "CUDA GPU not functional",
            "n" => n,
            "nnz_full" => nnz(A_full),
            "nnz_lower" => nnz(A_lower),
        )
    end
    try
        # Lower-triangle CSC has identical (ptr, idx, val) arrays to upper-triangle CSR.
        CUDA.synchronize()
        t_h2d0 = time_ns()
        d_colptr = CUDA.CuVector{Int32}(A_lower.colptr)
        d_rowval = CUDA.CuVector{Int32}(A_lower.rowval)
        d_nzval = CUDA.CuVector{Float64}(A_lower.nzval)
        d_b = CUDA.CuVector{Float64}(b)
        d_x = CUDA.zeros(Float64, n)
        CUDA.synchronize()
        h2d_ms = (time_ns() - t_h2d0) / 1e6

        solver = CUDSS.CudssSolver(d_colptr, d_rowval, d_nzval, "S", 'U')
        # Enable symmetric indefinite Bunch-Kaufman pivoting + 2 IR steps for accurate KKT solves.
        CUDSS.cudss_set(solver, "ir_n_steps", 2)
        x_m = CUDSS.CudssMatrix(d_x)
        b_m = CUDSS.CudssMatrix(d_b)

        CUDA.synchronize()
        t0 = time_ns()
        CUDSS.cudss("analysis", solver, x_m, b_m; asynchronous=false)
        CUDA.synchronize()
        symbolic_ms = (time_ns() - t0) / 1e6

        t1 = time_ns()
        CUDSS.cudss("factorization", solver, x_m, b_m; asynchronous=false)
        CUDA.synchronize()
        factor_ms = (time_ns() - t1) / 1e6

        t2 = time_ns()
        CUDSS.cudss("solve", solver, x_m, b_m; asynchronous=false)
        CUDA.synchronize()
        solve_ms = (time_ns() - t2) / 1e6

        info = Int(CUDSS.cudss_get(solver, "info"))
        (n_pos_raw, n_neg_raw) = CUDSS.cudss_get(solver, "inertia")
        n_pos = Int(n_pos_raw)
        n_neg = Int(n_neg_raw)
        n_zero = max(n - n_pos - n_neg, 0)
        nnz_l = Int(CUDSS.cudss_get(solver, "lu_nnz"))

        x = Array(d_x)
        bwd, rel_x = compute_backward_error(A_full, x, b, x_true, a_inf)
        total_ms = symbolic_ms + factor_ms + solve_ms

        return Dict{String, Any}(
            "solver" => "cudss",
            "status" => info == 0 ? "ok" : "factor_error",
            "info" => info,
            "n" => n,
            "nnz_full" => nnz(A_full),
            "nnz_lower" => nnz(A_lower),
            "nnz_l" => nnz_l,
            "h2d_ms" => h2d_ms,
            "symbolic_ms" => symbolic_ms,
            "factor_ms" => factor_ms,
            "solve_ms" => solve_ms,
            "total_ms" => total_ms,
            "inertia" => [n_pos, n_neg, n_zero],
            "backward_error" => bwd,
            "rel_err_x" => rel_x,
        )
    catch e
        return Dict{String, Any}(
            "solver" => "cudss",
            "status" => "error",
            "error" => sprint(showerror, e),
            "n" => n,
            "nnz_full" => nnz(A_full),
            "nnz_lower" => nnz(A_lower),
        )
    finally
        try
            GC.gc()
            CUDA.reclaim()
        catch
        end
    end
end

# ---------------------------------------------------------------------------
# Solver 2: Intel MKL Pardiso (Pardiso.jl, REAL_SYM_INDEF)
# ---------------------------------------------------------------------------

function run_pardiso_mkl(
    A_full::SparseMatrixCSC{Float64, Int},
    A_lower::SparseMatrixCSC{Float64, Int32},
    b::Vector{Float64},
    x_true::Vector{Float64},
    a_inf::Float64;
    num_threads::Int = 1,
)
    n = size(A_full, 1)
    solver_name = num_threads == 1 ? "pardiso_mkl_1t" : "pardiso_mkl_$(num_threads)t"
    if !HAS_PARDISO[]
        return Dict{String, Any}(
            "solver" => solver_name,
            "status" => "unavailable",
            "error" => "Pardiso.jl not available",
            "n" => n,
            "nnz_full" => nnz(A_full),
            "nnz_lower" => nnz(A_lower),
        )
    end
    ps = nothing
    try
        ps = Pardiso.MKLPardisoSolver()
        Pardiso.set_nprocs!(ps, num_threads)
        Pardiso.set_matrixtype!(ps, Pardiso.REAL_SYM_INDEF)
        Pardiso.pardisoinit(ps)
        Pardiso.set_iparm!(ps, 1, 1)   # non-default iparm
        Pardiso.set_iparm!(ps, 2, 2)   # METIS nested dissection
        Pardiso.set_iparm!(ps, 6, 0)   # write solution into x (preserve b)
        Pardiso.set_iparm!(ps, 8, 2)   # max 2 iterative refinement steps
        Pardiso.set_iparm!(ps, 10, 12) # pivot perturbation 1e-12
        Pardiso.set_iparm!(ps, 11, 2)  # scaling
        Pardiso.set_iparm!(ps, 13, 1)  # matching
        Pardiso.set_iparm!(ps, 21, 3)  # Bunch-Kaufman 1x1/2x2 pivoting
        Pardiso.set_iparm!(ps, 24, num_threads > 1 ? 1 : 0)
        Pardiso.set_msglvl!(ps, Pardiso.MESSAGE_LEVEL_OFF)

        x = zeros(Float64, n)
        b_copy = copy(b)

        # Lower-triangle CSC == upper-triangle CSR expected by MKL Pardiso.
        t0 = time_ns()
        Pardiso.set_phase!(ps, Pardiso.ANALYSIS)
        Pardiso.pardiso(ps, x, A_lower, b_copy)
        symbolic_ms = (time_ns() - t0) / 1e6

        t1 = time_ns()
        Pardiso.set_phase!(ps, Pardiso.NUM_FACT)
        Pardiso.pardiso(ps, x, A_lower, b_copy)
        factor_ms = (time_ns() - t1) / 1e6

        t2 = time_ns()
        Pardiso.set_phase!(ps, Pardiso.SOLVE_ITERATIVE_REFINE)
        Pardiso.pardiso(ps, x, A_lower, b_copy)
        solve_ms = (time_ns() - t2) / 1e6

        n_pos = Int(Pardiso.get_iparm(ps, 22))
        n_neg = Int(Pardiso.get_iparm(ps, 23))
        n_zero = max(n - n_pos - n_neg, 0)
        nnz_l = Int(Pardiso.get_iparm(ps, 18))

        Pardiso.set_phase!(ps, Pardiso.RELEASE_ALL)
        Pardiso.pardiso(ps, x, A_lower, b_copy)
        ps = nothing

        bwd, rel_x = compute_backward_error(A_full, x, b, x_true, a_inf)
        total_ms = symbolic_ms + factor_ms + solve_ms
        return Dict{String, Any}(
            "solver" => solver_name,
            "status" => "ok",
            "n" => n,
            "nnz_full" => nnz(A_full),
            "nnz_lower" => nnz(A_lower),
            "nnz_l" => nnz_l,
            "symbolic_ms" => symbolic_ms,
            "factor_ms" => factor_ms,
            "solve_ms" => solve_ms,
            "total_ms" => total_ms,
            "inertia" => [n_pos, n_neg, n_zero],
            "backward_error" => bwd,
            "rel_err_x" => rel_x,
            "threads" => num_threads,
        )
    catch e
        if ps !== nothing
            try
                Pardiso.set_phase!(ps, Pardiso.RELEASE_ALL)
                Pardiso.pardiso(ps, Float64[], A_lower, Float64[])
            catch
            end
        end
        return Dict{String, Any}(
            "solver" => solver_name,
            "status" => "error",
            "error" => sprint(showerror, e),
            "n" => n,
            "nnz_full" => nnz(A_full),
            "nnz_lower" => nnz(A_lower),
        )
    end
end

# ---------------------------------------------------------------------------
# Solver 3: MUMPS sequential (via MadNLP.MadCore MumpsSolver / MUMPS_seq_jll)
# ---------------------------------------------------------------------------

function warmup_mumps()
    if !HAS_MADNLP[]
        return
    end
    try
        A = sparse(Int32[1, 2, 3, 2, 3, 4], Int32[1, 1, 2, 2, 3, 4], Float64[4.0, 1.0, 1.0, 3.0, 2.0, -1.0], Int32(4), Int32(4))
        mc = MadNLP.MadCore
        state_type = mc.solver_type(MadNLP.MumpsSolver)
        M = state_type(A)
        mc.factorize!(M)
        x = ones(4)
        mc.solve_linear_system!(M, x)
    catch
    end
end

function run_mumps(
    A_full::SparseMatrixCSC{Float64, Int},
    A_lower::SparseMatrixCSC{Float64, Int32},
    b::Vector{Float64},
    x_true::Vector{Float64},
    a_inf::Float64,
)
    n = size(A_full, 1)
    if !HAS_MADNLP[]
        return Dict{String, Any}(
            "solver" => "mumps",
            "status" => "unavailable",
            "error" => "MadNLP (MUMPS_seq_jll extension) not available",
            "n" => n,
            "nnz_full" => nnz(A_full),
            "nnz_lower" => nnz(A_lower),
        )
    end
    try
        mc = MadNLP.MadCore
        state_type = mc.solver_type(MadNLP.MumpsSolver)
        t0 = time_ns()
        M = state_type(A_lower)
        symbolic_ms = (time_ns() - t0) / 1e6

        t1 = time_ns()
        mc.factorize!(M)
        factor_ms = (time_ns() - t1) / 1e6

        x = copy(b)
        t2 = time_ns()
        mc.solve_linear_system!(M, x)
        solve_ms = (time_ns() - t2) / 1e6

        # MadCore.inertia returns (pos, zero, neg); normalize to [pos, neg, zero].
        (n_pos, n_zero, n_neg) = mc.inertia(M)
        bwd, rel_x = compute_backward_error(A_full, x, b, x_true, a_inf)
        total_ms = symbolic_ms + factor_ms + solve_ms
        return Dict{String, Any}(
            "solver" => "mumps",
            "status" => mc.is_factorized(M) ? "ok" : "singular",
            "n" => n,
            "nnz_full" => nnz(A_full),
            "nnz_lower" => nnz(A_lower),
            "symbolic_ms" => symbolic_ms,
            "factor_ms" => factor_ms,
            "solve_ms" => solve_ms,
            "total_ms" => total_ms,
            "inertia" => [Int(n_pos), Int(n_neg), Int(n_zero)],
            "backward_error" => bwd,
            "rel_err_x" => rel_x,
        )
    catch e
        return Dict{String, Any}(
            "solver" => "mumps",
            "status" => "error",
            "error" => sprint(showerror, e),
            "n" => n,
            "nnz_full" => nnz(A_full),
            "nnz_lower" => nnz(A_lower),
        )
    end
end

# ---------------------------------------------------------------------------
# Solver 4: SuiteSparse CHOLMOD LDL^T (stdlib; SPD / quasi-definite reference)
# ---------------------------------------------------------------------------

function run_suitesparse_ldl(
    A_full::SparseMatrixCSC{Float64, Int},
    A_lower::SparseMatrixCSC{Float64, Int32},
    b::Vector{Float64},
    x_true::Vector{Float64},
    a_inf::Float64,
)
    n = size(A_full, 1)
    try
        t0 = time_ns()
        F = SuiteSparse.CHOLMOD.ldlt(Symmetric(A_full); check = false)
        fac_total_ms = (time_ns() - t0) / 1e6

        if !issuccess(F)
            return Dict{String, Any}(
                "solver" => "suitesparse_ldl",
                "status" => "failed_indefinite",
                "error" => "CHOLMOD ldlt failed (requires 2x2 pivoting or non-zero diagonal pivots)",
                "n" => n,
                "nnz_full" => nnz(A_full),
                "nnz_lower" => nnz(A_lower),
                "factor_ms" => fac_total_ms,
            )
        end

        t2 = time_ns()
        x = F \ b
        solve_ms = (time_ns() - t2) / 1e6

        d = diag(F)
        n_pos = count(>(0.0), d)
        n_neg = count(<(0.0), d)
        n_zero = n - n_pos - n_neg

        bwd, rel_x = compute_backward_error(A_full, x, b, x_true, a_inf)
        return Dict{String, Any}(
            "solver" => "suitesparse_ldl",
            "status" => "ok",
            "n" => n,
            "nnz_full" => nnz(A_full),
            "nnz_lower" => nnz(A_lower),
            "symbolic_ms" => 0.0,
            "factor_ms" => fac_total_ms,
            "solve_ms" => solve_ms,
            "total_ms" => fac_total_ms + solve_ms,
            "inertia" => [n_pos, n_neg, n_zero],
            "backward_error" => bwd,
            "rel_err_x" => rel_x,
        )
    catch e
        return Dict{String, Any}(
            "solver" => "suitesparse_ldl",
            "status" => "failed_indefinite",
            "error" => sprint(showerror, e),
            "n" => n,
            "nnz_full" => nnz(A_full),
            "nnz_lower" => nnz(A_lower),
        )
    end
end

# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

function parse_cli(args::Vector{String})
    solvers = ["cudss", "mumps", "suitesparse_ldl"]
    threads = 1
    output_path = ""
    info_only = false
    mtx_files = String[]

    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--solvers" && i < length(args)
            solvers = [strip(s) for s in split(args[i + 1], ",") if !isempty(strip(s))]
            i += 2
        elseif a == "--threads" && i < length(args)
            threads = parse(Int, args[i + 1])
            i += 2
        elseif a == "--output" && i < length(args)
            output_path = args[i + 1]
            i += 2
        elseif a == "--info"
            info_only = true
            i += 1
        else
            push!(mtx_files, a)
            i += 1
        end
    end
    return (; solvers, threads, output_path, info_only, mtx_files)
end

function main()
    opts = parse_cli(ARGS)
    if opts.info_only
        info = Dict{String, Any}(
            "julia_version" => string(VERSION),
            "has_cuda" => HAS_CUDA[],
            "has_cudss" => HAS_CUDSS[],
            "has_pardiso" => HAS_PARDISO[],
            "has_madnlp" => HAS_MADNLP[],
            "gpu_name" => HAS_CUDA[] ? CUDA.name(CUDA.device()) : nothing,
        )
        println(to_json(info))
        return
    end

    if isempty(opts.mtx_files)
        println(stderr, "Usage: julia_baselines.jl [--solvers cudss,pardiso_mkl,mumps,suitesparse_ldl] [--threads 1] [--output out.json] <mat1.mtx> ...")
        exit(2)
    end

    if "cudss" in opts.solvers
        warmup_cudss()
    end
    if "mumps" in opts.solvers
        warmup_mumps()
    end

    all_results = Dict{String, Any}[]
    for path in opts.mtx_files
        mat_name = first(splitext(basename(path)))
        A_full, A_lower = load_mtx_symmetric(path)
        x_true, b = make_deterministic_rhs(A_full)
        a_inf = sparse_inf_norm(A_full)

        for s in opts.solvers
            res = if s == "cudss"
                run_cudss(A_full, A_lower, b, x_true, a_inf)
            elseif s == "pardiso_mkl"
                run_pardiso_mkl(A_full, A_lower, b, x_true, a_inf; num_threads = opts.threads)
            elseif s == "mumps"
                run_mumps(A_full, A_lower, b, x_true, a_inf)
            elseif s == "suitesparse_ldl"
                run_suitesparse_ldl(A_full, A_lower, b, x_true, a_inf)
            else
                Dict{String, Any}("solver" => s, "status" => "unknown_solver")
            end
            res["matrix"] = mat_name
            res["file"] = path
            push!(all_results, res)
        end
    end

    payload = length(all_results) == 1 ? to_json(all_results[1]) : to_json(all_results)
    if !isempty(opts.output_path)
        write(opts.output_path, payload * "\n")
    else
        println(payload)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end

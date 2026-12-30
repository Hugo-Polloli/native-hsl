# Run in a Julia environment with MadNLP and ExaModels. Point NATIVE_HSL_LIB
# at the release library. Both adapters need only one solver thread here.
using LinearAlgebra, SparseArrays, Test, TOML
import ExaModels, MadNLP
import MadNLP.MadCore

const ROOT = dirname(@__DIR__)
include(joinpath(ROOT, "adapters", "NativeHSL.jl"))
include(joinpath(ROOT, "adapters", "MadNLPNativeHSL.jl"))

BLAS.set_num_threads(1)
NativeHSL.set_library_path!(ENV["NATIVE_HSL_LIB"])
MadNLPNativeHSL.set_library_path!(ENV["NATIVE_HSL_LIB"])

# A mandatory 2x2 exchange pivot and a positive singleton.
exchange() = sparse([2, 3], [1, 3], [2.0, 3.0], 3, 3)

@testset "Sparse LDL factor and matrix right-hand sides" begin
    a = exchange()
    x = [1.0, -2.0, 3.0]
    f = ldlt(Symmetric(a, :L); num_threads = 1)
    try
        for step in 1:2
            if step == 2
                a.nzval[1] = -1.5
                ldlt!(f, Symmetric(a, :L))
            end
            b = Symmetric(a, :L) * x
            @test f \ b ≈ x
            @test f \ hcat(b, -b) ≈ hcat(x, -x)
            @test NativeHSL.stats(f).num_2x2_pivots == 1
        end
    finally
        close(f)
    end
end

@testset "MadNLP refactorization and inertia" begin
    version = TOML.parsefile(joinpath(ROOT, "Cargo.toml"))["package"]["version"]
    opts = MadNLPNativeHSL.NativeHslOptions(native_hsl_num_threads = 1)
    for T in (Int32, Int64)
        a = SparseMatrixCSC{Float64,T}(exchange())
        solver = MadNLPNativeHSL.NativeHslSolver(a; opt = opts)
        try
            @test occursin("v$version ", MadCore.introduce(solver))
            MadCore.analyze!(solver)
            for _ in 1:3
                a.nzval[1] *= -2
                MadCore.factorize!(solver)
                @test MadCore.inertia(solver) == (2, 0, 1)
                @test MadCore.is_factorized(solver)
                x = [1.0, -2.0, 3.0]
                b = Symmetric(a, :L) * x
                MadCore.solve_linear_system!(solver, b)
                @test b ≈ x
            end
        finally
            close(solver)
        end
    end
end

@testset "Nonlinear equality constraints with a known solution" begin
    n = 10
    core = ExaModels.ExaCore(Float64)
    ExaModels.@add_var(core, x, n; start = fill(0.98, n))
    ExaModels.@add_obj(core, (x[i] - 1)^2 for i in 1:n)
    ExaModels.@add_con(core, x[i]^2 - x[i+1] for i in 1:(n-1))
    result = MadNLP.madnlp(
        ExaModels.ExaModel(core);
        linear_solver = MadNLPNativeHSL.NativeHslSolver,
        native_hsl_num_threads = 1, print_level = MadNLP.ERROR,
        tol = 1e-10, max_iter = 100,
    )
    @test result.status == MadNLP.SOLVE_SUCCEEDED
    @test result.objective < 1e-14
    @test maximum(abs.(result.solution .- 1.0)) < 1e-7
end

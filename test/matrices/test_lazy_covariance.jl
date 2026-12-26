using FunctionalGPs, AbstractGPs, KernelFunctions, LinearAlgebra, SparseArrays, BlockArrays
using Distances: Cityblock, SqEuclidean
using Test

# No FunctionalGPs specializations. Ordinary kernelmatrix would visit every pair.
struct RecordedKernel <: Kernel
    pairs::Vector{Tuple{Float64, Float64}}
end
RecordedKernel() = RecordedKernel(Tuple{Float64, Float64}[])

function (k::RecordedKernel)(x, y)
    push!(k.pairs, (x, y))
    return exp(-abs(x - y))
end

struct MatrixOnlyKernel <: Kernel end
KernelFunctions.kernelmatrix(::MatrixOnlyKernel, X::AbstractVector) = fill(2.0, length(X), length(X))

@testset "Lazy covariance access" begin
    X = [0.1, 0.21, 0.43, 0.51, 0.89]
    Y = [0.24, 0.35, 0.96]
    L, M = EvaluationFunctional(X), EvaluationFunctional(Y)
    k = RecordedKernel()
    W = sparse([0.0 0.5 0.5 0.0 0.0; -1.0 0.0 0.0 0.0 1.0])
    fg = FunctionalGaussian(GP(2.0 * k); x = L, y = M + 0.5M, z = W * L)
    K = cov(fg)
    B = cov(fg, :z, :y)
    @test K isa BlockMatrix
    @test B isa CovarianceMatrix
    @test isempty(k.pairs)

    # Reference built independently on the union of input locations.
    points = [X; Y]
    H = [I(5) zeros(5, 3); zeros(3, 5) 1.5I(3); W zeros(2, 3)]
    D = 2H * exp.(-abs.(points .- points')) * H'
    @test K[10, 9] ≈ D[10, 9]
    @test sort(k.pairs) == sort([(x, y) for x in X[[1, 5]] for y in X[[2, 3]]])
    empty!(k.pairs)
    rows, cols = [2, 1, 2], [3, 2, 2, 1]
    @test B[rows, cols] ≈ D[8 .+ rows, 5 .+ cols]
    @test length(k.pairs) == 2 * 2 * length(rows) * length(cols)
    empty!(k.pairs)
    @test diag(K) ≈ diag(D)
    @test length(k.pairs) == 5 + 4 * 3 + 4 * 2
    empty!(k.pairs)
    @test K[:, 1] ≈ D[:, 1]
    @test length(k.pairs) == 5 + 2 * 3 + 2 * 2
    @test K[[10, 1, 6, 6], [4, 9, 2]] ≈ D[[10, 1, 6, 6], [4, 9, 2]]
    @test diag(K, -1) ≈ diag(D, -1)
    for (A, R) in ((K, D), (B, D[9:10, 6:8]), (cov(fg, :x), D[1:5, 1:5]))
        for op in (identity, transpose, adjoint)
            C, E = op(A), op(R)
            @test C[rows, rows] ≈ E[rows, rows]
            @test diag(C) ≈ diag(E)
            x = collect(1.0:size(C, 2))
            y = fill(NaN, size(C, 1))
            @test mul!(y, C, x) ≈ E * x
            @test mul!(y, C, x, 2.0, -0.5) ≈ 1.5 * (E * x)
            @test Matrix(C) ≈ E
        end
    end

    # Stacked cross-covariance in both orientations, including promotion
    # across blocks and a Float64 mean paired with a Float32 covariance.
    small = EvaluationFunctional(Float32.(X))
    empty!(k.pairs)
    mixed = FunctionalGaussian(GP(k); x = small, y = M)
    @test eltype(cov(mixed)) == Float64
    single = FunctionalGaussian(GP(k); x = small)
    @test eltype(cov(single)) == Float32
    @test cov(single.x) isa CovarianceMatrix
    @test isempty(k.pairs)
    stack = StackedLinearFunctional(L, W * L)
    for arg in (1, 2)
        empty!(k.pairs)
        C = kernelmatrix(stack(k; arg), Y)
        @test isempty(k.pairs)
        ref = [I(5); W] * exp.(-abs.(X .- Y'))
        @test diag(C) ≈ diag(ref)
        @test length(k.pairs) == 3
        @test Matrix(C) ≈ (arg == 1 ? ref : ref')
    end

    for op in (2M, M + M)
        empty!(k.pairs)
        C = op(stack(k))
        @test C isa BlockMatrix
        @test isempty(k.pairs)
        @test diag(C) ≈ 2exp.(-abs.(Y .- X[1:3]))
        @test length(k.pairs) <= 6
    end

    zero_fg = FunctionalGaussian(GP(ZeroKernel()); x = L, y = M)
    @test issparse(cov(zero_fg, :x, :y))
    @test iszero(diag(cov(zero_fg)))
    compact = WendlandKernel(1, 3, 8 // 10)
    @test issparse(L(L(compact)))
    empty!(k.pairs)
    C = L(L(k + compact))
    @test isempty(k.pairs)
    @test C[2, 3] ≈ exp(-abs(X[2] - X[3])) + compact(X[2], X[3])
    @test length(k.pairs) == 1
    @test L(L(MatrixOnlyKernel())) == fill(2.0, 5, 5)
end

@testset "Lazy covariance native point semantics" begin
    X = [[0.1, 0.4], [0.2, 0.81], [0.7, 0.9]]
    Y = [[0.3, 0.21], [0.45, 0.8]]
    for k in (
            RationalQuadraticKernel(), SqExponentialKernel(), MaternKernel(; ν = 1.2),
            Matern52Kernel(; metric = Cityblock()), with_lengthscale(Matern32Kernel(), [0.4, 1.1]),
            with_lengthscale(SqExponentialKernel(), [0.5, 1.2]),
        )
        fg = FunctionalGaussian(GP(k); a = EvaluationFunctional(X), b = EvaluationFunctional(Y))
        @test cov(fg, :a) isa CovarianceMatrix
        @test cov(fg, :a, :b) isa CovarianceMatrix
        @test Matrix(cov(fg, :a, :b)) ≈ [k(x, y) for x in X, y in Y]
        @test Matrix(cov(fg, :a)) ≈ kernelmatrix(k, X)
    end
    k = with_lengthscale(SqExponentialKernel(; metric = SqEuclidean()), 0.5)
    x = [0.0, 0.1, 0.4]
    @test Matrix(kernel_evaluate_evaluate(k, x)) ≈ [k(a, b) for a in x, b in x]
end

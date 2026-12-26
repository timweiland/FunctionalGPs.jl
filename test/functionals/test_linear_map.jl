using FunctionalGPs
using AbstractGPs
using KernelFunctions
using LinearAlgebra
using SparseArrays
using BlockArrays
import Kronecker
import KernelFunctions: ⊗
using Test

# Fails if a mapped matvec materialises or scalar-indexes its base covariance.
struct LinearMapMatvecOnly{T} <: AbstractMatrix{T}
    data::Matrix{T}
end
Base.size(A::LinearMapMatvecOnly) = size(A.data)
Base.getindex(::LinearMapMatvecOnly, ::Int, ::Int) = error("base must stay lazy")
Base.:*(A::LinearMapMatvecOnly, x::AbstractVector) = A.data * x

# A kernel-backed lazy source: construction does no evaluations, every scalar
# read is recorded, native products are counted, and densification is forbidden.
struct LinearMapCountingKernel <: Kernel
    entries::Vector{Tuple{Int, Int}}
    products::Base.RefValue{Int}
end
function (k::LinearMapCountingKernel)(x, y)
    push!(k.entries, (x, y))
    return exp(-0.1 * (x - y)^2)
end
struct LinearMapCountingCovariance <: CovarianceMatrix{Float64}
    k::LinearMapCountingKernel
    X::Vector{Int}
    Y::Vector{Int}
end
Base.size(C::LinearMapCountingCovariance) = (length(C.X), length(C.Y))
Base.getindex(C::LinearMapCountingCovariance, i::Int, j::Int) = C.k(C.X[i], C.Y[j])
Base.Matrix(::LinearMapCountingCovariance) = error("full base materialisation forbidden")
function Base.:*(C::LinearMapCountingCovariance, x::AbstractVector)
    C.k.products[] += 1
    return [sum(C[i, j] * x[j] for j in axes(C, 2)) for i in axes(C, 1)]
end
FunctionalGPs.kernel_evaluate_evaluate(k::LinearMapCountingKernel, X, Y) =
    LinearMapCountingCovariance(k, collect(X), collect(Y))
FunctionalGPs.kernel_evaluate_evaluate(k::LinearMapCountingKernel, X) =
    LinearMapCountingCovariance(k, collect(X), collect(X))

@testset "LinearMapFunctional" begin
    X = [-0.4, 0.1, 0.8]
    Y = [-0.2, 0.6]
    L = EvaluationFunctional(X)
    M = EvaluationFunctional(Y)
    W = [0.25 0.75 0.0; -1.0 0.0 1.0]
    V = [0.4 -0.6]
    k = SqExponentialKernel()
    Kxy = [k(x, y) for x in X, y in Y]
    Kxx = [k(x, y) for x in X, y in X]
    A = LinearMapFunctional(W, L)
    B = V * M

    @testset "Construction and means" begin
        @test output_shape(A) == (2,)
        @test A.W === W
        @test A.linfctl === L
        @test (W * L).W === W
        @test_throws DimensionMismatch LinearMapFunctional(zeros(2, 4), L)
        @test_throws MethodError LinearMapFunctional(complex.(W), L)
        @test_throws ArgumentError A(k; arg = 3)
        @test_throws ArgumentError A(ZeroKernel(); arg = 0)
        @test A(AbstractGPs.ConstMean(2.0)) ≈ W * fill(2.0, 3)
        m = AbstractGPs.CustomMean(x -> 1 + x^2)
        @test A(m) ≈ W * (1 .+ X .^ 2)
        @test A(AbstractGPs.ZeroMean{Float32}()) == zeros(Float32, 2)
        @test (V * A)(m) ≈ V * W * (1 .+ X .^ 2)
        @test output_shape(zeros(0, 3) * L) == (0,)
        @test size((zeros(0, 3) * L)(M(k))) == (0, 2)
        @test (zeros(2, 3) * L)(m) == zeros(2)
    end

    @testset "Covariance and cross-covariance orientations" begin
        for weights in (W, sparse(W), Float32.(W), Diagonal([2.0, -1.0, 0.5]))
            mapped = weights * L
            for arg in (1, 2)
                pv = mapped(k; arg = arg)
                @test randvar_arg(pv) == arg
                @test randproc_arg(pv) == 3 - arg
                @test randvar_batch_size(pv) == output_shape(mapped)
                @test randvar_length(pv) == size(weights, 1)
                expected = arg == 2 ? transpose(Kxy) * transpose(weights) : weights * Kxy
                @test Matrix(M(pv)) ≈ expected
                @test Matrix(kernelmatrix(pv, Y)) ≈ expected
                both = arg == 2 ? V * transpose(Kxy) * transpose(weights) : weights * Kxy * transpose(V)
                @test Matrix(B(pv)) ≈ both
                @test Matrix(mapped(mapped(k; arg = arg))) ≈ weights * Kxx * transpose(weights)
                @test Matrix(mapped(M(k; arg = arg))) ≈ (arg == 2 ? weights * Kxy : transpose(Kxy) * transpose(weights))
            end
        end
        @test Matrix((V * A)((V * A)(k))) ≈ V * W * Kxx * transpose(W) * transpose(V)
        @test Matrix(A(A(2.0 * k))) ≈ 2 * W * Kxx * transpose(W)
        @test Matrix(A(A(k + k))) ≈ 2 * W * Kxx * transpose(W)
        @test Matrix(A(A(FunctionalGPs.LinearlyScaledKernel(k, -2.0)))) ≈ -2 * W * Kxx * transpose(W)
        for arg in (1, 2)
            @test A(A(ZeroKernel(); arg = arg)) == zeros(2, 2)
        end
        @test Matrix((2 * A)(B(k))) ≈ 2 * W * Kxy * transpose(V)
        @test Matrix((A + A)(B(k))) ≈ 2 * W * Kxy * transpose(V)
        @test Matrix(B((A + A)(k))) ≈ 2 * V * transpose(Kxy) * transpose(W)
    end

    @testset "Lazy matrix algebra" begin
        C = A(B(k))
        dense = W * Kxy * transpose(V)
        @test C isa CovarianceMatrix
        @test C[1, 1] ≈ dense[1, 1]
        @test_throws BoundsError C[0, 1]
        @test_throws BoundsError C[1, 2]
        @test Matrix(transpose(C)) ≈ transpose(dense)
        @test Matrix(C') ≈ dense'
        @test C * [2.0] ≈ dense * [2.0]
        @test C' * [2.0, -1.0] ≈ dense' * [2.0, -1.0]
        @test C * [1.0 2.0 3.0] ≈ dense * [1.0 2.0 3.0]
        out = fill(NaN, 2)
        @test mul!(out, C, [2.0]) ≈ dense * [2.0]
        @test mul!(out, C, [1.0], 2.0, 3.0) ≈ 8 * vec(dense)
        @test_throws DimensionMismatch mul!(zeros(3), C, [1.0])
        @test_throws DimensionMismatch C * ones(2, 1)
        @test Matrix((zeros(0, 3) * L)(B(k))) == zeros(0, 1)
        @test Matrix((zeros(2, 3) * L)(B(k))) == zeros(2, 1)
        lazy = FunctionalGPs._map_covariance(W, LinearMapMatvecOnly(Kxy), 1)
        lazy = FunctionalGPs._map_covariance(V, lazy, 2)
        @test lazy * [2.0] ≈ dense * [2.0]
        @test lazy * [1.0 2.0] ≈ dense * [1.0 2.0]
        @test Matrix(lazy) ≈ dense
    end

    @testset "Derivatives, integrals, operator composition and stacks" begin
        D = PartialDerivative((1,))
        Q = VectorizedLebesgueIntegral([Interval(-0.3, 0.2), Interval(0.4, 0.9)])
        dM = M ∘ D
        for other in (M, dM, Q, 2 * M, M + M, M ∘ (2 * Identity() + D))
            reference = Matrix(L(other(k)))
            for arg in (1, 2)
                @test Matrix(other(A(k; arg = arg))) ≈ (arg == 2 ? transpose(reference) * transpose(W) : W * reference)
                @test Matrix(A(other(k; arg = arg))) ≈ (arg == 2 ? W * reference : transpose(reference) * transpose(W))
            end
        end
        @test Matrix((A ∘ D)(B(k))) ≈ W * Matrix((L ∘ D)(M(k))) * transpose(V)
        @test Matrix((W * (L ∘ D))(B(k))) ≈ Matrix((A ∘ D)(B(k)))
        for op in (D, 2 * D, D + Identity(), D ∘ D, Identity())
            for arg in (1, 2)
                @test Matrix(kernelmatrix(op(A(k; arg = arg)), Y)) ≈ Matrix((M ∘ op)(A(k; arg = arg)))
            end
        end
        mixed = StackedLinearFunctional(M, dM, Q)
        weighted = W * L
        for arg in (1, 2)
            @test weighted(mixed(k; arg = arg)) isa BlockMatrix
            @test mixed(weighted(k; arg = arg)) isa BlockMatrix
            ref = W * Matrix(L(mixed(k)))
            @test Matrix(weighted(mixed(k; arg = arg))) ≈ (arg == 2 ? ref : transpose(ref))
            @test Matrix(mixed(weighted(k; arg = arg))) ≈ (arg == 2 ? transpose(ref) : ref)
        end
        # A map can also mix outputs across an existing stack.
        S = sparse([1, 1, 2], [1, 4, 6], [0.5, 0.5, -1.0], 2, 6)
        @test Matrix((S * mixed)(A(k))) ≈ S * Matrix(mixed(L(k))) * transpose(W)
        @test Matrix((V * Q)((V * Q)(k))) ≈ V * Matrix(Q(Q(k))) * transpose(V)
        R = VectorizedLebesgueIntegral([Interval(-0.2, 0.7)])
        for arg in (1, 2)
            ref = V * Matrix(Q(R(k)))
            @test Matrix((V * Q)(R(k; arg = arg))) ≈ (arg == 2 ? ref : transpose(ref))
            @test Matrix(R((V * Q)(k; arg = arg))) ≈ (arg == 2 ? transpose(ref) : ref)
        end
        stack1 = StackedLinearFunctional(A, Q)
        stack2 = StackedLinearFunctional(B, dM)
        @test Matrix(stack1(stack2(k; arg = 1))) ≈ Matrix(stack2(stack1(k)))
    end

    @testset "Selected outputs" begin
        multi = BlockDiagonalKernel(k, 2 * k)
        selected = L ∘ Select(1)
        for mapped in (W * selected, A ∘ Select(1))
            for arg in (1, 2)
                @test Matrix((M ∘ Select(1))(mapped(multi; arg = arg))) ≈
                    (arg == 2 ? transpose(Kxy) * transpose(W) : W * Kxy)
                @test all(iszero, (M ∘ Select(2))(mapped(multi; arg = arg)))
            end
        end
    end

    @testset "Local entries, selected blocks, columns and diagonals" begin
        counted = LinearMapCountingKernel(Tuple{Int, Int}[], Ref(0))
        left = EvaluationFunctional(collect(1:8))
        right = EvaluationFunctional(collect(1:7))
        weights = [1.0 0 0 2 0 0 0 0; 0 0 -0.5 0 0 0 1 0; zeros(1, 8)]
        other_weights = [0.0 3 0 0 0 -1 0; 0 0 0 0 2 0 0]
        reference = weights * [exp(-0.1 * (i - j)^2) for i in 1:8, j in 1:7] * transpose(other_weights)
        for (w, v) in (
                (weights, other_weights), (sparse(weights), sparse(other_weights)),
                (transpose(sparse(transpose(weights))), transpose(sparse(transpose(other_weights)))),
            )
            empty!(counted.entries)
            counted.products[] = 0
            mapped_left, mapped_right = w * left, v * right
            C = mapped_left(mapped_right(counted))
            @test size(C) == (3, 2)
            @test isempty(counted.entries)
            @test counted.products[] == 0
            # The Cartesian product of just the two queried row supports.
            @test C[1, 1] ≈ reference[1, 1]
            @test sort(counted.entries) == [(1, 2), (1, 6), (4, 2), (4, 6)]
            empty!(counted.entries)
            @test C[3, 1] == 0
            @test isempty(counted.entries)
            @test C[[1, 3], [2]] ≈ reference[[1, 3], [2]]
            @test sort(counted.entries) == [(1, 5), (4, 5)]
            empty!(counted.entries)
            @test C[:, 1] ≈ reference[:, 1]
            @test sort(counted.entries) == [(i, j) for i in [1, 3, 4, 7] for j in [2, 6]]
            empty!(counted.entries)
            @test diag(C) ≈ diag(reference)
            @test sort(counted.entries) == [(1, 2), (1, 6), (3, 5), (4, 2), (4, 6), (7, 5)]
            empty!(counted.entries)
            selected = view(C, [1, 3], [2])
            @test isempty(counted.entries)
            @test Matrix(selected) ≈ reference[[1, 3], [2]]
            @test sort(counted.entries) == [(1, 5), (4, 5)]
            empty!(counted.entries)
            @test C'[1, 1] ≈ reference[1, 1]
            @test sort(counted.entries) == [(1, 2), (1, 6), (4, 2), (4, 6)]
            # A full product uses the source's native operator, never Matrix(K).
            @test C * [0.2, -0.1] ≈ reference * [0.2, -0.1]
            @test counted.products[] == 1
            @test C * [0.2 0.1; -0.1 0.3] ≈ reference * [0.2 0.1; -0.1 0.3]
            @test counted.products[] == 3
            # Rectangular covariance in the opposite construction orientation.
            empty!(counted.entries)
            reverse_C = mapped_right(mapped_left(counted; arg = 1))
            @test isempty(counted.entries)
            @test reverse_C[1, 1] ≈ reference[1, 1]
            @test sort(counted.entries) == [(1, 2), (1, 6), (4, 2), (4, 6)]
            # Square covariance construction/diagonal needs no factorisation.
            empty!(counted.entries)
            square = mapped_left(mapped_left(counted))
            @test isempty(counted.entries)
            @test diag(square) ≈ diag(weights * [exp(-0.1 * (i - j)^2) for i in 1:8, j in 1:8] * transpose(weights))
            @test length(counted.entries) == 8
        end
        # Explicitly stored sparse zeros must not evaluate kernel entries either.
        w = sparse(weights)
        nonzeros(w)[1] = 0
        C = (w * left)((sparse(other_weights) * right)(counted))
        empty!(counted.entries)
        @test C[1, 1] ≈ 2 * (3 * exp(-0.1 * (4 - 2)^2) - exp(-0.1 * (4 - 6)^2))
        @test sort(counted.entries) == [(4, 2), (4, 6)]
        # Genuinely dense rows inherently involve the full Cartesian product.
        empty!(counted.entries)
        dense_map = (ones(1, 8) * left)((ones(1, 7) * right)(counted))
        @test isempty(counted.entries)
        @test dense_map[1, 1] ≈ sum(exp(-0.1 * (i - j)^2) for i in 1:8, j in 1:7)
        @test length(counted.entries) == 8 * 7
        empty!(counted.entries)
        pv_matrix = kernelmatrix((sparse(weights) * left)(counted), collect(1:7))
        @test isempty(counted.entries)
        @test pv_matrix[2, 1] ≈ exp(-0.1) + 2 * exp(-0.4)
        @test sort(counted.entries) == [(2, 1), (2, 4)]
    end

    @testset "Structured bases and multi-axis output" begin
        grid = EvaluationFunctional(range(0.0, 1.0; length = 5))
        S = sparse([1, 1, 2], [1, 2, 5], [0.5, 0.5, 1.0], 2, 5)
        for kernel in (k, WendlandKernel(1, 3, 0.4))
            base = grid(grid(kernel))
            mapped = (S * grid)((S * grid)(kernel))
            @test mapped.W === S
            @test mapped.K.W === S
            @test typeof(mapped.K.K) == typeof(base)
            @test mapped * [0.2, -0.3] ≈ S * Matrix(base) * transpose(S) * [0.2, -0.3]
        end
        tensor = L ⊗ M
        weights = [0.1 0.2 0.3 0.4 0.5 0.6; 1.0 0 0 0 0 -1.0]
        mapped = weights * tensor
        @test output_shape(tensor) == (3, 2)
        @test output_shape(mapped) == (2,)
        @test mapped(AbstractGPs.ZeroMean()) == zeros(2)
        C = mapped(mapped(k ⊗ k))
        @test C.K.K isa Kronecker.AbstractKroneckerProduct
        @test Matrix(C) ≈ weights * kron(Matrix(M(M(k))), Kxx) * transpose(weights)
    end

    @testset "Mixed observations and Gaussian conditioning" begin
        Q = VectorizedLebesgueIntegral([Interval(-0.3, 0.2)])
        dM = M ∘ PartialDerivative((1,))
        prior = GP(k)
        base = StackedLinearFunctional(L, M, dM, Q)
        # Transform only the first block of an independently assembled joint Gaussian.
        H = zeros(7, 8)
        H[1:2, 1:3] = W
        H[3:end, 4:end] = Matrix{Float64}(I, 5, 5)
        reference = H * Matrix(base(base(k))) * transpose(H)
        fg = FunctionalGaussian(prior; weighted = A, points = M, derivatives = dM, integral = Q)
        @test Matrix(cov(fg)) ≈ reference
        @test Matrix(cov(fg, :weighted, :derivatives)) ≈ reference[1:2, 5:6]
        @test Matrix(cov(fg, :integral, :weighted)) ≈ reference[7:7, 1:2]
        @test cov(fg.weighted) isa CovarianceMatrix
        # Both insertion orders exercise mapped-vs-unmapped off-diagonal assembly.
        observations = (
            LinearObservation(A, [0.2, -0.1]; noise = 0.03),
            LinearObservation(dM, [0.5, -0.2]; noise = 0.04),
            LinearObservation(Q, [0.1]; noise = 0.02),
        )
        obs_indices = [1, 2, 5, 6, 7]
        G = reference[obs_indices, obs_indices] + Diagonal([0.03, 0.03, 0.04, 0.04, 0.02])
        y = [0.2, -0.1, 0.5, -0.2, 0.1]
        cross = reference[3:4, obs_indices]
        μref = cross * (G \ y)
        Σref = reference[3:4, 3:4] - cross * (G \ transpose(cross))
        for order in ((1, 2, 3), (3, 2, 1))
            post = foldl((p, i) -> condition_on_observation(p, observations[i]), order; init = prior)
            @test mean(post(Y)) ≈ μref
            @test cov(post(Y)) ≈ Σref
            mapped_post = B(post)
            @test mean(mapped_post) ≈ V * μref
            @test cov(mapped_post) ≈ V * Σref * transpose(V)
        end
        post = posterior(
            fg, (; weighted = y[1:2], derivatives = y[3:4], integral = y[5:5]);
            noise = (; weighted = 0.03, derivatives = 0.04, integral = 0.02)
        )
        @test mean(post.points) ≈ μref
        @test cov(post.points) ≈ Σref
        # Nonzero means pass through the same map in GP and joint APIs.
        nonzero = GP(AbstractGPs.CustomMean(x -> 1 + x^2), k)
        fg_mean = FunctionalGaussian(nonzero; weighted = A, points = M)
        @test mean(fg_mean) ≈ vcat(W * (1 .+ X .^ 2), 1 .+ Y .^ 2)
        @test mean(A(nonzero; noise = 0.01)) ≈ W * (1 .+ X .^ 2)
        post_mean = condition_on_observation(nonzero, observations[1])
        G_mean = W * Kxx * transpose(W) + 0.03I
        cross_mean = transpose(Kxy) * transpose(W)
        residual = observations[1].y - W * (1 .+ X .^ 2)
        @test mean(post_mean(Y)) ≈ (1 .+ Y .^ 2) + cross_mean * (G_mean \ residual)
        @test cov(post_mean(Y)) ≈ Matrix(M(M(k))) - cross_mean * (G_mean \ transpose(cross_mean))
        # Tall, rank-deficient maps are valid when sensor noise regularises them.
        tall = [W; W]
        @test cov((tall * L)(prior; noise = 0.01)) ≈ tall * Kxx * transpose(tall) + 0.01I
    end
end

@testset "Sparse maps with lazy kernel arithmetic" begin
    X = [-0.4, 0.1, 0.6, 1.0]
    Y = [-0.3, 0.2, 0.8]
    E, G = EvaluationFunctional(X), EvaluationFunctional(Y)
    W = sparse([0.5 0.5 0 0; 0 0 -1.0 1.0])
    V = sparse([1.0 0 0; 0 0.3 0.7])
    Q = VectorizedLebesgueIntegral([Interval(-0.2, 0.1), Interval(0.1, 0.7), Interval(0.7, 0.9)])
    x = [1.0, -0.5]
    for k in (with_lengthscale(Matern52Kernel(), 0.7), SqExponentialKernel())
        for F in (G, Q, G ∘ PartialDerivative((1,)), Q ∘ PartialDerivative((1,)))
            reference = W * Matrix(E(F(k))) * V'
            for kernel in (k + k, 2 * k)
                @test E(F(kernel)) isa CovarianceMatrix
                @test F(E(kernel)) isa CovarianceMatrix
                C = (W * E)((V * F)(kernel))
                @test Matrix(C) ≈ 2 * reference
                @test C[2, 1] ≈ 2 * reference[2, 1]
                @test C * x ≈ 2 * reference * x
                @test C' * x ≈ 2 * reference' * x
            end
        end
        @test Matrix((V * Q)((V * Q)(k + k))) ≈ 2 * V * Matrix(Q(Q(k))) * V'
    end

    # A product-only source catches accidental scalar traversal, even if the
    # final numerical answer on an ordinary kernel would have been correct.
    data = [exp(-(a - b)^2) for a in X, b in Y]
    mapped = FunctionalGPs._map_covariance(W, LinearMapMatvecOnly(data), 1)
    C = FunctionalGPs._map_covariance(V, mapped, 2)
    ref = W * data * V'
    for A in ((C + C) / 2, 3 * C - 2 * C)
        @test A * x ≈ ref * x
        @test mul!(fill(NaN, 2), A, x) ≈ ref * x
        @test A * hcat(x, -x) ≈ ref * hcat(x, -x)
    end
end

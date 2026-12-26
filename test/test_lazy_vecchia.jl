using FunctionalGPs, AbstractGPs, GaussianMarkovRandomFields, LinearAlgebra, SparseArrays
using Test

@testset "Vecchia lazy neighborhoods" begin
    # Compare both bridge paths to GMRF's dense-input implementation. The
    # permutation is deliberately nontrivial and the mean is not constant.
    X = [0.2, 1.04, 0.03, 0.86, 2.2, 1.7, 0.61, 0.4]
    k = RecordedKernel()
    m = x -> 1.5 - x
    fg = FunctionalGaussian(GP(m, k); y = EvaluationFunctional(X))
    D = exp.(-abs.(X .- X'))
    coords = reshape(X, 1, :)
    for λ in (1.5, nothing)
        g = isnothing(λ) ? vecchia(fg; λ = nothing) : vecchia(fg)
        L, P = sparse_approximate_cholesky(D, coords; λ)
        @test mean(g) ≈ m.(X)
        @test precision_matrix(g)[P, P] ≈ L * L'
        @test issymmetric(precision_matrix(g))
        @test block_range(g, :y) == 1:length(X)
    end

    # Each mapped row touches exactly two points. Reconstruct the multiset
    # of allowed kernel calls from the geometry alone, including repetitions
    # across local factorizations and Symmetric's upper-triangle convention.
    n = 64
    X = [i + 0.12sin(i) for i in 1:(2n)]
    W = sparse(repeat(1:n; inner = 2), 1:(2n), repeat([1.0, -0.5], n))
    centers = reshape((X[1:2:end] + X[2:2:end]) / 2, 1, :)
    empty!(k.pairs)
    mapped = FunctionalGaussian(GP(m, k); z = W * EvaluationFunctional(X))
    @test isempty(k.pairs)
    @test_throws ArgumentError vecchia(mapped)
    @test_throws ArgumentError get_coordinates(EvaluationFunctional(X[1:n]) + 2 * (W * EvaluationFunctional(X)))
    @test get_coordinates(2 * EvaluationFunctional(X)) == reshape(X, 1, :)
    @test_throws ArgumentError vecchia(mapped; coordinates = (; missing = centers))
    @test_throws ArgumentError vecchia(mapped; coordinates = (; z = vec(centers)))
    @test_throws ArgumentError vecchia(mapped; coordinates = (; z = fill(NaN, 1, n)))
    @test_throws DimensionMismatch vecchia(mapped; coordinates = (; z = centers[:, 1:2]))
    P, scales = reverse_maximin_ordering(centers)
    S = sparsity_pattern_from_ordering(centers, P, scales, 2.0)
    for λ in (1.5, nothing)
        neighborhoods = isnothing(λ) ? [rowvals(S)[nzrange(S, j)] for j in 1:n] :
            form_supernodes(S, P, scales; λ).row_indices
        expected = Tuple{Float64, Float64}[]
        for group in neighborhoods, i in group, j in group
            a, b = minmax(P[i], P[j])
            for u in (2a - 1):(2a), v in (2b - 1):(2b)
                push!(expected, (X[u], X[v]))
            end
        end
        empty!(k.pairs)
        g = vecchia(mapped; λ, coordinates = (; z = centers))
        @test sort(k.pairs) == sort(expected)
        @test length(k.pairs) < length(X)^2
        @test mean(g) ≈ W * m.(X)
    end

    # With a full pattern the local factors recover the jittered dense
    # precision. Check that the mapped block is unpermuted along with y.
    Y = [0.03, 0.87, 1.08]
    X = [0.2, 0.4, 0.51, 0.75]
    W = sparse([0.5 0.5 0 0; 0 0 -1.0 1.0])
    joint = FunctionalGaussian(GP(m, k); y = EvaluationFunctional(Y), z = W * EvaluationFunctional(X))
    @test_throws DimensionMismatch vecchia(joint; coordinates = (; z = ones(2, 2)))
    Z = [Y;X]
    H = [I(3) zeros(3, 4); zeros(2, 3) W]
    D = H * exp.(-abs.(Z .- Z')) * H'
    for (λ, jitter) in ((1.5, 1.0e-8), (nothing, 1.0e-6))
        g = vecchia(joint; λ, ρ = 100.0, coordinates = (; z = [0.3 0.63]))
        @test precision_matrix(g) ≈ inv(D + jitter * I)
        @test mean(g) ≈ H * m.(Z)
        @test block_range(g, :z) == 4:5
    end
end

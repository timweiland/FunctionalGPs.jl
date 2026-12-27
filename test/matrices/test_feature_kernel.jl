using FunctionalGPs, AbstractGPs, KernelFunctions, LinearAlgebra, SparseArrays

struct CountedBasis <: AbstractBasis
    calls::Base.RefValue{Int}
end
Base.length(::CountedBasis) = 2
function (Φ::CountedBasis)(x)
    Φ.calls[] += 1
    return [one(x), x]
end

@testset "Feature kernel blocks" begin
    Φ = PolynomialBasis(2)
    C = [2.0 0.3 -0.5; 0.3 1.0 0.1; -0.5 0.1 1.5]
    k = FeatureKernel(Φ, C)
    X = [0.2, 0.7, 0.2]
    Y = [-0.5, 0.9]
    d = PartialDerivative((1,))
    L = EvaluationFunctional(X)
    M = EvaluationFunctional(Y) ∘ d
    cells = IntegralFunctional(Interval(-1.0, 1.0), Interval(0.0, 1.0))
    W = sparse([0.5 0.5 0; 1 0 -1])
    obs = (; y = L, slopes = M, cells, mapped = W * L)
    fg = FunctionalGaussian(GP(k), obs)
    P = [ones(3) X X .^ 2]
    Q = [zeros(2) ones(2) 2Y]
    R = [2 0 2 / 3; 1 0.5 1 / 3]
    A = [P; Q; R; W * P]
    K = cov(fg)
    ref = A * C * A'
    @test Matrix(K) ≈ ref
    @test K[[9, 2, 9], [4, 1, 7]] ≈ ref[[9, 2, 9], [4, 1, 7]]
    @test diag(K) ≈ diag(ref)
    @test K * ones(9) ≈ ref * ones(9)
    @test kernelmatrix(k, X) ≈ P * C * P'
    @test kernelmatrix_diag(k, X) ≈ diag(P * C * P')
    @test cov(GP(k), X) ≈ P * C * P'
    @test k(X[1], Y[2]) ≈ dot(P[1, :], C * [1, Y[2], Y[2]^2])
    @test d(k)(X[1], Y[2]) ≈ dot(P[1, :], C * Q[2, :])
    @test kernelmatrix(d(k; arg = 1), Y, X) ≈ Q * C * P'
    @test kernelmatrix(d(M(k)), Y) ≈ Q * C * Q'
    @test kernel_integrate_integrate(k, cells.domains) ≈ R * C * R'
    @test kernel_integrate_evaluate(k, cells.domains, X) ≈ R * C * P'

    # A two-axis output contributes four consecutive rows, including when
    # it is the input of a map. The first index changes fastest.
    grid = IntegralFunctional([Interval(0.0, 1.0) Interval(-2.0, -1.0); Interval(1.0, 2.0) Interval(-1.0, 0.0)])
    H = [1 0 0 -1; 0 0 1 1]
    multi = FunctionalGaussian(GP(k); x = L, grid, mapped = H * grid)
    U = [1 0.5 1 / 3; 1 1.5 7 / 3; 1 -1.5 7 / 3; 1 -0.5 1 / 3]
    @test designmatrix(multi, Φ) ≈ [P; U; H * U]
    @test cov(multi, :mapped, :grid) ≈ H * U * C * U'
    @test cov(multi)[:, block_range(multi, :grid)] ≈ [P; U; H * U] * C * U'

    for a in keys(fg), b in keys(fg)
        B = cov(fg, a, b)
        left, coefficients, right = feature_factors(B)
        @test coefficients === C
        @test left ≈ A[block_range(fg, a), :]
        @test right ≈ A[block_range(fg, b), :]
        @test left === feature_factors(cov(fg, a))[1]
        @test right === feature_factors(cov(fg, b))[1]
        @test B ≈ left * C * right'
        @test obs[b](obs[a](k; arg = 1)) ≈ B
        @test obs[a](obs[b](k; arg = 2)) ≈ B
    end
    for (B, target) in ((L(M(k)), P * C * Q'), (M(L(k)), Q * C * P'))
        for op in (identity, transpose, adjoint)
            J, E = op(B), op(target)
            @test J[1, 2] ≈ E[1, 2]
            @test J[[2, 1, 2], [1, 2]] ≈ E[[2, 1, 2], [1, 2]]
            @test J[:, 2] ≈ E[:, 2]
            @test diag(J) ≈ diag(E)
            @test diag(J, -1) ≈ diag(E, -1)
            @test Matrix(J) ≈ E
            x = collect(1.0:size(J, 2))
            y = fill(NaN, size(J, 1))
            @test mul!(y, J, x) ≈ E * x
            @test mul!(y, J, x, 2, -0.5) ≈ 1.5 * (E * x)
            @test J * [x -x] ≈ E * [x -x]
        end
    end
    S = StackedLinearFunctional(L, M)
    for arg in (1, 2)
        pv = S(k; arg)
        @test randvar_batch_size(pv) == (5,)
        @test randvar_arg(pv) == arg
        cross = [P; Q] * C * R'
        @test cells(pv) ≈ (arg == 1 ? cross : cross')
        @test kernelmatrix(pv, X) ≈ (arg == 1 ? ref[1:5, 1:3] : ref[1:3, 1:5])
        @test StackedLinearFunctional(cells, W * L)(pv) ≈ (arg == 1 ? ref[1:5, 6:9] : ref[6:9, 1:5])
    end
    @test (2M - cells)(L(k)) ≈ (2Q - R) * C * P'
    @test M((2L)(k)) ≈ 2Q * C * P'
    @test_throws ArgumentError L(k; arg = 3)
    @test_throws DimensionMismatch FeatureKernel(Φ, ones(3, 2))
    @test_throws DimensionMismatch FeatureKernel(Φ, ones(2, 2))
    @test_throws ArgumentError FeatureKernel(Φ, triu(C))
    @test_throws MethodError FeatureKernel(Φ, complex.(C))

    base = Matern52Kernel()
    total = FunctionalGaussian(GP(base + k), obs)
    @test Matrix(cov(total)) ≈ Matrix(cov(FunctionalGaussian(GP(base), obs))) + ref
    @test kernelmatrix(k + base, X) ≈ P * C * P' + kernelmatrix(base, X)
    post = posterior(fg, (; y = X); noise = (; y = 0.1))
    @test mean(post.slopes) ≈ Q * C * P' * ((P * C * P' + 0.1I) \ X)
end

@testset "Feature kernel types and rank deficiency" begin
    Φ = PolynomialBasis(2)
    X = Float32[0.3, 0.3, 1.7]
    Y = [2.3, 0.4]
    L, M = EvaluationFunctional(X), EvaluationFunctional(Y)
    for C in (Diagonal(Float32[1, 0, 0.3]), Symmetric(ones(Float32, 3, 3)))
        k = FeatureKernel(Φ, C)
        @test eltype(kernelmatrix(k, X)) == Float32
        @test eltype(kernelmatrix(k, X, Y)) == Float64
        @test eltype(kernelmatrix(k, big.(Y))) == BigFloat
        fg = FunctionalGaussian(GP(k); x = L, y = M)
        P = designmatrix(fg, Φ)
        @test cov(fg) ≈ P * C * P'
        @test feature_factors(cov(fg, :x))[2] === C
        @test feature_factors(cov(fg.x))[2] === C
        @test Matrix(cov(fg, :x, :y)) ≈ Matrix(cov(fg, :y, :x))'
        @test kernelmatrix(k, X, Y) ≈ [k(x, y) for x in X, y in Y]
        @test kernelmatrix_diag(k, X, Y) ≈ diag(kernelmatrix(k, X, Y))
        @test kernelmatrix(k, X, Y) * ones(2) ≈ cov(fg, :x, :y) * ones(2)
    end
    k = FeatureKernel(TrigBasis(0), Diagonal([1.0, 1.0]))
    @test M(M(k)) ≈ cos.(Y .- Y')
    @test_throws ArgumentError IntegralFunctional(Interval(0, 1))(k)

    Z = [[1.0, 2.0], [-1.0, 3.0]]
    F = DirectionalDerivativeFunctional(Z, [2.0, -0.5])
    G = LineIntegral(first(Z), last(Z))
    Ψ = PolynomialBasis(2; dim = 2)
    H = FeatureKernel(Ψ, Diagonal(ones(6)))
    @test F(G(H)) ≈ designmatrix(F, Ψ) * designmatrix(G, Ψ)'
    @test feature_factors(G(F(H)))[3] ≈ designmatrix(F, Ψ)
end

# Counting coefficient accesses also detects a quadratic loop over entries
# that does not allocate a dense matrix.
struct CountedCoefficients <: AbstractMatrix{Float64}
    reads::Base.RefValue{Int}
end
Base.size(::CountedCoefficients) = (2, 2)
function Base.getindex(C::CountedCoefficients, i::Int, j::Int)
    C.reads[] += 1
    return i == j ? 1.0 / i : 0.0
end

function feature_workload(n)
    Φ = CountedBasis(Ref(0))
    C = CountedCoefficients(Ref(0))
    k = FeatureKernel(Φ, C)
    X = collect(range(-1.0, 1.0; length = n))
    x = X .+ 0.25
    bytes = @allocated begin
        fg = FunctionalGaussian(GP(k); y = EvaluationFunctional(X), z = EvaluationFunctional(X[1:3]))
        K = cov(fg)
        selected = K[[n, 1, n], [2, n + 1]]
        y = cov(fg, :y) * x
        z = K * [x; zeros(3)]
    end
    @test Φ.calls[] == n + 3
    @test C.reads[] < 500
    @test selected ≈ 1 .+ 0.5 .* X[[n, 1, n]] .* X[[2, 1]]'
    @test y ≈ sum(x) .+ (0.5 * dot(X, x)) .* X
    @test z[1:n] ≈ y
    return bytes
end

@testset "Feature kernel factor reuse" begin
    feature_workload(16)
    n = 8_000
    @test feature_workload(n) < n^2 # less than one eighth of a dense Float64 block
end

@testset "MultiplyBy on feature kernels" begin
    Φ = PolynomialBasis(2)
    C = Symmetric([1.0 0.1 0.2; 0.1 2.0 -0.3; 0.2 -0.3 1.0])
    k = FeatureKernel(Φ, C)
    X, Y = [-0.2, 0.0, 0.7], [0.1, 0.8]
    L, R = EvaluationFunctional(X), EvaluationFunctional(Y)
    D = PartialDerivative((1,))
    M = MultiplyBy(exp; derivative = (x, α) -> exp(x))
    w = [0.3, 0.7]
    Q = QuadratureFunctional(Y, w) ∘ M
    op = D ∘ M ∘ D - 2 * Identity()
    F = L ∘ op
    # Differentiate exp(x) * d/dx x^j independently of the operator algebra.
    flux(t, j) = exp(t) * ForwardDiff.derivative(s -> s^j, t)
    P = [ForwardDiff.derivative(t -> flux(t, j), x) - 2x^j for x in X, j in 0:2]
    A = [x^j for x in X, j in 0:2]
    B = [exp(y) * y^j for y in Y, j in 0:2]
    T = [A; P; w' * B]
    fg = FunctionalGaussian(GP(k); values = L, forcing = F, weighted = Q)
    @test designmatrix(fg, Φ) ≈ T
    K = cov(fg)
    E = T * C * T'
    @test Matrix(K) ≈ E
    @test diag(K) ≈ diag(E)
    @test K[[5, 1, 5], [7, 4]] ≈ E[[5, 1, 5], [7, 4]]
    @test K * ones(7) ≈ E * ones(7)
    for H in (cov(fg, :forcing, :weighted), F(Q(k)), Q(F(k; arg = 1)), transpose(Q(F(k))), transpose(F(Q(k; arg = 1))))
        left, coefficients, right = feature_factors(H)
        @test left ≈ P
        @test coefficients === C
        @test right ≈ w' * B
        @test H * [1.0] ≈ P * C * B' * w
    end
    raw = M(k)
    @test raw(X[1], Y[2]) ≈ dot(A[1, :], C * B[2, :])
    @test feature_factors(kernelmatrix(raw, X, Y))[3] ≈ B
    @test feature_factors(kernelmatrix(M(k; arg = 1), Y, X))[1] ≈ B
    @test kernelmatrix(op(raw; arg = 1), X, Y) ≈ P * C * B'
    @test kernelmatrix(op(M(R(k))), X) ≈ designmatrix(L ∘ op ∘ M, Φ) * C * designmatrix(R, Φ)'
    @test feature_factors(kernelmatrix(op(R(raw)), X))[1] ≈ P
    @test kernelmatrix(op(R(raw)), X) ≈ P * C * B'
    I = IntegralFunctional(Interval(0.0, 1.0))
    @test I(R(raw)) ≈ [1 1 / 2 1 / 3] * C * B'
    @test_throws ArgumentError I(raw)
    @test_throws ArgumentError (I ∘ M)(R(k))
    @test_throws DomainError M(k; arg = 0)
    base = Matern52Kernel()
    @test F(Q(k + base)) ≈ P * C * (w' * B)' + Matrix(F(Q(base)))
end

@testset "Mixed partial of a weighted feature basis" begin
    X = [[-0.1, 0.2], [0.3, 0.6]]
    Φ = PolynomialBasis(2; dim = 2)
    a(x) = exp(x[1] - 2x[2])
    M = MultiplyBy(a; derivative = (x, α) -> (-2)^α[2] * a(x))
    D = PartialDerivative((1, 1))
    L = EvaluationFunctional(X)
    F = L ∘ D ∘ M
    f(x) = a(x) .* [1, x[1], x[2], x[1]^2, x[1] * x[2], x[2]^2]
    P = [ForwardDiff.hessian(z -> f(z)[j], x)[1, 2] for x in X, j in 1:6]
    @test designmatrix(F, Φ) ≈ P
    C = Diagonal(collect(1.0:6.0))
    k = FeatureKernel(Φ, C)
    @test feature_factors(F(F(k)))[1] ≈ P
    @test F(F(k)) ≈ P * C * P'
    @test D(M(k))(X[1], X[2]) ≈ dot(Φ(X[1]), C * P[2, :])
end

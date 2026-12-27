using FunctionalGPs
using AbstractGPs: GP
using ForwardDiff
using KernelFunctions
using LinearAlgebra
using SparseArrays
using Statistics: cov

@testset "OperatorKernel value and derivative blocks" begin
    D = PartialDerivative((1,))
    k = SqExponentialKernel()
    K = OperatorKernel(k, (Identity(), -2D, Identity() + D, D ∘ D))
    @test n_outputs(K) == 4
    x, y = 0.3, -0.2
    r = x - y
    g = exp(-r^2 / 2)
    @test K((x, 1), (y, 2)) ≈ -2r * g
    @test K((x, 2), (y, 1)) ≈ 2r * g
    @test K((x, 2), (y, 3)) ≈ -2 * (-r + 1 - r^2) * g
    @test K((x, 2), (y, 4)) ≈ -2 * (3r - r^3) * g
    @test K((x, 3), (x, 3)) ≈ 2
    @test K((x, 4), (x, 4)) ≈ 3

    for p in 1:4, q in 1:4
        a = Select(p)(K; arg = 1)
        b = Select(q)(K; arg = 2)
        ref = K((x, p), (y, q))
        @test K((y, q), (x, p)) ≈ ref
        @test a(x, (y, q)) ≈ b((x, p), y) ≈ ref
        @test Select(q)(a; arg = 2)(x, y) ≈ ref
        @test Select(p)(b; arg = 1)(x, y) ≈ ref
    end

    # Additional derivatives on a pinned argument must keep its orientation.
    a = D(Select(2)(K; arg = 1); arg = 1)
    b = D(Select(1)(K; arg = 2); arg = 2)
    @test Select(1)(a; arg = 2)(x, y) ≈ -2 * (r^2 - 1) * g
    @test Select(2)(b; arg = 1)(x, y) ≈ -2 * (1 - r^2) * g

    X, Y = [x, x, 0.7], [y, 0.9]
    L = EvaluationFunctional(X) ∘ Select(2)
    M = EvaluationFunctional(Y) ∘ Select(1)
    ref = [2 * (s - t) * k(s, t) for s in X, t in Y]
    @test Matrix(L(M(K; arg = 2))) ≈ ref
    @test Matrix(M(L(K; arg = 1))) ≈ ref
    @test kernelmatrix(K, [(s, 2) for s in X], [(t, 1) for t in Y]) ≈ ref
    fg = FunctionalGaussian(GP(K); slope = L, value = M)
    @test Matrix(cov(fg, :slope, :value)) ≈ ref
    @test Matrix(cov(fg, :value, :slope)) ≈ ref'
    @test eigmin(Symmetric(Matrix(cov(fg)))) >= -1.0e-12
end

@testset "OperatorKernel physical fields" begin
    Dx, Dy = PartialDerivative((1, 0)), PartialDerivative((0, 1))
    k = HalfIntegerMaternKernel(2, [0.7, 1.1])
    K = OperatorKernel(k, (Dy, -Dx))
    # Repeated selection must reuse the precomputed radial derivative terms.
    block = Select(1)(Select(2)(K); arg = 1)
    @test block === Select(2)(Select(1)(K; arg = 1))
    X = [[-0.1, 0.4], [0.3, 0.5], [-0.1, 0.4]]
    Y = [[0.5, 0.8], [0.6, -0.2]]
    δ, ε = EvaluationFunctional(X), EvaluationFunctional(Y)
    u, v = δ ∘ Select(1), ε ∘ Select(2)
    div = (δ ∘ Dx ∘ Select(1)) + (δ ∘ Dy ∘ Select(2))
    fg = FunctionalGaussian(GP(K); u, v, div)
    for name in (:u, :v, :div)
        @test maximum(abs, cov(fg, :div, name)) < 1.0e-12
        @test maximum(abs, cov(fg, name, :div)) < 1.0e-12
    end
    @test maximum(abs, diag(cov(fg, :div))) < 1.0e-12

    # Differentiate the original scalar covariance away from coincidence.
    ref = [
        -ForwardDiff.hessian(z -> k(z[1:2], z[3:4]), [x; y])[2, 3]
            for x in X, y in Y
    ]
    @test abs(ref[1, 1]) > 1.0e-3
    @test Matrix(cov(fg, :u, :v)) ≈ ref
    @test Matrix(cov(fg, :v, :u)) ≈ ref'
    @test diag(cov(fg, :u)) ≈ fill(5 / (3 * 1.1^2), length(X))
    @test diag(cov(fg, :v)) ≈ fill(5 / (3 * 0.7^2), length(Y))
    Σ = Matrix(cov(fg))
    @test Σ ≈ Σ'
    @test eigmin(Symmetric(Σ)) >= -1.0e-11

    W = sparse([1.0 -0.5 0.0; 0.0 0.5 0.5])
    w = [-0.2, 0.8]
    mapped = W * u
    quad = QuadratureFunctional(Y, w) ∘ Select(2)
    obs = FunctionalGaussian(GP(K); mapped, quad, v)
    @test Matrix(cov(obs, :mapped, :quad)) ≈ W * ref * reshape(w, :, 1)
    @test Matrix(cov(obs, :quad, :mapped)) ≈ w' * ref' * W'
    A = cov(obs, :mapped, :v)
    @test A isa CovarianceMatrix
    @test A[1, 2] ≈ (W * ref)[1, 2]
    @test A[[2, 1], [1, 1]] ≈ (W * ref)[[2, 1], [1, 1]]
    @test diag(A) ≈ diag(W * ref)
    @test A * w ≈ W * ref * w

    grad = OperatorKernel(k, (Dx, Dy))
    curl = (δ ∘ Dx ∘ Select(2)) - (δ ∘ Dy ∘ Select(1))
    @test maximum(abs, curl(curl(grad))) < 1.0e-12
    @test maximum(abs, v(curl(grad))) < 1.0e-12

    k32 = HalfIntegerMaternKernel(2, Float32[0.7, 1.1])
    K32 = OperatorKernel(k32, (Dy, -Dx))
    @test K32((Float32.(X[1]), 1), (Float32.(Y[1]), 2)) isa Float32
end

@testset "OperatorKernel independent latents and fidelities" begin
    k1, k2 = SqExponentialKernel(), HalfIntegerMaternKernel(0, 0.4)
    ρ = -0.7
    X, Y = [0.1, 0.2, 0.1], [0.3, 0.5]
    low = EvaluationFunctional(X) ∘ Select(1)
    high = EvaluationFunctional(Y) ∘ Select(2)
    A = kernelmatrix(k1, X)
    B = ρ * kernelmatrix(k1, X, Y)
    C = ρ^2 * kernelmatrix(k1, Y) + kernelmatrix(k2, Y)
    for rows in ([1 0; ρ 1], ((Identity(), nothing), (ρ * Identity(), Identity())))
        K = OperatorKernel((k1, k2), rows)
        fg = FunctionalGaussian(GP(K); low, high)
        @test Matrix(cov(fg, :low)) ≈ A
        @test Matrix(cov(fg, :high)) ≈ C
        @test Matrix(cov(fg, :low, :high)) ≈ B
        @test Matrix(cov(fg, :high, :low)) ≈ B'
        @test K((Y[1], 2), (Y[2], 2)) ≈ C[1, 2]
        @test cov(fg) * ones(5) ≈ [A B; B' C] * ones(5)
    end
    # The rough discrepancy is absent from both derivative outputs.
    D = PartialDerivative((1,))
    rows = ((D, 0 * D), (1, Identity() + 0 * D), (D + Identity(), D ∘ (0 * D)))
    K = OperatorKernel((k1, k2), rows)
    @test n_outputs(K) == 3
    x, y = first(X), first(Y)
    @test K((x, 1), (y, 2)) ≈ (y - x) * k1(x, y)
    @test K((x, 2), (y, 3)) ≈ (1 + x - y) * k1(x, y)
    @test K((x, 2), (y, 2)) ≈ k1(x, y) + k2(x, y)
    @test K((x, 3), (y, 3)) ≈ (2 - (x - y)^2) * k1(x, y)

    # Both latents contribute differentiated terms, with opposite orientations.
    slope2 = LinearDifferentialOperator{1}(Dict(1 => Dict((1,) => 2.0)))
    mixed = OperatorKernel([k1, 3 * k1], ((D, 1), (-1, slope2)))
    @test mixed((x, 1), (y, 2)) ≈ 7 * (x - y) * k1(x, y)
    @test mixed((x, 2), (y, 1)) ≈ -7 * (x - y) * k1(x, y)
    @test mixed((x, 2), (x, 2)) ≈ 13

    independent = BlockDiagonalKernel(k1, k2)
    diagonal = OperatorKernel((k1, k2), [1 0; 0 1])
    slope = EvaluationFunctional(X) ∘ D ∘ Select(1)
    fg = FunctionalGaussian(GP(diagonal); slope, high)
    ref = FunctionalGaussian(GP(independent); slope, high)
    @test Matrix(cov(fg)) ≈ Matrix(cov(ref))
    @test issparse(cov(fg, :slope, :high))
    @test iszero(diagonal((x, 2), (y, 1)))

    # Differentiation through a constant mixing weight.
    variance(s) = OperatorKernel((k1, k2), ((1, 0), (s, 1)))((x, 2), (x, 2))
    @test ForwardDiff.derivative(variance, ρ) ≈ 2ρ
end

struct CountedLatent <: Kernel
    calls::Base.RefValue{Int}
end

function (k::CountedLatent)(x, y)
    k.calls[] += 1
    return exp(-abs(x - y))
end

@testset "OperatorKernel lazy access" begin
    a, b = CountedLatent(Ref(0)), CountedLatent(Ref(0))
    K = OperatorKernel((a, b), [1 0; 2 1])
    X, Y = collect(0.1:0.1:1.0), [0.3, 0.6, 0.9]
    fg = FunctionalGaussian(
        GP(K);
        u = EvaluationFunctional(X) ∘ Select(1),
        v = EvaluationFunctional(Y) ∘ Select(2),
    )
    C = cov(fg, :u, :v)
    @test a.calls[] == b.calls[] == 0
    ref = 2exp.(-abs.(X .- Y'))
    @test C[4, 3] ≈ ref[4, 3]
    @test a.calls[] == 1
    @test diag(C) ≈ diag(ref)
    @test a.calls[] == 1 + length(Y)
    # Generic matvec may also sample the first column to initialize its
    # result. Require exactly the same work as the scalar kernel path.
    control = CountedLatent(Ref(0))
    scalar = EvaluationFunctional(X)(EvaluationFunctional(Y)(2 * control))
    @test C * Y ≈ scalar * Y ≈ ref * Y
    @test a.calls[] == 1 + length(Y) + control.calls[]
    @test b.calls[] == 0
end

@testset "OperatorKernel validation" begin
    k = Matern32Kernel()
    D = PartialDerivative((1,))
    @test_throws ArgumentError OperatorKernel(k, ())
    @test_throws ArgumentError OperatorKernel((), ((),))
    @test_throws ArgumentError OperatorKernel((k,), (1, 2))
    @test_throws DimensionMismatch OperatorKernel((k, k), ((1, 0), (1,)))
    @test_throws DimensionMismatch OperatorKernel((k,), ones(2, 2))
    @test_throws ArgumentError OperatorKernel(BlockDiagonalKernel(k, k), (1,))
    @test_throws ArgumentError OperatorKernel(IndependentMOKernel(k), (1,))
    for op in (Select(1), D + Select(1), sin, NaN, Inf * D, im * D, PartialDerivative{2}(2, (1,)), PartialDerivative((-1,)))
        @test_throws ArgumentError OperatorKernel(k, (op,))
    end
    @test_throws ArgumentError OperatorKernel(k, (D ∘ D,))
    @test_throws ArgumentError OperatorKernel(Matern12Kernel(), (D,))
    K = OperatorKernel(k, (Identity(), D))
    @test_throws BoundsError Select(0)(K)
    @test_throws BoundsError Select(3)(Select(1)(K); arg = 1)
    @test_throws BoundsError K((0.3, 1), (0.2, 3))
    @test_throws BoundsError K((0.3, 0), (0.2, 2))
    for arg in (1, 2)
        pinned = Select(2)(K; arg)
        @test_throws ErrorException Select(1)(pinned; arg)
        @test_throws ArgumentError Select(1)(D(pinned; arg); arg = 3 - arg)
    end
    dx = PartialDerivative((1, 0))
    velocity = OperatorKernel(k, (PartialDerivative((0, 1)), -dx))
    L = EvaluationFunctional([[0.0, 0.1]]) ∘ dx ∘ Select(2)
    @test_throws ArgumentError FunctionalGaussian(GP(velocity); L)
end

@testset "OperatorKernel spatial projection of a velocity field" begin
    Dx, Dy = PartialDerivative((1, 0)), PartialDerivative((0, 1))
    k = HalfIntegerMaternKernel(2, [0.7, 1.1])
    θ(x) = x[1] + 2x[2]
    m(x) = cos(θ(x))
    n(x) = sin(θ(x))
    M = MultiplyBy(m; derivative = (x, α) -> α == (1, 0) ? -n(x) : nothing)
    N = MultiplyBy(n; derivative = (x, α) -> α == (1, 0) ? m(x) : nothing)
    K = OperatorKernel(k, (Dy, -Dx, M ∘ Dy - N ∘ Dx))
    X = [[-0.1, 0.4], [0.3, 0.5], [-0.1, 0.4]]
    Y = [[0.5, 0.8], [0.6, -0.2]]
    L, R = EvaluationFunctional(X), EvaluationFunctional(Y)
    p = L ∘ Select(3)
    dp = R ∘ Dx ∘ Select(3)
    fg = FunctionalGaussian(GP(K); u = R ∘ Select(1), v = R ∘ Select(2), p, dp)

    # Project sampled velocity components and their derivatives independently.
    # ∂x p = m ∂x u + n ∂x v - n u + m v.
    u, v = R ∘ Dy, R ∘ (-Dx)
    proj = Diagonal(m.(X)) * (L ∘ Dy) - Diagonal(n.(X)) * (L ∘ Dx)
    slope = Diagonal(m.(Y)) * (R ∘ PartialDerivative((1, 1))) -
        Diagonal(n.(Y)) * (R ∘ PartialDerivative((2, 0))) -
        Diagonal(n.(Y)) * u + Diagonal(m.(Y)) * v
    ref = FunctionalGaussian(GP(k); u, v, p = proj, dp = slope)
    @test Matrix(cov(fg)) ≈ Matrix(cov(ref))
    C = cov(fg, :p, :dp)
    expected = Matrix(cov(ref, :p, :dp))
    @test C isa CovarianceMatrix
    @test Matrix(dp(p(K; arg = 1))) ≈ expected
    @test Matrix(cov(fg, :dp, :p)) ≈ expected'
    @test diag(C) ≈ diag(expected)
    @test C * [0.4, -0.2] ≈ expected * [0.4, -0.2]

    x, y = first(X), first(Y)
    for (q, name) in ((1, :u), (2, :v))
        @test K((x, 3), (y, q)) ≈ cov(ref, :p, name)[1, 1]
        @test K((y, q), (x, 3)) ≈ cov(ref, name, :p)[1, 1]
    end
    block = Select(3)(Select(3)(K); arg = 1)
    @test Dx(block; arg = 2)(x, y) ≈ expected[1, 1]
    @test Dx(block; arg = 1)(y, x) ≈ expected[1, 1]
    @test_throws ArgumentError Dy(block; arg = 1)(x, y)
end

@testset "OperatorKernel spatial mixing of independent latents" begin
    D = PartialDerivative((1,))
    a = MultiplyBy(identity; derivative = (x, α) -> one(x))
    b = MultiplyBy(exp; derivative = (x, α) -> exp(x))
    k1, k2 = Matern32Kernel(), HalfIntegerMaternKernel(2, 0.4)
    K = OperatorKernel((k1, k2), ((a, 0), (-2 * (a ∘ b), Identity() + a)))
    X, Y = [-0.4, 0.1, 0.7], [-0.2, 0.5]
    L, R = EvaluationFunctional(X), EvaluationFunctional(Y)
    w(x) = -2x * exp(x)
    f(x, y) = w(x) * w(y) * k1(x, y) + (1 + x) * (1 + y) * k2(x, y)
    fx(x, y) = ForwardDiff.derivative(s -> f(s, y), x)
    fxy(x, y) = ForwardDiff.derivative(t -> fx(x, t), y)
    for x in X, y in Y
        @test K((x, 1), (y, 2)) ≈ x * w(y) * k1(x, y)
        @test K((x, 2), (y, 1)) ≈ w(x) * y * k1(x, y)
        @test K((x, 2), (y, 2)) ≈ f(x, y)
    end
    dx = L ∘ D ∘ Select(2)
    dy = R ∘ D ∘ Select(2)
    fg = FunctionalGaussian(GP(K); dx, dy, values = R ∘ Select(2))
    @test Matrix(cov(fg, :dx, :values)) ≈ [fx(x, y) for x in X, y in Y]
    @test Matrix(cov(fg, :dx, :dy)) ≈ [fxy(x, y) for x in X, y in Y]
    @test Matrix(cov(fg, :dy, :dx)) ≈ [fxy(x, y) for y in Y, x in X]

    # A structural zero absorbs even an unavailable coefficient derivative
    # or a derivative of a rough latent, regardless of composition order.
    zero_op = MultiplyBy(0.0)
    rough = Matern12Kernel()
    inactive = D ∘ MultiplyBy(sin) ∘ zero_op
    independent = OperatorKernel((k1, rough), ((D ∘ a, zero_op ∘ D), (inactive, 1)))
    @test iszero(independent((first(X), 1), (first(Y), 2)))
    @test issparse((L ∘ Select(1))((R ∘ Select(2))(independent)))
    @test_throws ArgumentError OperatorKernel(k1, (D ∘ MultiplyBy(sin),))
    @test_throws ArgumentError OperatorKernel(rough, (D ∘ a,))
    bad = OperatorKernel(k1, (MultiplyBy(x -> Inf),))
    @test_throws ArgumentError bad((0.2, 1), (0.4, 1))

    counted = CountedLatent(Ref(0))
    lazy = OperatorKernel(counted, (a, -b))
    C = (L ∘ Select(1))((R ∘ Select(2))(lazy))
    @test counted.calls[] == 0
    @test C[2, 1] ≈ -X[2] * exp(Y[1] - abs(X[2] - Y[1]))
    @test counted.calls[] == 1
end

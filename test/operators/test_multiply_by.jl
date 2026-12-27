using FunctionalGPs, AbstractGPs, KernelFunctions, LinearAlgebra
import ForwardDiff
import KernelFunctions: ⊗
import Kronecker
import ToeplitzMatrices: SymmetricToeplitz

@testset "MultiplyBy" begin
    X, Y = [-0.7, 0.0, 0.6], [-0.2, 0.4]
    L, R = EvaluationFunctional(X), EvaluationFunctional(Y)
    D = PartialDerivative((1,))
    k = SqExponentialKernel()
    A = MultiplyBy(identity; derivative = (x, α) -> α == (1,) ? one(x) : zero(x))
    K = [exp(-(x - y)^2 / 2) for x in X, y in Y]
    Kx = (Y' .- X) .* K

    @testset "Argument orientation and product order" begin
        for (op, extra) in ((MultiplyBy(identity) ∘ D, 0), (D ∘ A, 1))
            left = X .* Kx + extra * K
            right = -Y' .* Kx + extra * K
            @test Matrix((L ∘ op)(R(k))) ≈ left
            @test Matrix(R((L ∘ op)(k; arg = 1))) ≈ left
            @test Matrix(L((R ∘ op)(k))) ≈ right
            @test Matrix((R ∘ op)(L(k; arg = 1))) ≈ right
            @test [op(k; arg = 1)(x, y) for x in X, y in Y] ≈ left
            @test [op(k; arg = 2)(x, y) for x in X, y in Y] ≈ right
            @test Matrix(kernelmatrix(op(R(k)), X)) ≈ left
            @test Matrix(kernelmatrix(op(L(k; arg = 1)), Y)) ≈ right
        end
        raw = MultiplyBy(identity)
        @test D(raw(k); arg = 1)(X[1], Y[1]) ≈ Y[1] * Kx[1, 1]
        @test D(raw(k; arg = 1))(X[1], Y[1]) ≈ -X[1] * Kx[1, 1]
        @test Matrix(kernel_evaluate_evaluate(A(A(k); arg = 1), X, Y)) ≈ X .* K .* Y'
        @test Matrix(kernelmatrix(A(A(k); arg = 1), X, Y)) ≈ X .* K .* Y'
        @test Matrix((L ∘ D ∘ (A - Identity()))(R(k))) ≈ (X .- 1) .* Kx + K
        @test Matrix(L(R((D ∘ A)(LinearlyScaledKernel(k, -2.0))))) ≈ -2 * (K - Y' .* Kx)
        @test Matrix((L ∘ (2 * Identity() - A ∘ D))(R(3.0 * k))) ≈ 3 * (2K - X .* Kx)
        @test Matrix((L ∘ A)(R(k + k))) ≈ 2 .* X .* K
        for c in (-2, 0, 1, 0.5)
            @test Matrix((L ∘ D ∘ MultiplyBy(c))(R(k))) ≈ c * Kx
            @test Matrix(L((R ∘ MultiplyBy(c) ∘ D)(k))) ≈ -c * Kx
        end
        @test Matrix((L ∘ MultiplyBy(x -> zero(x)))(R(k))) == zeros(3, 2)
        @test Laplacian(1).multi_idx == (2,)
    end

    @testset "Mixed and nested product rules" begin
        a(z) = exp(z[1] - 2z[2])
        B = MultiplyBy(a; derivative = (z, α) -> (-2)^α[2] * a(z))
        x, y = [0.2, -0.5], [-0.8, 0.3]
        # Differentiate the original weighted covariance independently. The
        # (2,1) partial contains two terms with binomial multiplicity two.
        g(s, t) = exp(s - 2t - ((s - y[1])^2 + (t - y[2])^2) / 2)
        gx(s, t) = ForwardDiff.derivative(u -> g(u, t), s)
        gxx(s, t) = ForwardDiff.derivative(u -> gx(u, t), s)
        ref = ForwardDiff.derivative(t -> gxx(x[1], t), x[2])
        P = PartialDerivative((2, 1)) ∘ B
        @test P(k; arg = 1)(x, y) ≈ ref
        @test P(k)(y, x) ≈ ref
        @test (EvaluationFunctional([x]) ∘ P)(EvaluationFunctional([y])(k))[1, 1] ≈ ref

        # d/dx (x d/dx (exp(x) d/dy (y k(x,y)))) on unequal arguments.
        E = MultiplyBy(exp; derivative = (s, α) -> exp(s))
        nested = D ∘ A ∘ D ∘ E
        f(s, t) = exp(-(s - t)^2 / 2)
        h(s, t) = exp(s) * ForwardDiff.derivative(v -> v * f(s, v), t)
        flux(s, t) = s * ForwardDiff.derivative(u -> h(u, t), s)
        expected = [ForwardDiff.derivative(s -> flux(s, t), x) for x in X, t in Y]
        @test Matrix((L ∘ nested)((R ∘ D ∘ A)(k))) ≈ expected
        @test Matrix((R ∘ D ∘ A)((L ∘ nested)(k; arg = 1))) ≈ expected
        @test Matrix((L ∘ D ∘ D ∘ E)(R(k))) ≈ Matrix((L ∘ Laplacian(1) ∘ E)(R(k)))
    end

    @testset "Maps, means and integration" begin
        W = [1.0 0.0 -0.4; 0.0 1.0 0.3]
        Q = QuadratureFunctional(Y, [0.2, 0.8])
        @test Matrix(((W * L) ∘ A ∘ D)((Q ∘ A)(k))) ≈ W * (X .* Kx .* Y') * Q.W'
        @test Matrix((Q ∘ A)((W * (L ∘ A ∘ D))(k))) ≈ Q.W * (X .* Kx .* Y')' * W'
        path = LineIntegral(0.0, 1.0)
        joint = FunctionalGaussian(
            GP(AbstractGPs.ConstMean(3.0), k);
            slope = L ∘ D ∘ A, transport = L ∘ A ∘ D, path = path ∘ A
        )
        @test mean(joint, :slope) ≈ fill(3.0, 3)
        @test iszero(mean(joint, :transport))
        @test only(mean(joint, :path)) ≈ 1.5
        nodes = path.linfctl.X
        @test Matrix(cov(joint, :transport, :path)) ≈
            [x * (y - x) * k(x, y) * y for x in X, y in nodes] * path.W'
        @test (L ∘ (Identity() - 2 * A))(AbstractGPs.ConstMean(2.0)) ≈ 2 .- 4 .* X
        m = AbstractGPs.CustomMean(x -> 1 + x)
        @test only((path ∘ A)(m)) ≈ 5 / 6
        @test (Q ∘ A)(m) ≈ Q.W * (Y .* (1 .+ Y))
        @test (L ∘ D ∘ A)(AbstractGPs.ZeroMean{Float32}()) == zeros(Float32, 3)
        @test_throws ArgumentError (L ∘ D ∘ A)(m)
        I₁ = IntegralFunctional(Interval(0.0, 1.0))
        @test_throws ArgumentError (I₁ ∘ A)(k)
        @test_throws ArgumentError (I₁ ∘ A)(L(k))
        @test_throws ArgumentError (I₁ ∘ A)(m)
        @test Matrix((L ∘ A)(I₁(k))) ≈ X .* Matrix(L(I₁(k)))
        @test Matrix(I₁((L ∘ A)(k))) ≈ Matrix(I₁(L(k))) .* X'
        @test Matrix(L((I₁ ∘ MultiplyBy(-2))(k))) ≈ -2 * Matrix(L(I₁(k)))
    end
end

@testset "MultiplyBy heterogeneous diffusion" begin
    X = [[-0.8, 0.1], [0.0, 0.4], [0.3, -0.5], [0.7, 0.2]]
    Y = [[0.1, 0.3], [0.9, -0.2]]
    Dx, Dy = PartialDerivative((1, 0)), PartialDerivative((0, 1))
    κ(x) = 1 + x[1]^2
    A = MultiplyBy(κ; derivative = (x, α) -> α == (1, 0) ? 2x[1] : zero(x[1]))
    diffusion = -sum(D -> D ∘ A ∘ D, (Dx, Dy))
    L, R = EvaluationFunctional(X), EvaluationFunctional(Y)
    prior = GP(Matern52Kernel())
    fg = FunctionalGaussian(prior; values = R, forcing = L ∘ diffusion)
    # A finite map of independently constructed first and second partials.
    ref = FunctionalGaussian(
        prior; values = R, xx = L ∘ PartialDerivative((2, 0)),
        yy = L ∘ PartialDerivative((0, 2)), dx = L ∘ Dx
    )
    W = -Diagonal(κ.(X))
    B = [Matrix(I, 2, 2) zeros(2, 12); zeros(4, 2) W W Diagonal(-2 .* first.(X))]
    expected = B * Matrix(cov(ref)) * B'
    C = cov(fg)
    @test iszero(mean(fg))
    dense = Matrix(C)
    @test dense ≈ expected
    @test dense ≈ dense'
    @test eigmin(Symmetric(dense)) >= -1.0e-10
    @test cov(fg, :forcing, :values)[3, 1] ≈ expected[5, 1]
    @test cov(fg, :values, :forcing)[:, [3, 1]] ≈ expected[1:2, [5, 3]]
    @test diag(C) ≈ diag(expected)
    @test C * collect(1.0:6.0) ≈ expected * collect(1.0:6.0)
    @test Matrix((L ∘ Laplacian(2))(R(prior.kernel))) ≈
        Matrix((L ∘ (Dx ∘ Dx + Dy ∘ Dy))(R(prior.kernel)))
    @test_throws ArgumentError (L ∘ diffusion)(Matern32Kernel())
    @test_throws ArgumentError (L ∘ diffusion)(Dx(prior.kernel))
    @test_throws DimensionMismatch (R ∘ diffusion)(EvaluationFunctional([1.0])(prior.kernel))

    # Warm up on the same point and operator types before measuring assembly.
    prepare(points) = FunctionalGaussian(prior; values = points, forcing = points ∘ diffusion)
    prepare(L)
    large = EvaluationFunctional(repeat(X, 512))
    bytes = @allocated prepare(large)
    @test bytes < sizeof(Float64) * length(large.X)^2
end

struct CoefficientCountingKernel <: Kernel
    calls::Base.RefValue{Int}
end

function (k::CoefficientCountingKernel)(x, y)
    k.calls[] += 1
    return exp(-(x - y)^2)
end

@testset "MultiplyBy lazy covariance" begin
    X = collect(range(-1.0, 1.0; length = 4096))
    k = CoefficientCountingKernel(Ref(0))
    L = EvaluationFunctional(X)
    fg = FunctionalGaussian(GP(k); values = L, weighted = L ∘ MultiplyBy(identity))
    @test k.calls[] == 0
    C = cov(fg, :weighted)
    @test C isa FunctionalGPs.LinearMapCovariance
    @test C.W isa Diagonal
    @test only(FunctionalGPs._map_row(C.W, C.rows, 10)) == (10, X[10])
    @test C[10, 20] ≈ X[10] * X[20] * exp(-(X[10] - X[20])^2)
    @test k.calls[] == 1
    @test C[[2, 3], [5, 6]] ≈ Matrix(C[[5, 6], [2, 3]])'
    @test k.calls[] == 9
    @test diag(cov(fg)) ≈ [ones(length(X)); X .^ 2]
    @test k.calls[] == 9 + 2length(X)
    @test kernelmatrix(MultiplyBy(identity)(k), X) isa FunctionalGPs.LinearMapCovariance
    @test k.calls[] == 9 + 2length(X)

    grid = range(-1.0, 1.0; length = 64)
    D = PartialDerivative((1,))
    A = EvaluationFunctional(grid) ∘ MultiplyBy(identity) ∘ D
    K = A(A(SqExponentialKernel()))
    @test K.K.K isa SymmetricToeplitz
    v = sin.(grid)
    Z = grid .- grid'
    @test K * v ≈ (grid .* (1 .- Z .^ 2) .* exp.(-Z .^ 2 ./ 2) .* grid') * v

    xy = FactorizedGrid(0.0:0.1:0.2, 0.0:0.1:0.3)
    separable = SqExponentialKernel() ⊗ SqExponentialKernel()
    δ = EvaluationFunctional(xy)
    weighted = δ ∘ MultiplyBy(x -> x[1] - x[2])
    S = weighted(weighted(separable))
    w = vec([x - y for x in xy.ranges[1], y in xy.ranges[2]])
    @test S.K.K isa Kronecker.KroneckerProduct
    @test S * w ≈ w .* (δ(δ(separable)) * (w .^ 2))
    @test weighted(AbstractGPs.ConstMean(2.0)) ≈ 2w

    L32 = EvaluationFunctional(Float32[0.2, 0.4]) ∘ MultiplyBy(identity)
    @test eltype(L32(L32(k))) == Float32
    piecewise = L ∘ MultiplyBy(x -> x < 0 ? 0 : x)
    @test eltype(piecewise(piecewise(k))) == Float64
    entry(t) = (L ∘ MultiplyBy(x -> t * x))(L(k))[1, 1]
    @test ForwardDiff.derivative(entry, 0.3) ≈ X[1]
end

@testset "MultiplyBy validation" begin
    k = SqExponentialKernel()
    D = PartialDerivative((1,))
    A = MultiplyBy(sin)
    L = EvaluationFunctional([0.3])
    @test_throws ArgumentError MultiplyBy(NaN)
    @test_throws ArgumentError MultiplyBy(1im)
    @test_throws ArgumentError MultiplyBy([1.0, 2.0])
    @test_throws ArgumentError MultiplyBy(2; derivative = sin)
    @test_throws DomainError A(k; arg = 0)
    @test_throws ArgumentError Laplacian(0)
    @test_throws ArgumentError Laplacian(-1)
    @test_throws ArgumentError (L ∘ MultiplyBy(x -> [x]))(k)
    @test_throws ArgumentError (L ∘ MultiplyBy(x -> Inf))(k)
    @test_throws DimensionMismatch (EvaluationFunctional([[1.0], [1.0, 0.5]]) ∘ MultiplyBy(first))(k)
    @test_throws ArgumentError (EvaluationFunctional([Float64[]]) ∘ MultiplyBy(sum))(k)
    @test_throws "derivative (1,)" (D ∘ A)(k)
    @test_throws "derivative (1,)" (L ∘ D ∘ MultiplyBy(sin; derivative = cos))(k)
    B = MultiplyBy(sin; derivative = (x, α) -> α == (1,) ? cos(x) : nothing)
    @test_throws "derivative (2,)" (L ∘ D ∘ D ∘ B)(k)
    @test_throws ArgumentError (L ∘ D ∘ MultiplyBy(sin; derivative = (x, α) -> Inf))(k)
    @test_throws ArgumentError (PartialDerivative((-1,)) ∘ B)(k)
    @test_throws DimensionMismatch (L ∘ PartialDerivative((1, 0)) ∘ B)(k)
end

# Two correlated outputs with a nonzero scalar cross block. This exercises the
# MultiOutputKernel interface independently of any particular mixing model.
struct CoefficientPairKernel{K <: Kernel} <: MultiOutputKernel
    kernel::K
end
FunctionalGPs.n_outputs(::CoefficientPairKernel) = 2
FunctionalGPs._block(k::CoefficientPairKernel, p::Int, q::Int) =
    p == q ? k.kernel : 0.4 * k.kernel

@testset "MultiplyBy after Select" begin
    X, Y = [-0.7, 0.0, 0.6], [-0.2, 0.4]
    L, R = EvaluationFunctional(X), EvaluationFunctional(Y)
    D = PartialDerivative((1,))
    M = MultiplyBy(identity; derivative = (x, α) -> α == (1,) ? one(x) : zero(x))
    b(x) = 1 - x^2
    N = MultiplyBy(b)
    k, h = SqExponentialKernel(), Matern32Kernel()
    independent = BlockDiagonalKernel(k, h)
    correlated = CoefficientPairKernel(k)
    U, V = Select(1), Select(2)
    A, B = L ∘ M ∘ U, R ∘ N ∘ V
    K = Matrix(L(R(k)))
    cross = Diagonal(X) * (0.4K) * Diagonal(b.(Y))

    @test Matrix(A(B(correlated))) ≈ cross
    @test Matrix(B(A(correlated; arg = 1))) ≈ cross
    @test Matrix(B(A(correlated))) ≈ cross'
    @test Matrix(A(B(correlated; arg = 1))) ≈ cross'
    @test iszero(A(B(independent)))
    @test iszero(B(A(independent)))
    for arg in (1, 2)
        pinned = M(U(correlated; arg); arg)
        resolved = V(pinned; arg = 3 - arg)
        @test resolved(X[1], Y[1]) ≈ 0.4 * (arg == 1 ? X[1] : Y[1]) * K[1, 1]
        @test_throws ArgumentError N(pinned; arg = 3 - arg)
        @test_throws DomainError N(pinned; arg = 0)
    end
    @test_throws ArgumentError M(independent)
    @test_throws ArgumentError M(L(independent))
    @test_throws ArgumentError M(B(independent))

    # (x u)' = u + x u' and (x (x u)')' = u + 3x u' + x² u''.
    slope = L ∘ D ∘ M ∘ U
    twice = L ∘ D ∘ M ∘ D ∘ M ∘ U
    first_ref = L + Diagonal(X) * (L ∘ D)
    second_ref = L + Diagonal(3X) * (L ∘ D) +
        Diagonal(X .^ 2) * (L ∘ PartialDerivative((2,)))
    for (op, ref) in ((slope, first_ref), (twice, second_ref))
        expected = 0.4 * Matrix(ref(R(k))) * Diagonal(b.(Y))
        @test Matrix(op(B(correlated))) ≈ expected
        @test Matrix(B(op(correlated; arg = 1))) ≈ expected
        @test Matrix(op(op(independent))) ≈ Matrix(ref(ref(k)))
    end
    @test_throws "derivative (1,)" (R ∘ D ∘ N ∘ V)(B(independent))

    mixed = A + (L ∘ N ∘ V)
    joint = FunctionalGaussian(GP(independent); mixed, slope, second = B)
    W, Z = Diagonal(X), Diagonal(b.(X))
    @test Matrix(cov(joint, :mixed)) ≈ W * Matrix(L(L(k))) * W + Z * Matrix(L(L(h))) * Z
    @test Matrix(cov(joint, :mixed, :slope)) ≈ W * Matrix(L(first_ref(k)))
    @test Matrix(cov(joint, :mixed, :second)) ≈ Z * Matrix(L(R(h))) * Diagonal(b.(Y))
    @test iszero(cov(joint, :second, :slope))

    counted = CoefficientCountingKernel(Ref(0))
    points = collect(range(-1.0, 1.0; length = 4096))
    E = EvaluationFunctional(points)
    weighted = E ∘ N ∘ U
    fg = FunctionalGaussian(GP(BlockDiagonalKernel(counted, h)); weighted, second = B)
    C = cov(fg, :weighted)
    @test counted.calls[] == 0
    @test C isa FunctionalGPs.LinearMapCovariance
    @test iszero(cov(fg, :weighted, :second))
    @test C[1, 2] == 0
    @test counted.calls[] == 0
    x, y = points[7], points[123]
    @test C[7, 123] ≈ b(x) * exp(-(x - y)^2) * b(y)
    @test counted.calls[] == 1
end

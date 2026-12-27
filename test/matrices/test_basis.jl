using FunctionalGPs, AbstractGPs, KernelFunctions, LinearAlgebra, SparseArrays
using QuadGK: quadgk
import ForwardDiff

# Custom bases only need to provide the primitives they support.
struct TrigBasis <: AbstractBasis
    order::Int
end
Base.length(::TrigBasis) = 2
(Φ::TrigBasis)(x) = [sin(x + Φ.order * π / 2), cos(x + Φ.order * π / 2)]
(D::PartialDerivative{1, 1})(Φ::TrigBasis) = TrigBasis(Φ.order + D.order)

@testset "Basis designs" begin
    Φ = PolynomialBasis(3; center = 1, scale = 2)
    d = PartialDerivative((1,))
    x = [-1.0, 1.0, 2.0]
    L = EvaluationFunctional(x)
    P = [1 -1 1 -1; 1 0 0 0; 1 0.5 0.25 0.125]
    Q = [0 0.5 -1 1.5; 0 0.5 0 0; 0 0.5 0.5 0.375]
    @test designmatrix(L, Φ) == P
    @test designmatrix(L ∘ d, Φ) == Q
    @test designmatrix(L ∘ (2d - Identity()), Φ) == 2Q - P
    @test designmatrix(L ∘ d ∘ d, Φ) == [0 0 0.5 -1.5; 0 0 0.5 0; 0 0 0.5 0.75]
    @test iszero(designmatrix(L ∘ PartialDerivative((5,)), Φ))
    @test designmatrix(2L - (L ∘ d), Φ) == 2P - Q
    @test designmatrix(QuadratureFunctional(x, x) ∘ d, Φ) ≈ x' * Q
    @test designmatrix(EvaluationFunctional(Float32[1]), Φ) isa Matrix{Float32}
    @test designmatrix(EvaluationFunctional(BigFloat[1]), Φ) isa Matrix{BigFloat}
    @test size(designmatrix(EvaluationFunctional(Float64[]), Φ)) == (0, 4)
    @test designmatrix(L, PolynomialBasis(0)) == ones(3, 1)

    domains = [Interval(-1.0, 1.0) Interval(2.0, 2.0); Interval(0.0, 3.0) Interval(3.0, 4.0)]
    cells = IntegralFunctional(domains)
    R = designmatrix(cells, Φ)
    @test R[1, :] ≈ [2, -1, 2 / 3, -0.5]
    @test iszero(R[3, :])
    for (i, I) in enumerate(vec(domains))
        ref = first(quadgk(t -> [((t - 1) / 2)^j for j in 0:3], I.lower, I.upper))
        @test R[i, :] ≈ ref
        @test designmatrix(cells ∘ d, Φ)[i, :] ≈ Φ(I.upper) - Φ(I.lower)
    end
    thin = Interval(1.0, nextfloat(1.0))
    @test basis_integral(PolynomialBasis(2), thin) ≈ fill(eps(), 3)
    W = sparse([1 0 -2 0; 0 1 0 3])
    @test designmatrix(W * cells, Φ) ≈ W * R
    @test designmatrix(StackedLinearFunctional(L, cells), Φ) ≈ [P; R]

    # The GP determines block order, but has no dependency on the basis.
    fg = FunctionalGaussian(
        GP(Matern52Kernel()); linfuncs = L, slopes = L ∘ d,
        cells = IntegralFunctional(vec(domains)), mapped = W * IntegralFunctional(vec(domains))
    )
    A = designmatrix(fg, Φ)
    @test A ≈ [P; Q; R; W * R]
    @test size(A, 1) == size(cov(fg), 1)
    for name in keys(fg)
        @test designmatrix(fg, Φ, name) ≈ A[block_range(fg, name), :]
    end
    @test_throws ArgumentError designmatrix(fg, Φ, :missing)
    Ψ = TrigBasis(0)
    @test designmatrix(fg, Ψ, :slopes) ≈ [cos.(x) -sin.(x)]
    @test_throws ArgumentError designmatrix(fg, Ψ)
    @test designmatrix(QuadratureFunctional(x, x), Ψ) ≈ x' * [sin.(x) cos.(x)]

    @test_throws ArgumentError PolynomialBasis(-1)
    @test_throws ArgumentError PolynomialBasis(1; dim = 0)
    @test_throws ArgumentError PolynomialBasis(1; scale = 0)
    @test_throws ArgumentError PolynomialBasis(1; center = Inf)
    @test_throws DimensionMismatch PolynomialBasis(1; dim = 2, scale = [1])
    @test_throws DimensionMismatch Φ([1, 2])
    @test_throws DimensionMismatch designmatrix(L ∘ PartialDerivative((1, 0)), Φ)
    @test_throws ArgumentError designmatrix(L ∘ PartialDerivative((-1,)), Φ)
end

@testset "Multidimensional basis designs" begin
    Φ = PolynomialBasis(2; dim = 2)
    grid = FactorizedGrid(1.0:2.0, 3.0:5.0)
    X = [[x, y] for y in 3:5 for x in 1:2]
    P = [1 1 3 1 3 9; 1 2 3 4 6 9; 1 1 4 1 4 16; 1 2 4 4 8 16; 1 1 5 1 5 25; 1 2 5 4 10 25]
    @test designmatrix(EvaluationFunctional(grid), Φ) == P
    @test designmatrix(EvaluationFunctional(X), Φ) == P
    @test designmatrix(LineIntegral([0, 0], [3, 4]), Φ) ≈ 5 .* [1 1.5 2 3 4 16 / 3]
    @test_throws ArgumentError designmatrix(IntegralFunctional(Interval(0, 1)), Φ)

    Ψ = PolynomialBasis(3; dim = 2, center = [1, 3], scale = (2, 4))
    function monomials(t)
        x, y = (t[1] - 1) / 2, (t[2] - 3) / 4
        return [1, x, y, x^2, x * y, y^2, x^3, x^2 * y, x * y^2, y^3]
    end
    points = [[-0.5, 1.0], [0.2, 0.6]]
    directions = [[1.0, -2.0], [0.5, 0.1]]
    A = designmatrix(DirectionalDerivativeFunctional(points, directions), Ψ)
    B = designmatrix(EvaluationFunctional(points) ∘ PartialDerivative((1, 1)), Ψ)
    for (i, t) in enumerate(points)
        @test A[i, :] ≈ ForwardDiff.jacobian(monomials, t) * directions[i]
        @test B[i, :] ≈ [ForwardDiff.hessian(z -> monomials(z)[j], t)[1, 2] for j in 1:10]
    end
end

@testset "MultiplyBy on deterministic bases" begin
    Φ = PolynomialBasis(2)
    X = [-0.4, 0.0, 0.75]
    L = EvaluationFunctional(X)
    D = PartialDerivative((1,))
    M = MultiplyBy(identity; derivative = (x, α) -> α == (1,) ? one(x) : zero(x))
    @test M(Φ)(0.5) == [0.5, 0.25, 0.125]
    @test designmatrix(L ∘ M, Φ) ≈ [X X .^ 2 X .^ 3]
    @test designmatrix(L ∘ D ∘ M, Φ) ≈ [ones(3) 2X 3X .^ 2]
    @test designmatrix(L ∘ M ∘ D, Φ) ≈ [zeros(3) X 2X .^ 2]
    @test designmatrix(L ∘ D ∘ M ∘ D, Φ) ≈ [zeros(3) ones(3) 4X]
    @test designmatrix(L ∘ D ∘ M ∘ D ∘ M, Φ) ≈ [ones(3) 4X 9X .^ 2]
    @test designmatrix(L ∘ (D ∘ M - M ∘ D), Φ) ≈ designmatrix(L, Φ)
    @test designmatrix(L ∘ PartialDerivative((2,)) ∘ M, Φ) ≈ [zeros(3) fill(2, 3) 6X]
    @test designmatrix(L, D(M(TrigBasis(0)))) ≈ [sin.(X) .+ X .* cos.(X) cos.(X) .- X .* sin.(X)]
    @test designmatrix(LineIntegral(0.0, 1.0) ∘ M, Φ) ≈ [1 / 2 1 / 3 1 / 4]
    I = IntegralFunctional(Interval(0.0, 1.0))
    @test designmatrix(I ∘ MultiplyBy(-2) ∘ D, Φ) ≈ [0 -2 -2]
    @test_throws ArgumentError designmatrix(I ∘ M, Φ)
    @test_throws ArgumentError designmatrix(I, M(Φ))
    @test_throws ArgumentError designmatrix(L ∘ D ∘ MultiplyBy(sin), Φ)
    @test_throws ArgumentError designmatrix(L ∘ MultiplyBy(x -> Inf), Φ)
end

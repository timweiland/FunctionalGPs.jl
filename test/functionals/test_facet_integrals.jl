using FunctionalGPs, AbstractGPs, LinearAlgebra
using FunctionalGPs.Notation: δ, ∫
using QuadGK: quadgk

@testset "SegmentDomain and TriangleDomain geometry" begin
    a, b, c = zeros(3), [0, 3, 4], [2, 0, 0]
    seg = SegmentDomain(a, b)
    face = TriangleDomain(a, b, c)
    @test volume(seg) == 5
    @test volume(face) == 5
    @test volume(TriangleDomain([0, 0], [1, 0], [0, 2])) == 1
    @test ndims(seg) == ndims(face) == 3
    @test all(x -> x in seg, (a, b, b / 3))
    @test !(c in seg)
    @test all(x -> x in face, (a, b, c, b / 2, (b + c) / 3))
    @test !(b + c in face)
    @test !([0, 1, 1] in face)
    @test volume(SegmentDomain(a, a)) == 0
    @test_throws ArgumentError TriangleDomain(a, b, 2b)
    @test_throws ArgumentError SegmentDomain([NaN], [0])
    @test_throws DimensionMismatch SegmentDomain(a, [0, 1])
    @test_throws DimensionMismatch TriangleDomain(a, b, [0, 1])
    @test get_coordinates(IntegralFunctional(seg)) ≈ reshape(b / 2, 3, 1)
    @test get_coordinates(IntegralFunctional(face)) ≈ reshape((b + c) / 3, 3, 1)
    @test functional_category(IntegralFunctional(seg)) == FACE_INTEGRAL
    @test functional_category(TriangleFlux(face)) == FACE_INTEGRAL
    @test functional_category(WeightedIntegral(seg, (1, 2))) == FACE_INTEGRAL
    @test functional_category(IntegralFunctional(TriangleDomain([0, 0], [1, 0], [0, 1]))) == INTEGRAL
    # Constructing a domain takes a snapshot of the input coordinates.
    a[1] = 9
    @test volume(seg) == volume(face) == 5
end

@testset "Segment integrals as linear functionals" begin
    k = HalfIntegerMaternKernel(2, [0.6, 0.8])
    a, b, c = [0.0, 0.0], [1.0, 2.0], [0.2, 0.7]
    s, t = SegmentDomain(a, b), SegmentDomain(b, c)
    X = [a, c, [0.8, 0.4]]
    P = EvaluationFunctional(X)
    L = IntegralFunctional(s, t)
    R = IntegralFunctional(SegmentDomain(a, c))
    ref = [volume(d) * first(quadgk(u -> k(d[1] + u * (d[2] - d[1]), x), 0.0, 1.0; rtol = 1.0e-11)) for d in (s, t), x in X]
    @test output_shape(L) == (2,)
    @test L(P(k)) isa FunctionalGPs.PairwiseCovariance
    @test L(L(k)) isa FunctionalGPs.PairwiseCovariance
    @test Matrix(L(P(k))) ≈ ref
    @test Matrix(P(L(k))) ≈ ref'
    @test Matrix(δ(X)(∫(s, t)(k))) ≈ ref'
    @test Matrix(P(L(k; arg = 1))) ≈ ref
    @test Matrix(L(P(k; arg = 1))) ≈ ref'
    @test Matrix(R(L(k))) ≈ Matrix(L(R(k)))'
    @test Matrix(R(L(k; arg = 1))) ≈ Matrix(L(R(k)))
    @test L(R(k))[2, 1] ≈ FunctionalGPs.segment_pair(k, (b, c), (a, c))
    @test Matrix(L(P(2 * k))) ≈ 2ref
    @test Matrix(L(P(k + k))) ≈ 2ref
    @test L(AbstractGPs.ConstMean(3.0)) ≈ 3volume.([s, t])
    joint = FunctionalGaussian(GP(k); edges = L, points = P)
    @test Matrix(cov(joint, :edges, :points)) ≈ ref
    @test Matrix(cov(joint, :points, :edges)) ≈ ref'
    @test isposdef(Symmetric(Matrix(cov(joint))))
    @test Matrix(cov(joint, :edges)) ≈ Matrix(L(L(k)))
    @test mean(joint, :edges) == zeros(2)
    @test all(iszero, IntegralFunctional(SegmentDomain(a, a))(P(k)))
    grid = uniform_grid_n(BoxDomain((0.0, 1.0), (0.0, 2.0)), 2, 3)
    @test size(L(EvaluationFunctional(grid)(k))) == (2, 6)
    @test Matrix(L(EvaluationFunctional(grid)(k))) ≈ Matrix(EvaluationFunctional(grid)(L(k)))'
end

@testset "Triangle integrals as linear functionals" begin
    a, b, c, d = zeros(3), [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]
    k = HalfIntegerMaternKernel(1, ones(3))
    P = EvaluationFunctional([a, d])
    A = IntegralFunctional(TriangleDomain(a, b, c))
    B = IntegralFunctional(TriangleDomain(a, b, d))
    @test only(A(B(k))) ≈ FunctionalGPs.triangle_pair(k, (a, b, c), (a, b, d))
    @test A(P(k))[1, 2] ≈ FunctionalGPs.triangle_point(k, (a, b, c), d)
    @test Matrix(A(P(k))) ≈ Matrix(P(A(k)))'
    @test only(A(AbstractGPs.ConstMean(4.0))) ≈ 2
    joint = FunctionalGaussian(GP(k); taps = P, faces = A)
    @test only(cov(joint, :faces)) ≈ only(A(A(k)))
    @test_throws ArgumentError A(IntegralFunctional(SegmentDomain(a, b))(k))
end

@testset "Directional triangle fluxes as linear functionals" begin
    a, b, c, d = zeros(3), [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]
    face = TriangleDomain(a, b, c)
    k = HalfIntegerMaternKernel(2, [0.8, 0.7, 0.6])
    P = EvaluationFunctional([a, d])
    F = TriangleFlux([face, TriangleDomain(a, c, b)])
    G = TriangleFlux(face; normal = 2d)
    @test output_shape(F) == (2,)
    @test Matrix(F(P(k))) ≈ Matrix(P(F(k)))'
    @test F(P(k))[1, 2] ≈ FunctionalGPs.triangle_flux_point(k, (a, b, c), d)
    @test G(P(k))[1, 2] ≈ -2F(P(k))[2, 2]
    @test Matrix(G(F(k))) ≈ Matrix(F(G(k)))'
    @test only(G(G(k))) ≈ 4FunctionalGPs.triangle_flux_pair(k, (a, b, c), (a, b, c))
    @test get_coordinates(G) ≈ get_coordinates(IntegralFunctional(face))
    @test F(AbstractGPs.ConstMean(5.0)) == zeros(2)
    @test_throws ArgumentError F(IntegralFunctional(face)(k))
    @test_throws ArgumentError TriangleFlux(face; normal = [1.0, Inf, 1.0])
    joint = FunctionalGaussian(GP(k); values = P, flux = G)
    @test Matrix(cov(joint, :values, :flux)) ≈ Matrix(P(G(k)))
    @test isposdef(Symmetric(Matrix(cov(joint))))
end

@testset "Polynomial weights as linear functionals" begin
    a, b, c = zeros(3), [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
    s, t = SegmentDomain(a, b), TriangleDomain(a, b, c)
    W = WeightedIntegral(s, (1.0, -1.0))
    V = WeightedIntegral(s, (0.0, 1.0))
    T = WeightedIntegral(t, (0.0, 1.0), (0.0, 1.0))
    P = EvaluationFunctional([a, c])
    L = IntegralFunctional(s)
    @test only(W(AbstractGPs.ConstMean(2.0))) ≈ 1.0
    @test only(T(AbstractGPs.ConstMean(1.0))) ≈ 1 / 24
    @test get_coordinates(W) ≈ get_coordinates(L)
    @test_throws ArgumentError WeightedIntegral(s, ())
    @test_throws ArgumentError WeightedIntegral(s, (1.0, NaN))
    k = FunctionalGPs.KernelTensorProduct([HalfIntegerMaternKernel(1, [0.6]) for _ in 1:3])
    if applicable(FunctionalGPs.segment_point, k, (a, b), c)
        @test Matrix(P(W(k))) ≈ Matrix(W(P(k)))'
        @test Matrix(V(P(k))) + Matrix(W(P(k))) ≈ Matrix(L(P(k)))
        @test only(W(V(k))) ≈ FunctionalGPs.segment_pair(k, (a, b), (a, b); weight = (1.0, -1.0), other_weight = (0.0, 1.0))
        @test only(W(L(k))) ≈ only(L(W(k)))
        @test only(W(L(k))) ≈ only(W(W(k))) + only(W(V(k)))
        @test T(P(k))[1, 2] ≈ FunctionalGPs.triangle_point(k, (a, b, c), c; weight = (0.0, 1.0), other_weight = (0.0, 1.0))
        @test_throws ArgumentError T(T(k))
        if applicable(FunctionalGPs.triangle_pair, k, (a, b, c), (a, b, c))
            dk = PartialDerivative((1, 0, 0))(k; arg = 1)
            @test Matrix(P(W(dk))) ≈ -Matrix(W(P(dk)))'
            D = PartialDerivative((1, 0, 0))
            @test Matrix((P ∘ D)(W(k))) ≈ Matrix(W((P ∘ D)(k)))'
            @test Matrix((W ∘ D)(P(k))) ≈ Matrix(P((W ∘ D)(k)))'
            @test Matrix((L ∘ D)(W(k))) ≈ Matrix(W((L ∘ D)(k)))'
            @test only((L ∘ D)((L ∘ D)(k))) ≈ k(a, a) + k(b, b) - 2k(a, b)
        end
    else
        @test_throws ArgumentError W(k)
    end
end

@testset "Available kernel formulas through the functional interface" begin
    a, b, c = zeros(3), [1.0, 0.3, 0.2], [0.2, 0.7, 0.1]
    L = IntegralFunctional(SegmentDomain(a, b))
    A = IntegralFunctional(TriangleDomain(a, b, c))
    P = EvaluationFunctional([c, [0.4, 0.2, 0.8]])
    K = FunctionalGPs
    for k in (
            HalfIntegerMaternKernel(1, ones(3)), K.SqExponentialKernel(), K.RationalQuadraticKernel(),
            WendlandKernel(3, 1), K.KernelTensorProduct([HalfIntegerMaternKernel(1, [0.6]) for _ in 1:3]),
        )
        if !applicable(K.segment_point, k, (a, b), c)
            @test_throws ArgumentError L(k)
            continue
        end
        @test Matrix(L(P(k))) ≈ Matrix(P(L(k)))'
        @test only(L(L(k))) ≈ K.segment_pair(k, (a, b), (a, b))
        @test Matrix(A(P(k))) ≈ Matrix(P(A(k)))'
        if applicable(K.triangle_pair, k, (a, b, c), (a, b, c))
            @test only(A(A(k))) ≈ K.triangle_pair(k, (a, b, c), (a, b, c))
        else
            @test_throws ArgumentError A(A(k))
        end
    end
end

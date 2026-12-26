using FunctionalGPs
using AbstractGPs
using KernelFunctions
import KernelFunctions: ⊗
using LazyArrays: BroadcastArray
using LinearAlgebra
using SparseArrays
using QuadGK: quadgk

@testset "QuadratureFunctional" begin
    X = Float32[0, 0.25, 1]
    w = Float32[-2, 0, 2]
    single = QuadratureFunctional(X, w)
    @test single isa LinearMapFunctional
    @test output_shape(single) == (1,)
    m = AbstractGPs.CustomMean(x -> 1 + x)
    @test single(m) == Float32[2]
    @test QuadratureFunctional(X, w')(m) == Float32[2]
    @test eltype(single(m)) == Float32
    @test single(AbstractGPs.ConstMean(4)) == [0]

    # Reuse the last node of the first rule as the first of the second.
    W = sparse(Float32[-2 0 2; 0 0 0.5])
    shared = QuadratureFunctional(X, W)
    batch = QuadratureFunctional([(X, w), (X[3:3], Float32[0.5])])
    @test shared.W === W
    @test issparse(batch.W)
    @test batch.linfctl.X == Float32[0, 0.25, 1, 1]
    @test batch.W == [-2 0 2 0; 0 0 0 0.5]
    @test batch(m) == shared(m) == [2, 1]
    mixed = QuadratureFunctional([(X, w), ([0, 1], [-1, 1])])
    @test mixed(m) == [2, 1]
    @test eltype(mixed.W) == Float32
    k = SqExponentialKernel()
    K = [k(x, y) for x in X, y in X]
    @test Matrix(batch(shared(k))) ≈ W * K * W'
    @test Matrix(shared(batch(k))) ≈ W * K * W'
    rational = QuadratureFunctional([0, 1], [1 // 3, 2 // 3])
    @test only(rational(m)) == 5 // 3

    @test_throws DimensionMismatch QuadratureFunctional(X, [1, 2])
    @test_throws DimensionMismatch QuadratureFunctional(X, ones(3, 2))
    @test_throws DimensionMismatch QuadratureFunctional([([1], [2, 3]), ([2, 3], [4])])
    @test_throws DimensionMismatch QuadratureFunctional([[1], [2, 3]], [1, 2])
    @test_throws ArgumentError QuadratureFunctional(Float64[], Float64[])
    @test_throws ArgumentError QuadratureFunctional(X, zeros(0, 3))
    @test_throws ArgumentError QuadratureFunctional([(X, w), (Float32[], Float32[])])
    @test_throws ArgumentError QuadratureFunctional([NaN], [1])
    @test_throws ArgumentError QuadratureFunctional([1], sparse([Inf;;]))
end

@testset "LineIntegral geometry and normalization" begin
    a, b = [0, 1, 2], [1, 3, 4]
    f(x) = 2 + x[1] - x[2] + 3x[3]
    affine = AbstractGPs.CustomMean(f)
    constant = AbstractGPs.ConstMean(2.0)
    midpoint = f((a + b) / 2)
    for panels in (1, 5)
        L = LineIntegral(a, b; panels)
        @test output_shape(L) == (1,)
        @test L(constant) ≈ [6]
        @test L(affine) ≈ [3 * midpoint]
        @test LineIntegral(b, a; panels)(affine) ≈ L(affine)
        A = LineIntegral(a, b; panels, average = true)
        @test A(constant) ≈ [2]
        @test A(affine) ≈ [midpoint]
        @test sum(A.W) ≈ 1
        @test only(LineIntegral(2, -1; panels)(AbstractGPs.CustomMean(x -> x^3))) ≈ 15 / 4
    end
    for T in (Float32, BigFloat)
        L = LineIntegral(T.(a), T.(b))
        @test eltype(L.W) == eltype(first(L.linfctl.X)) == T
        @test L(affine) ≈ T[3 * midpoint]
    end
    L = LineIntegral([(a, b), (a, a), (b, a)])
    @test L(affine) ≈ [3 * midpoint, 0, 3 * midpoint]
    @test all(iszero, L(L(SqExponentialKernel()))[2, :])
    @test_throws ArgumentError LineIntegral(a, a; average = true)
    @test_throws ArgumentError LineIntegral([(a, b), (a, a)]; average = true)
    @test_throws ArgumentError LineIntegral(a, b; panels = 0)
    @test_throws ArgumentError LineIntegral(a, b; panels = -1)
    @test_throws ArgumentError LineIntegral(Float64[], Float64[])
    @test_throws ArgumentError LineIntegral([0, Inf], [1, 1])
    @test_throws ArgumentError LineIntegral([0, 0], [1, NaN])
    @test_throws DimensionMismatch LineIntegral(a, [1, 2])
    @test_throws DimensionMismatch LineIntegral(0.0, [1.0])
    @test_throws DimensionMismatch LineIntegral([(a, b), ([1], [2])])
end

# Independent adaptive integration in physical distance along the segment.
function ray_reference(f, (a, b))
    len = norm(b - a)
    direction = (b - a) / len
    return first(quadgk(s -> f(a + s * direction), 0.0, len; rtol = 1.0e-12))
end

@testset "LineIntegral joint covariance" begin
    segments = [([0.0, 0.2], [1.0, 1.0]), ([0.7, 0.0], [0.2, 1.0])]
    X = [[0.4, 0.5], [0.1, 0.8], [0.9, 0.3]]
    P = EvaluationFunctional(X)
    k = SqExponentialKernel()
    segment3 = ([0.0, 0.1, 0.4], [1.0, -0.5, 0.8])
    point3 = [0.2, 0.5, 0.8]
    ray3 = LineIntegral(segment3...; panels = 32, average = true)
    avg3 = ray_reference(x -> k(x, point3), segment3) / norm(segment3[2] - segment3[1])
    @test only(ray3(EvaluationFunctional([point3])(k))) ≈ avg3
    ref = [ray_reference(x -> k(x, p), r) for r in segments, p in X]
    rr = [
        ray_reference(x -> ray_reference(y -> k(x, y), t), r)
            for r in segments, t in segments
    ]
    coarse = LineIntegral(segments; panels = 2)
    R = LineIntegral(segments; panels = 32)
    @test issparse(R.W)
    @test nnz(R.W) == 2 * 32 * length(segments)
    @test norm(Matrix(R(P(k))) - ref) < norm(Matrix(coarse(P(k))) - ref) / 1000
    @test norm(Matrix(R(R(k))) - rr) < norm(Matrix(coarse(coarse(k))) - rr) / 1000
    for arg in (1, 2)
        @test Matrix(R(P(k; arg))) ≈ (arg == 2 ? ref : ref') rtol = 1.0e-8
        @test Matrix(P(R(k; arg))) ≈ (arg == 2 ? ref' : ref) rtol = 1.0e-8
        reversed = LineIntegral(reverse(first(segments))...; panels = 32)
        @test Matrix(reversed(R(k; arg))) ≈ (arg == 2 ? rr[1:1, :] : rr[:, 1:1]) rtol = 1.0e-8
        @test Matrix(R(reversed(k; arg))) ≈ (arg == 2 ? rr[:, 1:1] : rr[1:1, :]) rtol = 1.0e-8
    end
    C = R(R(k))
    @test C[2, 1] ≈ rr[2, 1]
    @test C[[2, 1], [1]] ≈ rr[[2, 1], [1]]
    @test diag(C) ≈ diag(rr)
    @test C * [1.0, -0.3] ≈ rr * [1.0, -0.3]
    f(x) = 2x[1] - x[2]
    joint = FunctionalGaussian(GP(AbstractGPs.CustomMean(f), k); points = P, rays = R)
    @test mean(joint) ≈ vcat(f.(X), [ray_reference(f, r) for r in segments])
    @test Matrix(cov(joint, :rays, :points)) ≈ ref
    K = Matrix(cov(joint))
    @test K ≈ [kernelmatrix(k, X) ref'; ref rr]
    @test K ≈ K'
    @test eigmin(Symmetric(K)) > -1.0e-12

    # Separable SE has the same covariance and retains lazy per-axis matrices.
    tensor = k ⊗ k
    lazy = R(R(tensor))
    @test lazy.K.K isa BroadcastArray
    @test lazy[1, 2] ≈ rr[1, 2]
    @test lazy * [1.0, -0.3] ≈ rr * [1.0, -0.3]
    D = R ∘ PartialDerivative((1, 0))
    dx = [ray_reference(x -> (p[1] - x[1]) * k(x, p), r) for r in segments, p in X]
    @test Matrix(D(P(tensor))) ≈ dx rtol = 1.0e-7
    @test Matrix(P(D(tensor))) ≈ dx' rtol = 1.0e-7

    axis = EvaluationFunctional([0.2, 0.8]) ⊗ IntegralFunctional(Interval(0.0, 1.0))
    vertical = LineIntegral([([x, 0.0], [x, 1.0]) for x in (0.2, 0.8)]; panels = 32)
    @test Matrix(vertical(vertical(tensor))) ≈ Matrix(axis(axis(tensor))) rtol = 1.0e-7
end

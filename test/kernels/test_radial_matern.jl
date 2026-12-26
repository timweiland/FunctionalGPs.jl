using AbstractGPs: GP
using Distances: SqEuclidean, WeightedEuclidean
using ForwardDiff
using KernelFunctions
using LinearAlgebra
using Statistics: cov, mean

# Differentiate the original point evaluator along a sequence of directions,
# independently perturbing the two inputs. Only used away from coincidence.
function _point_partial(k, x, y, left, right)
    if !isempty(left)
        v = first(left)
        return ForwardDiff.derivative(t -> _point_partial(k, x + t * v, y, Base.tail(left), right), 0.0)
    elseif !isempty(right)
        v = first(right)
        return ForwardDiff.derivative(t -> _point_partial(k, x, y + t * v, (), Base.tail(right)), 0.0)
    end
    return k(x, y)
end

function _radial_operators(d, p)
    basis = collect(eachcol(Matrix{Int}(I, d, d)))
    ops = [(PartialDerivative(ntuple(_ -> 0, d)), ())]
    firsts = [(PartialDerivative(Tuple(e)), (e,)) for e in basis]
    seconds = [
        (PartialDerivative(Tuple(basis[i] + basis[j])), (basis[i], basis[j]))
            for i in 1:d for j in i:d
    ]
    return p == 1 ? vcat(ops, firsts) : vcat(ops, firsts, seconds)
end

@testset "Radial Matérn partials against pointwise AD" begin
    for d in (2, 3), p in 1:3
        x = [0.2, -0.5, 0.1][1:d]
        y = [-0.3, 0.1, 0.45][1:d]
        native = p == 1 ? Matern32Kernel() : p == 2 ? Matern52Kernel() :
            isdefined(KernelFunctions, :Matern72Kernel) ? KernelFunctions.Matern72Kernel() : nothing
        generic = MaternKernel(; ν = p + 0.5)
        for s in (ones(d), fill(1.7, d), [1.3, 0.6, 1.8][1:d])
            transform(k) = all(isone, s) ? k : allequal(s) ? k ∘ ScaleTransform(first(s)) : k ∘ ARDTransform(s)
            custom = HalfIntegerMaternKernel(p, inv.(s))
            reference = isnothing(native) ? custom : transform(native)
            kernels = (reference, custom, transform(generic))
            ops = _radial_operators(d, p)
            for (A, left) in ops, (B, right) in ops
                isempty(left) && isempty(right) && continue
                expected = _point_partial(reference, x, y, left, right)
                for k in kernels
                    dk = A(B(k); arg = 1)
                    @test dk(x, y) ≈ expected atol = 2.0e-10
                    @test B(A(k); arg = 1)(y, x) ≈ expected atol = 2.0e-10
                end
            end
        end
    end
end

@testset "Radial Matérn limits and scales" begin
    for d in (2, 3), p in 1:3
        s = [0.8, 1.4, 1.1][1:d]
        k = MaternKernel(; ν = p + 0.5) ∘ ARDTransform(s)
        x = zeros(d)
        ops = _radial_operators(d, p)
        for (A, left) in ops, (B, right) in ops
            order = length(left) + length(right)
            iszero(order) && continue
            dk = B(A(k; arg = 1))
            idx = map(argmax, (left..., right...))
            expected = if any(i -> isodd(count(==(i), idx)), 1:d)
                0.0
            elseif order == 2
                (-1)^length(right) * (-(2p + 1) / (2p - 1)) * s[first(idx)]^2
            else
                (allequal(idx) ? 3 : 1) * (2p + 1)^2 * prod(i -> s[i], idx) / ((2p - 1) * (2p - 3))
            end
            @test dk(x, x) ≈ expected
            for ε in (1.0e-14, 1.0e-200)
                @test dk(x, ε .* s) ≈ expected atol = 2.0e-11
            end
        end
    end

    x = [0.0, 0.0]
    dx = PartialDerivative((1, 0))
    dy = PartialDerivative((0, 1))
    dxy = PartialDerivative((1, 1))
    k = Matern52Kernel()
    @test dx(dy(k))(x, [1.0, 0.3]) ≈ dxy(k)(x, [1.0, 0.3])
    @test dx(k; arg = 1)(x, [1.0e-200, 0.0]) ≈ (5 / 3) * 1.0e-200
    for base in (Matern32Kernel(), k)
        @test dx(dx(base); arg = 1)(x, x) ≈ FunctionalGPs.derivative(base, 1, 1)(0.0, 0.0)
        @test dx(base)(x, [0.7, 0.0]) ≈ FunctionalGPs.derivative(base, 0, 1)(0.0, 0.7)
    end
    for make in (s -> k ∘ ARDTransform([s, 1.3]), s -> HalfIntegerMaternKernel(2, [inv(s), inv(1.3)]))
        entry(s) = dxy(dxy(make(s)); arg = 1)(x, x)
        @test ForwardDiff.derivative(entry, 0.7) ≈ 50 / 3 * 0.7 * 1.3^2
    end
    for T in (Float32, BigFloat)
        X = [T[0, 0], T[1, 2]]
        D = EvaluationFunctional(X) ∘ dxy
        K = D(D(k ∘ ScaleTransform(T(2))))
        @test eltype(K) == T
        @test K[1, 1] isa T
        @test K[1, 1] ≈ T(400) / 3
    end
end

@testset "Radial Matérn observation blocks" begin
    X = [[-0.1, 0.3], [0.2, 0.5], [0.2, 0.5]]
    Y = [[1.0, 0.0], [0.6, 0.8], [0.0, -1.0], [-0.8, -0.6]]
    k = with_lengthscale(Matern52Kernel(), 0.7)
    δ = EvaluationFunctional(X)
    Δ = LinearDifferentialOperator{1}(Dict(1 => Dict((2, 0) => 1.0, (0, 2) => 1.0)))
    L = δ ∘ Δ
    B = DirectionalDerivativeFunctional(Y, Y)
    v = [0.4, -2.0]
    V = DirectionalDerivativeFunctional(X, v)
    fg = FunctionalGaussian(GP(k); values = δ, slope = V, interior = L, boundary = B)
    @test iszero(mean(fg))
    K = Matrix(cov(fg))
    @test K ≈ K'
    @test minimum(eigvals(Symmetric(K))) > -1.0e-9

    # Independent contractions, including odd total order and nonunit weights.
    basis = ([1.0, 0.0], [0.0, 1.0])
    cross = [sum(e -> _point_partial(k, x, y, (e, e), (y,)), basis) for x in X, y in Y]
    @test Matrix(cov(fg, :interior, :boundary)) ≈ cross
    @test Matrix(B(L(k; arg = 1))) ≈ cross
    @test Matrix(cov(fg, :slope, :boundary)) ≈ [_point_partial(k, x, y, (v,), (y,)) for x in X, y in Y]
    @test cov(fg, :slope)[1, 1] ≈ dot(v, v) * 5 / (3 * 0.7^2)
    @test cov(fg, :values, :interior)[2, 3] ≈ -10 / (3 * 0.7^2)
    @test cov(fg, :interior)[2, 3] ≈ 200 / (3 * 0.7^4)
    @test cov(fg, :interior)[1, 2] ≈ sum(_point_partial(k, X[1], X[2], (e, e), (f, f)) for e in basis, f in basis)

    for a in keys(fg), b in keys(fg)
        a == b == :values && continue
        A = cov(fg, a, b)
        @test A isa CovarianceMatrix
        ref = K[block_range(fg, a), block_range(fg, b)]
        @test A[1, 2] ≈ ref[1, 2]
        @test A[[3, 1], [1, 2]] ≈ ref[[3, 1], [1, 2]]
        @test diag(A) ≈ diag(ref)
        w = collect(1.0:size(A, 2))
        @test A * w ≈ ref * w
        z = ones(size(A, 1))
        mul!(z, A, w, 2.0, -0.5)
        @test z ≈ 2 * ref * w .- 0.5
    end

    R = [0.6 -0.8; 0.8 0.6]
    rotated = DirectionalDerivativeFunctional(Ref(R) .* Y, Ref(R) .* Y)
    rotated_L = EvaluationFunctional(Ref(R) .* X) ∘ Δ
    @test Matrix(rotated_L(rotated(k))) ≈ cross
    @test Matrix(rotated(rotated(k))) ≈ Matrix(B(B(k)))
    @test Matrix(L(B(2.5 * k))) ≈ 2.5 * cross

    dx = PartialDerivative((1, 0))
    dxdy = dx(PartialDerivative((0, 1))(k); arg = 1)
    A = kernel_evaluate_evaluate(dxdy, X, Y)
    @test A isa CovarianceMatrix
    @test Matrix(A) ≈ [dxdy(x, y) for x in X, y in Y]
    @test kernelmatrix(dxdy, X, Y) isa CovarianceMatrix
    @test kernelmatrix(Δ(Δ(k); arg = 1), X) isa CovarianceMatrix
    @test Matrix(kernelmatrix(Δ(Δ(k); arg = 1), X)) ≈ Matrix(cov(fg, :interior))
    @test Matrix(kernel_evaluate_evaluate(dxdy, reduce(hcat, X)', reduce(hcat, Y)')) ≈ Matrix(A)
    @test_throws BoundsError A[0, 1]
end

@testset "Radial Matérn in 3D with anisotropic scales" begin
    X = [[-0.1, 0.3, 0.5], [0.2, 0.5, 0.8], [-0.1, -0.5, 0.7]]
    v = [0.2, -0.1, 0.4]
    δ = EvaluationFunctional(X)
    V = DirectionalDerivativeFunctional(X, v)
    Δ = PartialDerivative((2, 0, 0)) + PartialDerivative((0, 2, 0)) + PartialDerivative((0, 0, 2))
    for p in 1:3
        k = with_lengthscale(MaternKernel(; ν = p + 0.5), [1.5, 0.8, 0.4])
        obs = p == 1 ? StackedLinearFunctional(δ, V) : StackedLinearFunctional(δ, V, δ ∘ Δ)
        K = Matrix(obs(obs(k)))
        @test K ≈ K'
        @test minimum(eigvals(Symmetric(K))) > -1.0e-9
        @test V(V(k))[1, 1] ≈ (2p + 1) / (2p - 1) * sum(abs2, v ./ [1.5, 0.8, 0.4])
    end
end

@testset "Radial Matérn observation errors" begin
    k = Matern52Kernel()
    dx = PartialDerivative((1, 0))
    dxy = PartialDerivative((1, 1))
    @test_throws ArgumentError dxy(Matern32Kernel())
    @test_throws ArgumentError dx(dx(Matern32Kernel()))
    @test_throws ArgumentError dx(dxy(k; arg = 1); arg = 1)
    @test_throws ArgumentError PartialDerivative((3, 0))(MaternKernel(; ν = 3.5))
    @test_throws ArgumentError PartialDerivative((-1, 1))(k)
    @test_throws DomainError dx(k; arg = 3)
    @test_throws DimensionMismatch PartialDerivative((1, 0, 0))(dx(k))
    @test_throws DimensionMismatch PartialDerivative((1,))(dx(k))
    @test_throws DimensionMismatch dx(PartialDerivative((1,))(k))
    @test_throws DimensionMismatch dx(k ∘ ARDTransform([1.0]))
    @test_throws DimensionMismatch dx(HalfIntegerMaternKernel(2, [1.0]))
    @test_throws DimensionMismatch dx(k)([1.0, 2.0], [1.0])
    @test_throws DimensionMismatch kernel_evaluate_evaluate(dx(k), [[0.0, 0.0], [1.0]])
    @test_throws ArgumentError kernelmatrix(dx(k), FactorizedGrid(0:1, 0:1))
    for unsupported in (
            Matern12Kernel(), MaternKernel(; ν = 2.1), MaternKernel(; ν = 4.5),
            Matern52Kernel(; metric = SqEuclidean()), Matern52Kernel(; metric = WeightedEuclidean([1.0, 2.0])),
            k ∘ KernelFunctions.LinearTransform([1.0 0.0; 0.1 1.0]),
            k ∘ ScaleTransform(-1.0), k ∘ ARDTransform([1.0, 0.0]),
            k ∘ ARDTransform([1.0, Inf]), HalfIntegerMaternKernel(2, [1.0, NaN]),
        )
        @test_throws ArgumentError dx(unsupported)
    end
    X = [[1.0, 0.0], [0.0, 1.0]]
    @test_throws DimensionMismatch DirectionalDerivativeFunctional(X, [1.0])
    @test_throws DimensionMismatch DirectionalDerivativeFunctional(X, X[1:1])
    @test_throws DimensionMismatch DirectionalDerivativeFunctional(X, [[1.0], [1.0, 0.0]])
    @test_throws DimensionMismatch DirectionalDerivativeFunctional([[1.0], [1.0, 0.0]], X)
    @test_throws ArgumentError DirectionalDerivativeFunctional(X, [NaN, 0.0])
    @test_throws ArgumentError DirectionalDerivativeFunctional(empty(X), [1.0, 0.0])
end

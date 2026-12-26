using FunctionalGPs: _radial_terms, _radial_sum

@testset "Cartesian partials of a Gaussian profile" begin
    # D^m exp(-r²/2) = (-1)^m exp(-r²/2). Compare the radial expansion
    # against separate univariate Hermite polynomials along each axis.
    gaussian(n, m, count) = r -> Float64(count) * (-1)^m * r^(2m - n) * exp(-r^2 / 2)
    terms = _radial_terms(gaussian, (4, 3, 2))
    x, y, z = (0.25, 0.7, -0.5)
    r = hypot(x, y, z)
    u = (x, y, z) ./ r
    @test _radial_sum(terms, r, u) ≈
        (x^4 - 6x^2 + 3) * (3y - y^3) * (z^2 - 1) * exp(-r^2 / 2)
    @test _radial_sum(terms, 0.0, (0.0, 0.0, 0.0)) == 0
    @test _radial_sum(_radial_terms(gaussian, (4, 2)), 0.0, (0.0, 0.0)) == -3
end

# Repeated central differences of the original radial polynomial, perturbing
# x and y separately. Extra precision absorbs the h^(-10) cancellation.
function _matern_difference(p, a, b, x, y, scales)
    return setprecision(BigFloat, 1024) do
        h = BigFloat(2)^(-60)
        poly = HalfIntegerMaternKernel(p, ones(length(x))).poly
        idx = (a..., b...)
        acc = zero(h)
        for shifts in CartesianIndices(map(n -> 0:n, idx))
            w = prod(i -> (-1)^shifts[i] * binomial(idx[i], shifts[i]), eachindex(idx))
            steps = (idx .- 2 .* Tuple(shifts)) .* (h / 2)
            left = x .+ steps[1:length(x)]
            right = y .+ steps[(length(x) + 1):end]
            r = sqrt((2p + 1) * sum(abs2, scales .* (left - right)))
            acc += w * exp(-r) * poly(r)
        end
        acc / h^sum(idx)
    end
end

@testset "High-order radial Matérn observations" begin
    for (p, a, b) in (
            (3, (2, 1), (0, 3)),
            (3, (1, 1, 1), (2, 0, 0)),
            (4, (4, 0), (0, 4)),
            (4, (2, 1, 1), (1, 2, 1)),
            (5, (2, 3), (4, 1)),
            (5, (3, 1, 1), (1, 2, 1)),
        )
        d = length(a)
        x = [0.125, -0.25, 0.375][1:d]
        y = [0.5, 0.125, -0.125][1:d]
        scales = [1.25, 0.75, 1.5][1:d]
        ref = _matern_difference(p, a, b, x, y, scales)
        A, B = PartialDerivative(a), PartialDerivative(b)
        generic = MaternKernel(; ν = p + 0.5) ∘ ARDTransform(scales)
        custom = HalfIntegerMaternKernel(p, inv.(scales))
        for k in (generic, custom)
            dk = A(B(k); arg = 1)
            @test dk(x, y) ≈ ref rtol = 1.0e-11
            @test B(A(k); arg = 1)(y, x) ≈ ref rtol = 1.0e-11
            @test dk(BigFloat.(x), BigFloat.(y)) ≈ ref rtol = 1.0e-30
            @test_throws ArgumentError PartialDerivative(ntuple(_ -> 1, d))(dk; arg = 1)
        end
        if p == 3 && isdefined(KernelFunctions, :Matern72Kernel)
            k = KernelFunctions.Matern72Kernel() ∘ ARDTransform(scales)
            @test A(B(k); arg = 1)(x, y) ≈ ref rtol = 1.0e-11
        end
    end

    # Along a coordinate axis these are ordinary 1D derivatives. At maximum
    # order the on-axis variance is c^(2p). (39)!! already exceeds Int64.
    for p in (3, 4, 5, 20)
        k = MaternKernel(; ν = p + 0.5) ∘ ScaleTransform(1.25)
        op = PartialDerivative((p, 0))
        K = op(op(k); arg = 1)
        ref = FunctionalGPs.derivative(k, p, p)
        origin = zeros(2)
        variance = ((2p + 1) * 1.25^2)^p
        @test K(origin, origin) ≈ variance
        @test K(origin, [1.0e-180, 0.0]) ≈ variance
        @test K(origin, [0.1, 0.0]) ≈ ref(0.0, 0.1) rtol = 1.0e-9
        @test_throws ArgumentError PartialDerivative((1, 0))(K)
        @test_throws ArgumentError PartialDerivative((1, 0))(K; arg = 1)
        @test_throws ArgumentError PartialDerivative((p, 1))(k)
    end

    # Resolve a nonzero seventh partial even when the squared radius underflows.
    k = HalfIntegerMaternKernel(4, [1.0, 1.0])
    dx = PartialDerivative((1, 0))
    xxy = PartialDerivative((2, 1))
    D = PartialDerivative((3, 1))
    chained = dx(xxy(D(k); arg = 1); arg = 1)
    @test chained([0.3, 0.2], zeros(2)) ≈ D(D(k); arg = 1)([0.3, 0.2], zeros(2))
    @test chained(zeros(2), zeros(2)) ≈ 9^4 / 7
    @test xxy(D(k); arg = 1)(zeros(2), zeros(2)) == 0
    @test xxy(D(k); arg = 1)([1.0e-180, 0.0], zeros(2)) ≈ 1.0e-180 * 9^4 / 7
    @test D(xxy(k); arg = 1)([1.0e-180, 0.0], zeros(2)) ≈ -1.0e-180 * 9^4 / 7
    @test_throws ArgumentError dx(chained)
    @test_throws ArgumentError dx(chained; arg = 1)
    @test_throws ArgumentError PartialDerivative((2, 3))(k)
    @test_throws ArgumentError PartialDerivative((1, -1))(k)
    @test PartialDerivative((0, 0))(Matern12Kernel()) isa Matern12Kernel

    # Mixed 3D observations from a fifth-order differentiable process.
    X = [[-0.1, 0.3, 0.5], [0.2, 0.5, 0.8], [-0.1, -0.5, 0.7]]
    δ = EvaluationFunctional(X)
    D5 = PartialDerivative((2, 1, 2))
    k5 = HalfIntegerMaternKernel(5, [0.8, 1.2, 1.5])
    obs = StackedLinearFunctional(δ, δ ∘ D5, δ ∘ PartialDerivative((1, 2, 1)))
    joint = Matrix(obs(obs(k5)))
    @test joint ≈ joint'
    @test minimum(eigvals(Symmetric(joint))) > -1.0e-9
    @test kernelmatrix(D5(D5(k5); arg = 1), X) isa CovarianceMatrix

    function variance_at(s)
        kernel = MaternKernel(; ν = 4.5) ∘ ARDTransform([s, 1.25])
        return D(D(kernel); arg = 1)(zeros(2), zeros(2))
    end
    @test ForwardDiff.derivative(variance_at, 0.75) ≈ 6 * 0.75^5 * 1.25^2 * 9^4 / 7
end

@testset "Biharmonic functional on the disk" begin
    X = [[-0.4, 0.1], [0.2, 0.5], [0.1, -0.3]]
    Y = [[cos(t), sin(t)] for t in (0.0, 0.8, 2.4, 4.7)]
    k = HalfIntegerMaternKernel(4, [1.0, 1.0])
    Δ² = PartialDerivative((4, 0)) + 2 * PartialDerivative((2, 2)) + PartialDerivative((0, 4))
    L = EvaluationFunctional(X) ∘ Δ²
    B = DirectionalDerivativeFunctional(Y, Y)
    fg = FunctionalGaussian(GP(k); values = EvaluationFunctional(X), interior = L, boundary = B)
    K = Matrix(cov(fg))
    @test K ≈ K'
    @test minimum(eigvals(Symmetric(K))) > -1.0e-9
    A = cov(fg, :interior)
    C = cov(fg, :interior, :values)
    N = cov(fg, :interior, :boundary)
    @test A isa CovarianceMatrix
    @test C isa CovarianceMatrix
    @test N isa CovarianceMatrix
    @test diag(A) ≈ fill(9^4 * (2 * 4 * 6 * 8) / (7 * 5 * 3), 3)
    @test diag(C) ≈ fill(9^2 * (2 * 4) / (7 * 5), 3)
    @test N[1, 2] ≈ cov(fg, :boundary, :interior)[2, 1]
    @test A * [0.2, 0.4, 1.0] ≈ Matrix(A) * [0.2, 0.4, 1.0]
    @test N * ones(4) ≈ Matrix(N) * ones(4)

    partials = (((4, 0), 1), ((2, 2), 2), ((0, 4), 1))
    @test A[1, 2] ≈ sum(
        wa * wb * _matern_difference(4, a, b, X[1], X[2], ones(2))
            for (a, wa) in partials, (b, wb) in partials
    ) rtol = 1.0e-11
    @test C[1, 2] ≈ sum(
        wa * _matern_difference(4, a, (0, 0), X[1], X[2], ones(2))
            for (a, wa) in partials
    ) rtol = 1.0e-11
    R = [0.6 -0.8; 0.8 0.6]
    rotated = EvaluationFunctional(Ref(R) .* X) ∘ Δ²
    @test Matrix(rotated(rotated(k))) ≈ Matrix(A)
    @test Matrix(rotated(DirectionalDerivativeFunctional(Ref(R) .* Y, Ref(R) .* Y)(k))) ≈ Matrix(N)
end

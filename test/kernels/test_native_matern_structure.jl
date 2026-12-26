using FunctionalGPs: StationaryKernelMatrix, SignedStationaryKernelMatrix
using KernelFunctions: Matern52Kernel, with_lengthscale
using ToeplitzMatrices: SymmetricToeplitz
using ForwardDiff

@testset "Native Matérn lazy covariance access" begin
    k = with_lengthscale(Matern52Kernel(), 0.7)
    custom = HalfIntegerMaternKernel(2, [0.7])
    X = [-0.2, 0.0, 0.3, 0.3, 0.9]
    Y = [0.3, 0.5, 1.1]
    rows, cols = [4, 1, 3], [2, 1]
    grid = range(0.0, 1.0; length = 6)

    for (n, m) in ((0, 0), (1, 0), (1, 1), (2, 1), (2, 2))
        dk = FunctionalGPs.derivative(k, n, m)
        dc = FunctionalGPs.derivative(custom, n, m)
        K = kernel_evaluate_evaluate(dk, X, Y)
        reference = kernelmatrix(dc, X, Y)
        structure = isodd(n + m) ? SignedStationaryKernelMatrix : StationaryKernelMatrix
        @test K isa structure
        @test K[3, 1] ≈ reference[3, 1] # Coincident inputs in a cross-covariance.
        @test K[1, 3] ≈ reference[1, 3]
        @test K[rows, cols] ≈ reference[rows, cols]

        Kself = kernel_evaluate_evaluate(dk, X)
        reference_self = kernelmatrix(dc, X)
        @test Kself isa structure
        @test Kself[rows, rows] ≈ reference_self[rows, rows]
        @test Kself[4, 3] ≈ reference_self[4, 3] # Duplicate points off the diagonal.
        if iseven(n + m)
            @test kernel_evaluate_evaluate(dk, grid) isa SymmetricToeplitz
        end
    end

    domains = [Interval(-0.2, 0.3), Interval(0.3, 0.8), Interval(0.6, 1.0)]
    other_domains = [Interval(0.0, 0.4), Interval(0.5, 0.9)]
    ∫ = VectorizedLebesgueIntegral(domains)
    other_integral = VectorizedLebesgueIntegral(other_domains)
    δ = EvaluationFunctional(X)
    dx = PartialDerivative((1,))

    @test kernel_integrate_evaluate(k, domains, X) isa CovarianceMatrix
    @test kernel_integrate_integrate(k, domains, other_domains) isa CovarianceMatrix
    # Construction and selected-entry access only; dense matrices below are
    # small independent custom-kernel references, never the object under test.
    for (left, right) in ((δ, ∫), (∫, δ), (∫, other_integral), (δ ∘ dx, ∫), (∫ ∘ dx, ∫ ∘ dx))
        K = left(right(k))
        reference = Matrix(left(right(custom)))
        @test !(K isa Matrix)
        @test K[1, 2] ≈ reference[1, 2]
        @test K[[2, 1], [2, 1]] ≈ reference[[2, 1], [2, 1]]
    end

    # Downstream consumers may request derivative entries directly instead of
    # constructing a matrix. Coincident-entry lengthscale gradients must be safe.
    for make_kernel in (
            ℓ -> with_lengthscale(Matern52Kernel(), ℓ),
            ℓ -> HalfIntegerMaternKernel(2, [ℓ]),
        )
        for (orders, expected) in (((1, 0), 0.0), ((1, 1), -10 / (3 * 0.6^3)), ((2, 2), -100 / 0.6^5))
            entry(ℓ) = FunctionalGPs.derivative(make_kernel(ℓ), orders...)(0.3, 0.3)
            @test ForwardDiff.derivative(entry, 0.6) ≈ expected
        end
    end
end

@testset "Matérn translations, smoothness and coordinate representations" begin
    k = with_lengthscale(Matern52Kernel(), 0.7)
    X = [0.0, 0.25, 0.75]
    Z = X .+ 1.0e9
    for kernel in (k, FunctionalGPs.derivative(k, 1, 0), FunctionalGPs.derivative(k, 1, 1))
        C = kernel_evaluate_evaluate(kernel, Z)
        ref = [kernel(x, y) for x in X, y in X]
        @test C[1, 2] ≈ ref[1, 2] atol = 2.0e-6
        @test C[[3, 1], [1, 2]] ≈ ref[[3, 1], [1, 2]] atol = 2.0e-6
        @test Matrix(C) ≈ ref atol = 2.0e-6
        @test C * ones(3) ≈ ref * ones(3) atol = 3.0e-6
    end

    E = EvaluationFunctional(X)
    H = EvaluationFunctional([[x] for x in X])
    Q = VectorizedLebesgueIntegral([Interval(0.0, 0.3), Interval(0.3, 0.8)])
    @test Matrix(Q(H(k))) ≈ Matrix(Q(E(k)))
    @test Matrix(H(Q(k))) ≈ Matrix(E(Q(k)))
    @test_throws ArgumentError Q(EvaluationFunctional([[0.0, 0.2]])(k))

    # The half-integer polynomial exceeds Int64 denominators at these orders.
    smooth = MaternKernel(; ν = 20.5)
    @test Matrix(E(E(smooth))) ≈ kernelmatrix(smooth, X)
    @test FunctionalGPs.derivative(smooth, 1, 1)(0.0, 0.0) ≈ 41 / 39

    jittered = StationaryKernelMatrix(reshape(X, :, 1), exp; jitter = 0.1)
    rows, cols = [3, 1, 1], [1, 2, 3]
    @test jittered[rows, cols] ≈ Matrix(jittered)[rows, cols]
end

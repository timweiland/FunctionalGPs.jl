using KernelFunctions: Matern12Kernel, Matern32Kernel, Matern52Kernel, MaternKernel,
    ScaleTransform, ARDTransform, with_lengthscale, kernelmatrix_diag
using Distances: Euclidean, SqEuclidean, WeightedEuclidean
using ForwardDiff
using QuadGK
using LinearAlgebra

@testset "Native Matérn analytic operations" begin
    kernels = [(Matern12Kernel(), 0), (Matern32Kernel(), 1), (Matern52Kernel(), 2)]
    if isdefined(KernelFunctions, :Matern72Kernel)
        push!(kernels, (KernelFunctions.Matern72Kernel(), 3))
    end
    append!(kernels, [(MaternKernel(; ν = p + 0.5), p) for p in 0:4])
    X = [-0.2, 0.0, 0.3, 0.3, 0.8]
    Y = [0.0, 0.4, 1.0]
    grid = range(-0.2, 0.8; length = 6)
    domains = [Interval(-0.2, 0.3), Interval(0.3, 0.8)]
    other_domains = [Interval(0.0, 0.5), Interval(0.8, 1.1)]
    ∫ = VectorizedLebesgueIntegral(domains)
    δ = EvaluationFunctional(X)

    @testset "$(typeof(base)), scale $s" for (base, p) in kernels, s in (1.0, 1.7)
        k = s == 1 ? base : with_lengthscale(base, inv(s))
        custom = HalfIntegerMaternKernel(p, [inv(s)])
        ard = base ∘ ARDTransform([s])
        @test FunctionalGPs.derivative(k, 0, 0) === k
        @test Matrix(δ(δ(k))) ≈ kernelmatrix(custom, X)
        @test Matrix(kernel_evaluate_evaluate(k, grid)) ≈ kernelmatrix(custom, grid)
        @test Matrix(kernel_evaluate_evaluate(k, X, Y)) ≈ kernelmatrix(custom, X, Y)
        @test kernelmatrix(k, [[x] for x in X]) ≈ kernelmatrix(custom, X)

        @test Matrix(kernel_integrate_evaluate(k, domains, X)) ≈
            Matrix(kernel_integrate_evaluate(custom, domains, X))
        @test Matrix(kernel_integrate_integrate(k, domains)) ≈
            Matrix(kernel_integrate_integrate(custom, domains))
        @test Matrix(kernel_integrate_integrate(k, domains, other_domains)) ≈
            Matrix(kernel_integrate_integrate(custom, domains, other_domains))
        @test Matrix(∫(∫(k))) ≈ Matrix(∫(∫(custom)))
        @test Matrix(δ(∫(ard))) ≈ Matrix(δ(∫(custom)))
        @test Matrix(∫(∫(ard))) ≈ Matrix(∫(∫(custom)))

        # Independent numerical integration, including a point on each endpoint.
        KI = Matrix(kernel_integrate_evaluate(k, domains, X))
        for (i, domain) in enumerate(domains), (j, x) in enumerate(X)
            split = sort(unique([domain.lower, clamp(x, domain.lower, domain.upper), domain.upper]))
            expected = quadgk(t -> k(t, x), split...; rtol = 1.0e-10)[1]
            @test KI[i, j] ≈ expected atol = 1.0e-10
        end

        @testset "Derivative ($n, $m)" for n in 0:p, m in 0:p
            n + m == 0 && continue
            dk = FunctionalGPs.derivative(k, n, m)
            dc = FunctionalGPs.derivative(custom, n, m)
            da = FunctionalGPs.derivative(ard, n, m)
            @test dk.original_kernel === k
            @test dk(0.2, 0.7) ≈ dc(0.2, 0.7)
            @test dk([0.2], [0.7]) ≈ dc(0.2, 0.7)
            @test da(0.2, 0.7) ≈ dc(0.2, 0.7)
            @test dk(0.3, 0.3) ≈ dc(0.3, 0.3)
            @test isfinite(dk(0.3, 0.3))
            if isodd(n + m)
                @test iszero(dk(0.3, 0.3))
            end
            @test kernelmatrix_diag(dk, X) ≈ kernelmatrix_diag(dc, X)
            @test Matrix(kernel_evaluate_evaluate(dk, X)) ≈ kernelmatrix(dc, X)
            @test Matrix(kernel_evaluate_evaluate(dk, X, Y)) ≈ kernelmatrix(dc, X, Y)
            @test Matrix(kernel_evaluate_evaluate(dk, grid)) ≈ kernelmatrix(dc, grid)
            @test Matrix(kernelmatrix(∫(dk; arg = 1), X)) ≈ Matrix(kernelmatrix(∫(dc; arg = 1), X))
        end

        # Smoothness is a per-observation constraint, not just a bound on n + m.
        for kernel in (k, custom, ard)
            @test_throws ArgumentError FunctionalGPs.derivative(kernel, p + 1, p)
            @test_throws ArgumentError FunctionalGPs.derivative(kernel, p, p + 1)
            @test_throws ArgumentError FunctionalGPs.derivative(kernel, -1, 0)
            @test_throws ArgumentError PartialDerivative((p + 1,))(kernel)
        end
        if p > 0
            dk = FunctionalGPs.derivative(k, 1, 0)
            chained = FunctionalGPs.derivative(dk, p - 1, p)
            @test chained(0.3, 0.3) ≈ FunctionalGPs.derivative(custom, p, p)(0.3, 0.3)
            @test_throws ArgumentError PartialDerivative((p,))(dk; arg = 1)
            @test_throws ArgumentError PartialDerivative((p,))(PartialDerivative((1,))(k); arg = 2)
            @test_throws ArgumentError FunctionalGPs.derivative(dk, -1, 0)
        end
    end
end

@testset "Native Matérn mixed observations" begin
    domains = [Interval(-0.2, 0.3), Interval(0.3, 0.8)]
    X = [-0.2, 0.0, 0.3, 0.8]
    δ = EvaluationFunctional(X)
    ∫ = VectorizedLebesgueIntegral(domains)
    dx = PartialDerivative((1,))
    for (base, p) in ((Matern32Kernel(), 1), (Matern52Kernel(), 2))
        ℓ = 0.6
        k = with_lengthscale(base, ℓ)
        custom = HalfIntegerMaternKernel(p, [ℓ])
        obs = StackedLinearFunctional([δ, δ ∘ dx, ∫])
        K = Matrix(obs(obs(k)))
        @test K ≈ Matrix(obs(obs(custom)))
        @test K ≈ K'
        @test minimum(eigvals(Symmetric(K))) > -1.0e-9
        @test FunctionalGPs.derivative(k, 1, 1)(0.3, 0.3) ≈
            (2p + 1) / ((2p - 1) * ℓ^2)

        fv = ∫ ∘ dx
        @test Matrix(fv(fv(k))) ≈ Matrix(fv(fv(custom)))
        for derivative_arg in (1, 2), integral_arg in (1, 2)
            dk = dx(k; arg = derivative_arg)
            actual = kernelmatrix(∫(dk; arg = integral_arg), X)
            expected = [
                quadgk(
                    t -> integral_arg == 1 ? dk(t, x) : dk(x, t),
                    sort(unique([d.lower, clamp(x, d.lower, d.upper), d.upper]))...;
                    rtol = 1.0e-10,
                )[1] for d in domains, x in X
            ]
            @test Matrix(actual) ≈ (integral_arg == 1 ? expected : expected') atol = 1.0e-10
        end
    end

    # Lengthscale AD must flow through the analytic representation and FTC path.
    for observation in (δ, EvaluationFunctional([[x] for x in X]), ∫, δ ∘ dx, ∫ ∘ dx)
        native_sum(ℓ) = sum(Matrix(observation(observation(with_lengthscale(Matern52Kernel(), ℓ)))))
        # Use scalar coordinates for the custom reference's AD-safe lazy path.
        reference = observation isa EvaluationFunctional ? δ : observation
        custom_sum(ℓ) = sum(Matrix(reference(reference(HalfIntegerMaternKernel(2, [ℓ])))))
        @test ForwardDiff.derivative(native_sum, 0.6) ≈ ForwardDiff.derivative(custom_sum, 0.6)
    end
end

@testset "Native Matérn preserves metrics and dimensions" begin
    X = [[0.0, 0.0], [0.2, 0.7], [0.8, 0.3]]
    boxes = [Interval(0.0, 0.4)] ⊗ [Interval(0.1, 0.6)]
    ∫box = VectorizedLebesgueIntegral(boxes)
    ∫ = VectorizedLebesgueIntegral([Interval(0.0, 0.4)])
    k = with_lengthscale(Matern52Kernel(), 0.7)
    product = k ⊗ k
    custom = HalfIntegerMaternKernel(2, [0.7, 0.7])
    for radial in (k, Matern52Kernel() ∘ ARDTransform([1 / 0.7, 1 / 0.7]))
        @test Matrix(kernel_evaluate_evaluate(radial, X)) ≈ kernelmatrix(custom, X)
        @test !(kernelmatrix(radial, X) ≈ kernel_evaluate_evaluate(product, X))
        @test kernelmatrix(PartialDerivative((1, 0))(radial), X) ≈
            kernelmatrix(PartialDerivative((1, 0))(custom), X)
        @test_throws ArgumentError ∫box(radial)
        @test FunctionalGPs.derivative(radial, 0, 0) === radial
    end
    # An explicitly separable kernel supports multidimensional mixed operations.
    custom_product = HalfIntegerMaternKernel(2, [0.7]) ⊗ HalfIntegerMaternKernel(2, [0.7])
    dx = PartialDerivative((1, 0))
    @test kernel_evaluate_evaluate(dx(product), X) ≈ kernel_evaluate_evaluate(dx(custom_product), X)
    @test Matrix(∫box(∫box(product))) ≈ Matrix(∫box(∫box(custom_product)))

    for metric in (SqEuclidean(), WeightedEuclidean([2.0, 3.0]))
        radial = Matern52Kernel(; metric = metric) ∘ ScaleTransform(1.3)
        @test Matrix(kernel_evaluate_evaluate(radial, X)) ≈ kernelmatrix(radial, X)
        @test_throws ArgumentError FunctionalGPs.derivative(radial, 1, 0)
        @test_throws ArgumentError Matrix(∫(∫(radial)))
    end
    for unsupported in (
            MaternKernel(; ν = 1.2),
            Matern52Kernel() ∘ ARDTransform([1.0, 2.0]),
            (Matern52Kernel() ∘ ScaleTransform(s) for s in (0.0, -1.0, Inf, NaN))...,
        )
        @test_throws ArgumentError FunctionalGPs.derivative(unsupported, 1, 0)
        @test_throws ArgumentError Matrix(∫(∫(unsupported)))
    end
    for orders in ((1, 0), (1, 1))
        dk = FunctionalGPs.derivative(k, orders...)
        @test_throws ArgumentError dk(X[1], X[2])
        @test_throws ArgumentError kernel_evaluate_evaluate(dk, X)
        error_type = isodd(sum(orders)) ? ArgumentError : DimensionMismatch
        @test_throws error_type kernel_evaluate_evaluate(dk, permutedims(reduce(hcat, X)))
    end
end

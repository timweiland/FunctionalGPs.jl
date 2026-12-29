using FunctionalGPs
using KernelFunctions: KernelTensorProduct, Matern32Kernel, Matern52Kernel, SqExponentialKernel, with_lengthscale
using LinearAlgebra
using ForwardDiff
using QuadGK

@testset "Tensor Matérn segment and triangle integrals" begin
    # Integrate the actual kernel factors directly. Split the inner integral
    # at coordinate crossings to keep the numerical reference accurate.
    function point_reference(k, edge, x, w)
        local a, b = edge
        v = b - a
        crossings = [(x[i] - a[i]) / v[i] for i in eachindex(v) if !iszero(v[i])]
        cuts = sort(unique([0.0; filter(t -> 0 < t < 1, crossings); 1.0]))
        return norm(v) * first(quadgk(t -> evalpoly(t, w) * k(a + t * v, x), cuts...; atol = 1.0e-13, rtol = 1.0e-12))
    end

    edge = ([0.0, 0.0], [1.0, 1.0])
    crossing = ([0.0, 1.0], [1.0, 0.0])
    w, r = (1.0, -0.8), (-0.2, 0.3, 1.0)
    k = HalfIntegerMaternKernel(1, 0.3) ⊗ with_lengthscale(Matern52Kernel(), 0.5)
    for other in (edge, crossing, ([0.0, 0.1], [1.0, 1.1 + 1.0e-13]), ([0.1, -0.1], [0.8, 1.3]))
        a, b = other
        pt = FunctionalGPs.segment_point(k, edge, a; weight = w)
        @test pt ≈ point_reference(k, edge, a, w) atol = 1.0e-12
        f(t) = evalpoly(t, r) * point_reference(k, edge, a + t * (b - a), w)
        ref = norm(b - a) * first(quadgk(f, 0.0, 0.5, 1.0; atol = 2.0e-12, rtol = 2.0e-11))
        pair = FunctionalGPs.segment_pair(k, edge, other; weight = w, other_weight = r)
        @test pair ≈ ref atol = 1.0e-11
        @test pair ≈ FunctionalGPs.segment_pair(k, other, edge; weight = r, other_weight = w) atol = 1.0e-13
        @test FunctionalGPs.segment_pair(k, edge, other) ≈ FunctionalGPs.segment_pair(k, reverse(edge), other)
    end

    # A direct area integral in 3D. The sloped triangle spans a plane that
    # does not coincide with any coordinate plane.
    a, b, c = [0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.5, 1.0]
    x = [0.2, 0.4, 0.3]
    kernel = KernelTensorProduct([HalfIntegerMaternKernel(1, [0.25]) for _ in 1:3])
    function slice(s)
        o = a + s * (b - a)
        edge_s = (o, o + (1 - s) * (c - a))
        return s * point_reference(kernel, edge_s, x, (1.0,)) / norm(c - a)
    end
    ref = norm(cross(b - a, c - a)) * first(quadgk(slice, 0.0, 0.2, 1.0; atol = 1.0e-12))
    triangle = FunctionalGPs.triangle_point(kernel, (a, b, c), x; weight = (0.0, 1.0))
    @test triangle ≈ ref atol = 2.0e-11
    @test triangle ≈ FunctionalGPs.triangle_point(kernel, (a, c, b), x; other_weight = (0.0, 1.0))
    @test iszero(FunctionalGPs.triangle_point(kernel, (a, a, b), x))
    @test iszero(FunctionalGPs.segment_point(kernel, (a, a), x))

    # The long-scale limit integrates a constant. The short-scale example
    # exercises the divided-difference recurrence with widely separated knots.
    function scaled_pair(ell)
        factor = HalfIntegerMaternKernel(1, ell)
        return FunctionalGPs.segment_pair(factor ⊗ factor, edge, crossing)
    end
    @test scaled_pair(1.0e12) ≈ 2.0
    @test scaled_pair(0.001) ≈ scaled_pair(big"0.001") rtol = 2.0e-12
    fd = (scaled_pair(0.4 + 1.0e-6) - scaled_pair(0.4 - 1.0e-6)) / 2.0e-6
    @test ForwardDiff.derivative(scaled_pair, 0.4) ≈ fd rtol = 1.0e-8
    @test_throws DimensionMismatch FunctionalGPs.segment_point(k, edge, x)
    @test_throws ArgumentError FunctionalGPs.segment_pair(k, edge, edge; weight = ())
    unsupported = Matern32Kernel() ⊗ SqExponentialKernel()
    @test_throws ArgumentError FunctionalGPs.segment_pair(unsupported, edge, edge)
end

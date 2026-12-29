using FunctionalGPs
using KernelFunctions: KernelTensorProduct
using LinearAlgebra
using ForwardDiff

@testset "Tensor Matérn triangle pairs" begin
    base = ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    crossing = ([0.1, -0.1, 0.2], [0.8, 0.4, -0.2], [-0.1, 0.75, 0.1])
    separate = ([1.2, 1.3, 1.2], [1.6, 1.9, 1.4], [1.1, 1.8, 1.9])
    ell = [0.26, 0.52, 0.35]
    kernel(p, e) = KernelTensorProduct([HalfIntegerMaternKernel(p, x) for x in e])
    k = kernel(1, ell)
    plan = FunctionalGPs.prepare_triangle_pair(k, base, crossing)
    value = FunctionalGPs.triangle_pair(k, plan)
    @test value ≈ FunctionalGPs.triangle_pair(k, reverse(crossing), base) rtol = 2.0e-12
    a, b, c = base
    h = (a + b) / 2
    pieces = ((a, h, c), (h, b, c))
    @test value ≈ sum(t -> FunctionalGPs.triangle_pair(k, t, crossing), pieces) rtol = 2.0e-12
    @test iszero(FunctionalGPs.triangle_pair(k, (a, a, b), base))
    @test_throws DimensionMismatch FunctionalGPs.triangle_pair(kernel(1, ell[1:2]), plan)

    # Integrate the overlap area of two parallel unit triangles against
    # their kernel. At a lag (x,y) the area is (1-|x|-|y|)^2/2 on same-sign
    # quadrants and (1-max(|x|,|y|))^2/2 on opposite-sign quadrants, cut at zero.
    function gauss(n)
        i = collect(1:(n - 1))
        g = eigen(SymTridiagonal(zeros(n), i ./ sqrt.(4i .^ 2 .- 1)))
        return collect(zip((g.values .+ 1) / 2, g.vectors[1, :] .^ 2))
    end
    function overlap(cov, z)
        q = gauss(28)
        f(x, y) = cov([x, y, z], zeros(3))
        return sum(
            w * v * u * (1 - u)^2 * (f(u * t, u * (1 - t)) + f(u, u * t) + f(u * t, u))
                for (u, w) in q for (t, v) in q
        )
    end
    for p in (0, 1, 2), z in (0.0, 0.1)
        cov = kernel(p, ell)
        other = map(x -> x + [0.0, 0.0, z], base)
        @test FunctionalGPs.triangle_pair(cov, base, other) ≈ overlap(cov, z) rtol = 3.0e-12
    end

    # Direct four-dimensional product quadrature away from all sign changes.
    function quadrature(face)
        q = gauss(12)
        x, y, z = face
        J = norm(cross(y - x, z - x))
        return [(x + s * (y - x) + t * (1 - s) * (z - x), J * (1 - s) * w * v) for (s, w) in q for (t, v) in q]
    end
    left, right = quadrature(crossing), quadrature(separate)
    cov = kernel(2, ell)
    ref = sum(u * v * cov(x, y) for (x, u) in left for (y, v) in right)
    @test FunctionalGPs.triangle_pair(cov, crossing, separate) ≈ ref rtol = 5.0e-12

    # Hyperparameters can change without recomputing the geometric cuts.
    f(scale) = FunctionalGPs.triangle_pair(kernel(2, ell .* scale), plan)
    fd = (f(1 + 1.0e-6) - f(1 - 1.0e-6)) / 2.0e-6
    @test ForwardDiff.derivative(f, 1.0) ≈ fd rtol = 1.0e-8

    # Normal fluxes on parallel triangles factor into a scalar normal
    # derivative and the two-dimensional integral of the remaining factors.
    dz = PartialDerivative((0, 0, 1))
    first_z = dz(k; arg = 1)
    both_z = dz(first_z; arg = 2)
    same = FunctionalGPs.prepare_triangle_pair(k, base, base)
    @test FunctionalGPs.triangle_pair(first_z, same) ≈ 0 atol = 1.0e-13
    expected = 3 / ell[3]^2 * FunctionalGPs.triangle_pair(k, same)
    @test FunctionalGPs.triangle_pair(both_z, same) ≈ expected rtol = 1.0e-12
    offset = map(x -> x + [0.0, 0.0, 0.2], base)
    deriv = FunctionalGPs.triangle_pair(first_z, base, offset)
    @test deriv > 0
    @test deriv ≈ -FunctionalGPs.triangle_pair(first_z, offset, base) rtol = 1.0e-12
end

using FunctionalGPs, LinearAlgebra
using QuadGK: quadgk

@testset "Compact kernel support cuts" begin
    u, v, z = [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], zeros(3)
    k = WendlandKernel(3, 1)
    # The lag square contains the entire support disk. At height h its
    # radial integral is 2π times the integral of r P(r) from h to one.
    for h in (0.0, 0.3, 0.95, 1.0, 1.05)
        w = [0.0, 0.0, h]
        t = max(0.0, 1 - h)
        mass = 2π * (t^5 - 1.5t^6 + 4t^7 / 7)
        @test FunctionalGPs.segment_pair(k, (-u, u), (w - v, w + v)) ≈ mass atol = 2.0e-14
        @test FunctionalGPs.triangle_point(k, (z, u, v), w) ≈ mass / 4 atol = 2.0e-14
    end
    @test FunctionalGPs.segment_point(k, (-u, u), z) ≈ 2 / 3 atol = 2.0e-14
    @test FunctionalGPs.segment_pair(k, (z, u / 2), (z, u / 2)) ≈ 11 / 21
    @test FunctionalGPs.segment_pair(k, (z, u), (v, v + u)) == 0
    @test FunctionalGPs.segment_pair(k, (u, u), (v, z)) == 0
    @test FunctionalGPs.triangle_point(k, (u, u, z), v) == 0
    @test FunctionalGPs.segment_pair(WendlandKernel(3, 1, [1.0, 0.25, 1.0]), (-u, u), (-v, v)) ≈ π / 28 atol = 2.0e-14
    @test_throws DimensionMismatch FunctionalGPs.segment_point(k, (u, v), [0.0])
    @test_throws ArgumentError FunctionalGPs.triangle_point(k, (z, u, v), [0.0, 0.0, NaN])
    @test_throws ArgumentError FunctionalGPs.segment_pair(WendlandKernel(3, 1, 0.0), (z, u), (z, v))
end

@testset "Compact kernel facets in three dimensions" begin
    a, b, c, d = [-0.5, -0.2, 0.3], [1.1, 0.1, -0.4], [0.2, 0.9, 0.4], [0.6, -0.8, -0.1]
    k = WendlandKernel(3, 1, [0.9, 1.3, 1.1])
    integrate(f) = first(quadgk(f, 0.0, 1.0; atol = 1.0e-10, rtol = 1.0e-10))
    for x in (a, (a + b) / 2, c, d)
        ref = norm(b - a) * integrate(t -> k(a + t * (b - a), x))
        @test FunctionalGPs.segment_point(k, (a, b), x) ≈ ref atol = 1.0e-9
    end
    for (x, y) in ((a, b), (a, c), (c, d), (a .+ 0.1, b .+ 0.1 + 1.0e-10 * d))
        pair = FunctionalGPs.segment_pair(k, (a, b), (x, y))
        ref = norm(y - x) * norm(b - a) * integrate(t -> integrate(s -> k(a + s * (b - a), x + t * (y - x))))
        @test pair ≈ ref atol = 1.0e-9
        @test pair ≈ FunctionalGPs.segment_pair(k, (y, x), (b, a)) atol = 1.0e-11
    end
    ref = norm(cross(b - a, c - a)) * integrate(t -> integrate(s -> (1 - t) * k(a + t * (b - a) + s * (1 - t) * (c - a), d)))
    @test FunctionalGPs.triangle_point(k, (a, b, c), d) ≈ ref atol = 1.0e-9
end

@testset "Compact polynomial facets with a constant kernel on its support" begin
    u, v, z = [2.0, 0.0], [0.0, 2.0], zeros(2)
    k = CompactPolynomialKernel(FunctionalGPs.Polynomial([1.0]), 1.0)
    @test FunctionalGPs.segment_pair(k, (-u, u), (-v, v)) ≈ π
    @test FunctionalGPs.triangle_point(k, (z, u, v), z) ≈ π / 4
    empty_kernel = CompactPolynomialKernel(zero(k.poly), 1.0)
    @test FunctionalGPs.segment_point(empty_kernel, (-u, u), z) == 0
end

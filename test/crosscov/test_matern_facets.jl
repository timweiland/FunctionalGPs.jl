using LinearAlgebra
using QuadGK

@testset "Radial Matérn segment and triangle integrals" begin
    a, b, c, d = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.2, 0.8, 0.2], [0.7, -0.5, 0.4]
    ell = [0.4, 0.5, 0.6]
    line = (a, b)
    # Reference integrals in physical coordinates, without the lag reduction.
    integrate(f) = first(quadgk(f, 0.0, 1.0; atol = 2.0e-13, rtol = 1.0e-12))
    function pair_ref(k, u, v)
        return norm(b - a) * norm(v - u) * integrate() do t
            integrate(s -> k(a + t * (b - a), u + s * (v - u)))
        end
    end
    for p in 0:2
        k = HalfIntegerMaternKernel(p, ell)
        point(x) = FunctionalGPs.segment_point(k, line, x)
        pair(u, v) = FunctionalGPs.segment_pair(k, line, (u, v))
        @test point(c) ≈ integrate(t -> k(t * b, c)) atol = 5.0e-12
        @test point(b / 2) ≈ integrate(t -> k(t * b, b / 2)) atol = 5.0e-12

        # On the diagonal, the kernel lag has a triangular density.
        diagonal = 2integrate(t -> (1 - t) * k(a, t * b))
        @test pair(a, b) ≈ diagonal atol = 5.0e-13
        @test pair(b, a) ≈ diagonal atol = 5.0e-13
        @test pair(a, b / 2) + pair(b / 2, b) ≈ diagonal atol = 5.0e-13
        for (u, v) in ((c, d), (c, c + b), (c, c + b + 1.0e-8 * d))
            @test pair(u, v) ≈ pair_ref(k, u, v) atol = 5.0e-12
            @test pair(u, v) ≈ FunctionalGPs.segment_pair(k, (v, u), (b, a)) atol = 5.0e-12
        end
        # Intersecting segments, with the closest point inside each line.
        e = [0.0, 1.0, 0.0]
        one_quadrant = pair_ref(k, a, e)
        @test FunctionalGPs.segment_pair(k, (-b, b), (-e, e)) ≈ 4one_quadrant atol = 1.0e-10
        for x in (a, d)
            ref = norm(cross(b - a, c - a)) * integrate() do t
                t * integrate(s -> k(a + t * (s * (b - a) + (1 - s) * (c - a)), x))
            end
            @test FunctionalGPs.triangle_point(k, (a, b, c), x) ≈ ref atol = 5.0e-12
            @test FunctionalGPs.triangle_point(k, (c, b, a), x) ≈ ref atol = 5.0e-12
        end
        @test pair(a, a) == 0
        @test FunctionalGPs.segment_point(k, (c, c), a) == 0
        @test FunctionalGPs.triangle_point(k, (a, b, 2b), d) == 0
    end
    k = HalfIntegerMaternKernel(1, ell)
    @test_throws ArgumentError FunctionalGPs.segment_point(k, line, a; atol = 0.0)
    @test_throws ArgumentError FunctionalGPs.segment_point(k, line, [0.0, Inf, 0.0])
    @test_throws DimensionMismatch FunctionalGPs.segment_pair(k, line, ([0.0], [1.0]))
    @test_throws ArgumentError FunctionalGPs.segment_point(HalfIntegerMaternKernel(3, ell), line, a)
end

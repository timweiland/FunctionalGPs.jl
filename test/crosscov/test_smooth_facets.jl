using FunctionalGPs: segment_point, segment_pair, triangle_point
using KernelFunctions: SqExponentialKernel, RationalQuadraticKernel, ARDTransform, ScaleTransform
using LinearAlgebra: norm, cross
using Distances: SqEuclidean, Cityblock
using QuadGK: quadgk
import ForwardDiff

# Integrate the supplied KernelFunctions kernel directly in physical coordinates.
function smooth_segment_ref(f, seg)
    a, b = seg
    val, _ = quadgk(t -> f(a + t * (b - a)), 0.0, 1.0; rtol = 2.0e-13)
    return norm(b - a) * val
end

function smooth_triangle_ref(f, tri)
    a, b, c = tri
    h(u) = first(quadgk(v -> f(a + u * (b - a) + v * (c - a)), 0.0, 1 - u; rtol = 2.0e-13))
    # Resolve the reference area even when the directions almost coincide.
    u, v, w = map(x -> BigFloat.(x), tri)
    return Float64(norm(cross(v - u, w - u))) * first(quadgk(h, 0.0, 1.0; rtol = 2.0e-13))
end

@testset "Smooth kernel segment and triangle integrals" begin
    a, b, c, d = [0.2, 0.3, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.3]
    for base in (SqExponentialKernel(), RationalQuadraticKernel())
        for k in (base, base ∘ ScaleTransform(2.5), base ∘ ARDTransform([0.3, 2.0, 1.0]))
            ref = smooth_segment_ref(x -> k(x, c), (a, b))
            @test segment_point(k, (a, b), c) ≈ ref rtol = 1.0e-11
            @test segment_point(k, (b, a), c) ≈ ref rtol = 1.0e-11
            for other in ((c, d), (a, c), (a, b), (b, a), (a + c, b + c), (a + c, b + c + 1.0e-8 * d))
                ref2 = smooth_segment_ref((a, b)) do x
                    smooth_segment_ref(y -> k(x, y), other)
                end
                @test segment_pair(k, (a, b), other) ≈ ref2 rtol = 1.0e-10
                @test segment_pair(k, other, (b, a)) ≈ ref2 rtol = 1.0e-10
            end
            for tri in ((a, b, c), (a, b, b + 1.0e-8 * c))
                ref3 = smooth_triangle_ref(x -> k(x, d), tri)
                @test triangle_point(k, tri, d) ≈ ref3 rtol = 1.0e-10
                @test triangle_point(k, reverse(tri), d) ≈ ref3 rtol = 1.0e-10
            end
            @test iszero(segment_point(k, (a, a), c))
            @test iszero(segment_pair(k, (a, b), (c, c)))
            @test iszero(triangle_point(k, (a, b, a), d))
        end

        # Check scale derivatives in both the parallel and oblique cases.
        for other in ((a, b), (c, d))
            f(s) = segment_pair(base ∘ ScaleTransform(s), (a, b), other)
            h = 1.0e-5
            fd = (f(1 + h) - f(1 - h)) / (2h)
            @test ForwardDiff.derivative(f, 1.0) ≈ fd rtol = 1.0e-7
        end
    end

    # A narrow intersection can lie between the initial quadrature nodes.
    se = SqExponentialKernel()
    left = ([-400.0, 0.0], [700.0, 0.0])
    right = ([0.0, -81.0], [0.0, 60.0])
    @test segment_pair(se, left, right) ≈ 2π rtol = 1.0e-12
    @test triangle_point(se, ([-400.0, -60.0], [700.0, -60.0], [0.0, 81.0]), zeros(2)) ≈ 2π rtol = 1.0e-12

    @test_throws ArgumentError segment_point(SqExponentialKernel(; metric = SqEuclidean()), (a, b), c)
    @test_throws ArgumentError segment_pair(RationalQuadraticKernel(; metric = Cityblock()), (a, b), (c, d))
    @test_throws ArgumentError triangle_point(RationalQuadraticKernel(; α = 1.0), (a, b, c), d)
    @test_throws ArgumentError segment_pair(se, left, right; atol = -1.0)
    @test_throws ArgumentError segment_point(se ∘ ScaleTransform(0.0), (a, b), c)
    @test_throws DimensionMismatch segment_point(se ∘ ARDTransform([1.0]), (a, b), c)
    @test_throws DimensionMismatch segment_pair(se, (a, b), (c, [1.0, 0.0]))
end

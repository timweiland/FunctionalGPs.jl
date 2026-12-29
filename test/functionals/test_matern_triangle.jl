using SparseArrays: nnz
using QuadGK: quadgk
function triangle_reference_moment(degree, m)
    root3 = sqrt(3.0)
    vertices = ([0.0, 0.0], [1.0, 0.0], [0.5, root3 / 2])
    rule = FunctionalGPs._triangle_nodes(degree)
    nodes = [x * vertices[2] + y * vertices[3] for (x, y, w) in rule]
    weights = last.(rule)
    function edge(x, a, b)
        return first(quadgk(t -> norm((1 - t) * a + t * b - x)^m, 0.0, 1.0; rtol = 2.0e-13))
    end
    # Six congruent sectors of the displacement hexagon. At radial
    # fraction t the triangle overlap is (1-t)^2 times the full area.
    ii = 24 * edge(vertices...) / ((m + 2) * (m + 3) * (m + 4))
    # Three wedges meeting at each node, weighted by area fractions.
    iq = 0.0
    for (x, (s, t, w)) in zip(nodes, rule)
        for (i, u) in enumerate((1 - s - t, s, t))
            a, b = vertices[mod1(i + 1, 3)], vertices[mod1(i + 2, 3)]
            iq += 2 * w * u * edge(x, a, b) / (m + 2)
        end
    end
    qq = sum(w * v * norm(x - y)^m for (x, w) in zip(nodes, weights), (y, v) in zip(nodes, weights))
    c = m == 3 ? sqrt(3.0) : -5.0^2.5 / 45
    return sqrt(c * (ii - 2iq + qq))
end

@testset "TriangleIntegral Matérn constants" begin
    for (degree, c3, c5) in FunctionalGPs._matern_triangle_errors
        for (m, upper) in ((3, c3), (5, c5))
            isfinite(upper) || continue
            c = triangle_reference_moment(degree, m)
            @test c <= upper <= c + 1.0e-6
        end
    end
end

@testset "TriangleIntegral automatic degree" begin
    a, b, c = zeros(3), [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
    k = HalfIntegerMaternKernel(2, ones(3))
    faces = [(a, b, c), (a, b / 10, c / 10)]
    L = TriangleIntegral(k, faces; average = true)
    @test output_shape(L) == (2,)
    @test L(AbstractGPs.ConstMean(1.0)) ≈ ones(2)
    @test nnz(L.W[1, :]) > nnz(L.W[2, :])
    @test isposdef(Symmetric(Matrix(L(L(k)))))
    @test length(TriangleIntegral(k, a, b, c; tol = 1.0e-4).linfctl.X) > length(TriangleIntegral(k, a, b, c).linfctl.X)
    @test only(TriangleIntegral(k, a, b, c; tol = 1.0e-4)(AbstractGPs.CustomMean(x -> x[1]^2))) ≈ 1 / 12
    @test_throws ArgumentError TriangleIntegral(k, a, b, c; tol = 1.0e-7, maxdepth = 0)
    @test_throws ArgumentError TriangleIntegral(k, a, b, c; tol = NaN)
    @test_throws ArgumentError TriangleIntegral(k, a, b, c; maxdepth = -1)
    @test_throws ArgumentError TriangleIntegral(k, a, a, b)
    @test_throws ArgumentError TriangleIntegral(HalfIntegerMaternKernel(0, ones(3)), a, b, c)
    @test_throws DimensionMismatch TriangleIntegral(k, [0, 0], [1, 0], [0, 1])

    # The SD of the difference from a second rule is at most the sum of
    # their budgets. Use an independently specified high-degree rule on
    # a small face, with the corresponding reference bound.
    for p in (1, 2), scales in ([1.0, 1.0, 1.0], [1.2, 0.65, 0.8])
        K = HalfIntegerMaternKernel(p, scales)
        T = (a, b / 5, [0.1, 0.15, 0.03])
        ref = TriangleIntegral(T...; degree = 16, average = true)
        ref_error = FunctionalGPs._triangle_error_factor(T, scales, p) * last(FunctionalGPs._matern_triangle_errors)[p + 1]
        for tol in (0.01, 0.003, 0.001)
            Q = TriangleIntegral(K, T...; tol, average = true)
            err2 = only(Q(Q(K))) + only(ref(ref(K))) - 2only(Q(ref(K)))
            @test -1.0e-13 <= err2 <= (tol + ref_error)^2
        end
    end
end

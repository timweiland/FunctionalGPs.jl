using LinearAlgebra
using FunctionalGPs: triangle_flux_point, triangle_flux_pair, HalfIntegerMaternKernel

module TriangleFluxReference
    using QuadGK: gauss
    using LinearAlgebra
    function rule01(n)
        t, w = gauss(n, 0.0, 1.0)
        return collect(zip(t, w))
    end

    jac(A) = norm(cross(A[2] - A[1], A[3] - A[1]))
    normal(A) = normalize(cross(A[2] - A[1], A[3] - A[1]))
    function direct_rule(A, n)
        g = rule01(n)
        a, b, c = A
        return [
            (Tuple(a + s * (b - a) + (1 - s) * t * (c - a)), p * q * (1 - s) * jac(A))
                for (s, p) in g for (t, q) in g
        ]
    end

    # Independent differentiated kernels in physical coordinates. y is a point
    # when m === nothing, otherwise it lies on the right-hand triangle.
    function direct_k(lag, l, n, m, p)
        z = l .* lag
        r = sqrt(sum(lag .* z))
        v = sum(n .* z)
        w = exp(-r)
        if isnothing(m)
            return -v * w * (p == 1 ? 1 : (1 + r) / 3)
        end
        b = v * sum(m .* z)
        c = sum(l .* n .* m)
        return p == 1 ? (c - (r == 0 ? 0.0 : b / r)) * w : ((1 + r) * c - b) * w / 3
    end

    function direct(A, B, ell, p, q; left = normal(A), right = normal(B))
        n, m = Tuple(left), Tuple(right)
        l = Tuple((2p + 1) ./ (ones(3) .* ell) .^ 2)
        a = direct_rule(A, q)
        b = direct_rule(B, q)
        return sum(wx * wy * direct_k(x .- y, l, n, m, p) for (x, wx) in a for (y, wy) in b)
    end

    function direct_point(A, x, ell, p, q; left = normal(A))
        n, y = Tuple(left), Tuple(x)
        l = Tuple((2p + 1) ./ (ones(3) .* ell) .^ 2)
        return sum(w * direct_k(z .- y, l, n, nothing, p) for (z, w) in direct_rule(A, q))
    end

    # Independent self integral by the exact triangular overlap formula. Split
    # A-A into six sectors. For lag r on each ray toward the hexagon boundary,
    # the overlap is a translated copy of A shrunk by (1-r) in both directions.
    function self_reference(A, ell, p, q; left = normal(A), right = normal(A))
        n, m = Tuple(left), Tuple(right)
        l = Tuple((2p + 1) ./ (ones(3) .* ell) .^ 2)
        a, b, c = A
        D = (b - a, c - a, c - b, a - b, a - c, b - c)
        rule = rule01(q)
        result = 0.0
        for i in 1:6
            u, v = D[i], D[mod1(i + 1, 6)]
            for (r, w) in rule, (s, z) in rule
                lag = Tuple(r * ((1 - s) * u + s * v))
                result += w * z * r * (1 - r)^2 * direct_k(lag, l, n, m, p)
            end
        end
        return result * jac(A)^2 / 2
    end

    # Direct reference on the two coordinate triangles sharing the x axis.
    # For lag (q,y,-z) with q>=0, the x-overlap is 1-max(q+y,z). Split by
    # the maximizer and use that maximum as radial coordinate r. For q<0
    # exchange y and z. The apparent diagonal singularity is at r=0 only.
    function shared_reference(ell, p, Q)
        n, m = (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)
        l = Tuple((2p + 1) ./ (ones(3) .* ell) .^ 2)
        rule = rule01(Q)
        total = 0.0
        function f(q, y, z)
            return direct_k((q, y, -z), l, n, m, p) + direct_k((-q, z, -y), l, n, m, p)
        end
        for (r, w) in rule, (u, a) in rule, (v, b) in rule
            total += w * a * b * r^2 * (1 - r) * (f(r * u, r * (1 - u), r * v) + (1 - u) * f(r * u, r * (1 - u) * v, r))
        end
        return total
    end

end

@testset "Integrated directional derivatives on triangular faces" begin
    ref = TriangleFluxReference
    A = ([0.0, 0.0, 0.0], [1.0, 0.1, 0.2], [0.2, 0.8, 0.3])
    B = ([0.2, -0.2, 0.9], [1.0, 0.2, 0.8], [0.7, 1.0, 1.4])
    C = map(x -> x + [0.1, -0.1, 0.5], A)
    D = ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    E = ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    F = ([0.3, 0.2, 0.6], [1.3, 0.2, 0.6 + 1.0e-7], [0.3, 0.67, 1.3])
    x = [0.2, -0.3, 0.5]
    v, w = [0.5, 0.2, -0.45], [0.5, -0.3, 0.2]
    for p in (1, 2), ell in (fill(0.55, 3), [0.55, 0.4, 0.7])
        k = HalfIntegerMaternKernel(p, ell)
        @test triangle_flux_point(k, A, x) ≈ ref.direct_point(A, x, ell, p, 40) atol = 5.0e-11
        @test triangle_flux_point(k, A, x; normal = v) ≈ ref.direct_point(A, x, ell, p, 40; left = v) atol = 5.0e-11
        @test triangle_flux_point(k, A, x) == -triangle_flux_point(k, reverse(A), x)
        @test triangle_flux_point(k, A, x; normal = v) == triangle_flux_point(k, reverse(A), x; normal = v)
        for (L, U) in ((A, B), (A, C), (D, F))
            a = triangle_flux_pair(k, L, U; n = 40)
            @test a ≈ ref.direct(L, U, ell, p, 24) atol = 5.0e-10
            @test a == triangle_flux_pair(k, U, L; n = 40)
            @test a == -triangle_flux_pair(k, reverse(L), U; n = 40)
            oblique = triangle_flux_pair(k, L, U; n = 40, left_normal = v, right_normal = w)
            @test oblique ≈ ref.direct(L, U, ell, p, 24; left = v, right = w) atol = 5.0e-10
            @test oblique == triangle_flux_pair(k, U, L; n = 40, left_normal = w, right_normal = v)
        end
        @test triangle_flux_pair(k, A, A; n = 40) ≈ ref.self_reference(A, ell, p, 64) atol = 5.0e-11
        @test triangle_flux_pair(k, A, A; n = 40, left_normal = v, right_normal = w) ≈ ref.self_reference(A, ell, p, 64; left = v, right = w) atol = 5.0e-11
        @test triangle_flux_pair(k, D, E) ≈ ref.shared_reference(ell, p, 40) atol = 5.0e-11
        G = [triangle_flux_pair(k, L, U) for L in (A, B, C), U in (A, B, C)]
        @test isposdef(Symmetric(G))
    end
    k = HalfIntegerMaternKernel(1, ones(3))
    @test_throws ArgumentError triangle_flux_pair(HalfIntegerMaternKernel(0, ones(3)), D, E)
    @test_throws ArgumentError triangle_flux_point(k, (D[1], D[1], D[2]), x)
    @test_throws ArgumentError triangle_flux_point(k, D, x; normal = [1.0, 2.0])
    @test_throws ArgumentError triangle_flux_pair(k, D, E; n = 0)
    @test_throws DimensionMismatch triangle_flux_pair(HalfIntegerMaternKernel(1, ones(2)), D, E)
end

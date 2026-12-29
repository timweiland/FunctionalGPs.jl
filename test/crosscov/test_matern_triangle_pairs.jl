using LinearAlgebra
using QuadGK: gauss

@testset "Radial Matérn triangle pairs" begin
    R = FunctionalGPs.RadialTriangles
    pair = FunctionalGPs.triangle_pair
    a, b, c, d = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]
    A = (a, b, c)
    B = ([0.23, -0.1, 0.5], [1.3, 0.25, 0.5], [0.2, 0.93, 0.5])
    C = ([0.2, -0.13, 0.4], [0.7, 1.0, 0.33], [0.19, 0.12, 0.72])
    D = (a, b, d)
    ell = [0.6, 0.42, 0.7]

    # Direct tensor quadrature in the original four coordinates.
    function nodes(T, n)
        t, w = gauss(n, 0.0, 1.0)
        x, y, z = T
        jac = norm(cross(y - x, z - x))
        return [
            (x + t[i] * (y - x) + (1 - t[i]) * t[j] * (z - x), w[i] * w[j] * (1 - t[i]) * jac)
                for i in eachindex(t) for j in eachindex(t)
        ]
    end
    function direct(k, X, Y)
        return sum(u * v * k(x, y) for (x, u) in X for (y, v) in Y)
    end
    X = nodes(A, 30)
    for p in 0:2
        k = HalfIntegerMaternKernel(p, ell)
        for T in (A, B, C, D)
            value = pair(k, A, T)
            @test value == pair(k, reverse(T), reverse(A))
            plan = R.prepare_radial(A, T, ell)
            ctrl = R.Controlled.control_plan(plan, p; atol = 1.0e-10)
            @test ctrl.status == :ok
            @test ctrl.bound <= 1.0e-10
            @test value ≈ R.radial_pair(plan, p; n = 64) atol = 5.0e-11
            if T == B || T == C
                @test value ≈ direct(k, X, nodes(T, 30)) atol = 5.0e-11
            elseif T == A
                # Check the three-sector self shortcut against the general
                # construction for parallel planes.
                general = R.ParallelRadial.prepare_parallel(A, T, ell; shortcut = false)
                @test value ≈ R.radial_pair(general, p; n = 64) atol = 5.0e-12
            end
        end
        mid = (a + b) / 2
        @test pair(k, A, D) ≈ pair(k, (a, mid, c), D) + pair(k, (mid, b, c), D) atol = 5.0e-11
        @test isposdef(Symmetric([pair(k, u, v) for u in (A, B, C, D), v in (A, B, C, D)]))
        @test pair(k, A, (a, b, 2b)) == 0
    end

    # Almost parallel planes and nearly aligned edges cause cancellation.
    k = HalfIntegerMaternKernel(1, ell)
    for T in (
            (a, b, c + 1.0e-12 * d),
            ([0.1, 0.1, 0.4], [1.1, 0.1 + 1.0e-12, 0.4], [0.2, 1.1, 0.4]),
        )
        @test R.prepare_radial(A, T, ell).factor isa BigFloat
        ref = T[1] == a ? pair(k, A, A) : direct(k, X, nodes(T, 30))
        @test pair(k, A, T) ≈ ref atol = 1.0e-11
    end
    @test_throws ErrorException pair(k, A, A; atol = 1.0e-200)
    @test_throws ArgumentError pair(k, A, A; atol = 0.0)
    @test_throws DimensionMismatch pair(HalfIntegerMaternKernel(1, [1.0, 1.0]), A, A)
end

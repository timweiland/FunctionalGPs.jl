using AbstractGPs
using LinearAlgebra
using QuadGK: gauss

@testset "Opt-in radial Matérn box mixture" begin
    mixture = FunctionalGPs.MaternBoxMixture
    a = BoxDomain((0.0, 0.8), (0.0, 1.0))
    b = BoxDomain((1.2, 1.8), (0.1, 0.8))
    c = BoxDomain((-0.2, 0.4), (0.3, 1.2))
    cells = IntegralFunctional(a, b, c)
    point = [1.2, 0.1]
    points = EvaluationFunctional([point, [0.2, 0.6]])
    ell = [0.45, 0.33]

    # Direct quadrature in physical coordinates on separated boxes.
    function nodes(box)
        (l, h), (u, v) = box.bounds
        x, w = gauss(18, l, h)
        y, q = gauss(18, u, v)
        return [([x[i], y[j]], w[i] * q[j]) for i in eachindex(x) for j in eachindex(y)]
    end
    X, Y = nodes(a), nodes(b)
    for p in (1, 2)
        original = HalfIntegerMaternKernel(p, ell)
        mix = mixture(original)
        @test all(>(0), mix.weights)
        @test sum(mix.weights) ≈ 1
        for r in 10 .^ range(-7, 1; length = 51)
            @test mix([r, 0.0], [0.0, 0.0]) ≈ original([r, 0.0], [0.0, 0.0]) atol = 5.0e-14
        end
        Kcc = cells(cells(mix))
        Kcp = cells(points(mix))
        @test Kcc isa CovarianceMatrix
        @test Kcp isa CovarianceMatrix
        @test Kcp == points(cells(mix))'
        @test Kcc == Kcc'
        @test Kcc[1, 2] ≈ sum(u * v * original(x, y) for (x, u) in X for (y, v) in Y) atol = 5.0e-12
        @test Kcp[1, 1] ≈ sum(u * original(x, point) for (x, u) in X) atol = 5.0e-12
        @test IntegralFunctional(a)(cells(mix)) == Kcc[1:1, :]
        @test IntegralFunctional(a)(cells(mix; arg = 1)) == Kcc[:, 1:1]
        @test mix(a, point) == mix(point, a)
        @test mix(BoxDomain((0.0, 0.0), (0.0, 1.0)), b) == 0
        # Factorized inputs follow the same column-major ordering as the
        # corresponding lists of explicit boxes and points.
        I = intervals_from_endpoints(0.0:0.5:1.0)
        factorized = IntegralFunctional(I ⊗ I)
        flat = IntegralFunctional([BoxDomain(x, y) for y in I for x in I])
        axis = [0.25, 0.75]
        grid = EvaluationFunctional(FactorizedGrid(axis, axis))
        coords = EvaluationFunctional([[x, y] for y in axis for x in axis])
        @test factorized(factorized(mix)) == flat(flat(mix))
        @test factorized(grid(mix)) == flat(coords(mix))
        @test grid(factorized(mix)) == coords(flat(mix))
        @test grid(grid(mix)) == coords(coords(mix))
        # A deliberately coarse mixture makes using a different kernel for
        # any of the three covariance blocks detectable.
        coarse = mixture(original; terms = 17)
        @test abs(coarse(point, [0.0, 0.0]) - original(point, [0.0, 0.0])) > 1.0e-5
        joint = Matrix(cov(FunctionalGaussian(GP(coarse); cells, points)))
        @test joint ≈ [
            cells(cells(coarse)) cells(points(coarse));
            points(cells(coarse)) points(points(coarse))
        ]
        @test isposdef(Symmetric(joint))
        @test joint[4, 5] ≈ coarse(point, [0.2, 0.6])
        @test joint[1, 2] ≈ sum(u * v * coarse(x, y) for (x, u) in X for (y, v) in Y) atol = 1.0e-10
        @test joint[1, 4] ≈ sum(u * coarse(x, point) for (x, u) in X) atol = 1.0e-10

        # Exact one-dimensional interval integrals as references, including
        # cancellation-prone widths and coincident domains.
        k1 = HalfIntegerMaternKernel(p, [1.0])
        m1 = mixture(k1)
        for width in (0.25, 1.0, 10.0)
            L = IntegralFunctional(Interval(0.0, width))
            @test L(L(m1))[1, 1] ≈ L(L(k1))[1, 1] atol = 5.0e-12
        end
        tiny = BoxDomain((0.0, 1.0e-9))
        @test m1(tiny, tiny) / volume(tiny)^2 ≈ 1 atol = 5.0e-14
        @test m1(tiny, [0.0]) / volume(tiny) ≈ 1 atol = 5.0e-14

        # A 3D box self-covariance is also a product of triangular lag densities.
        cube = BoxDomain((0.0, 0.8), (0.0, 0.6), (0.0, 1.4))
        k3 = HalfIntegerMaternKernel(p, fill(0.5, 3))
        t, w = gauss(48, 0.0, 1.0)
        lag = [(0.8t[i], 0.6t[i], 1.4t[i]) for i in eachindex(t)]
        ref = sum(
            prod(w[i] * (1 - t[i]) for i in ids) *
                k3(zeros(3), [lag[ids[j]][j] for j in 1:3])
                for ids in Iterators.product(eachindex(t), eachindex(t), eachindex(t))
        )
        @test mixture(k3)(cube, cube) ≈ 8volume(cube)^2 * ref atol = 1.0e-11
    end
    @test_throws ArgumentError mixture(HalfIntegerMaternKernel(0, ell))
    @test_throws ArgumentError mixture(HalfIntegerMaternKernel(1, ell); terms = 1)
    @test_throws DimensionMismatch mixture(HalfIntegerMaternKernel(1, [0.5]))(a, b)
end

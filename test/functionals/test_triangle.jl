using FunctionalGPs, AbstractGPs, KernelFunctions, LinearAlgebra

@testset "TriangleIntegral polynomial moments" begin
    a, b, c = [0, 0], [1, 0], [0, 1]
    for d in (1, 2, 4, 5, 6, 8, 10, 12, 16)
        Q = TriangleIntegral(a, b, c; degree = d)
        @test all(>(0), Q.W.nzval)
        @test all(x -> minimum(x) >= 0 && sum(x) <= 1, Q.linfctl.X)
        for i in 0:d, j in 0:(d - i)
            moment = factorial(i) * factorial(j) / factorial(i + j + 2)
            f = AbstractGPs.CustomMean(x -> x[1]^i * x[2]^j)
            @test only(Q(f)) ≈ moment rtol = 1.0e-13
        end
    end
end

@testset "TriangleIntegral on a surface" begin
    a, b, c = [1, 2, 3], [3, 2, 3], [1, 5, 7]
    T = (a, b, c)
    S = (b, c, [3, 5, 7])
    avg = TriangleIntegral(T...; average = true)
    Q = TriangleIntegral([T, S])
    @test output_shape(Q) == (2,)
    @test length(avg.linfctl.X) == 12
    @test Q(AbstractGPs.ConstMean(1.0)) ≈ [5.0, 5.0]
    f = AbstractGPs.CustomMean(x -> x[3])
    @test only(avg(f)) ≈ 13 / 3
    @test only(TriangleIntegral(c, b, a)(f)) ≈ 5 * only(avg(f))
    @test eltype(TriangleIntegral(Float32.(a), Float32.(b), Float32.(c)).W) == Float32
    k = SqExponentialKernel()
    P = EvaluationFunctional([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
    joint = FunctionalGaussian(GP(k); faces = Q, points = P)
    @test Matrix(cov(joint, :faces, :points)) ≈ Matrix(Q(P(k)))
    @test Matrix(Q(P(k))) ≈ Matrix(P(Q(k)))'
    @test isposdef(Symmetric(Matrix(Q(Q(k)))))
    @test only(avg(avg(k))) ≈ Q(Q(k))[1, 1] / 25
    @test_throws ArgumentError TriangleIntegral(a, a, c)
    @test_throws ArgumentError TriangleIntegral(a, b, [0, Inf, 0])
    @test_throws DimensionMismatch TriangleIntegral(a, b, [0, 1])
    @test_throws ArgumentError TriangleIntegral(1, 2, 3)
    @test_throws ArgumentError TriangleIntegral(a, b, c; degree = 0)
    @test_throws ArgumentError TriangleIntegral(typeof(T)[])
end

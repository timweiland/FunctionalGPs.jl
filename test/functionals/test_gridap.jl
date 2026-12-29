using FunctionalGPs, AbstractGPs, KernelFunctions, LinearAlgebra, Statistics, Test
import Gridap
import GaussianMarkovRandomFields
using Gridap: ∇, jump

# FunctionalGPs.Notation.∫ is already in scope in the package test module.
import Gridap: ∫ as ∫ₕ

@testset "Gridap reaction and diffusion on a mapped H1 mesh" begin
    @test !isnothing(Base.get_extension(FunctionalGPs, :FunctionalGPsGridapExt))
    warp(x) = Gridap.Point(x[1], x[2] * (1 + x[1] / 2))
    model = Gridap.CartesianDiscreteModel((0, 1, 0, 1), (2, 2); map = warp)
    Ω = Gridap.Triangulation(model)
    reffe = Gridap.ReferenceFE(Gridap.lagrangian, Float64, 2)
    V = Gridap.TestFESpace(model, reffe; conformity = :H1, dirichlet_tags = "boundary")
    dΩ = Gridap.Measure(Ω, 7)
    κ(x) = 1 + x[1]
    # u = x² + y², so -div(κ ∇u) = -4 - 6x. Test functions vanish at
    # the boundary even though the GP trial field need not vanish there.
    f(x) = -4 - 6x[1] + x[1]^2 + x[2]^2
    a(u, v) = ∫ₕ((∇(v) ⋅ ∇(u)) * κ + v * u) * dΩ
    l(v) = ∫ₕ(v * f) * dΩ
    L, b = weakform(a, l, V)
    @test output_shape(L) == (9,)
    @test get_coordinates(L) == stack(Tuple, Gridap.FESpaces.get_free_dof_coordinates(V))
    @test functional_category(L) == INTEGRAL
    @test length(b) == Gridap.num_free_dofs(V)
    @test b ≈ Gridap.assemble_vector(l, V)
    Φ = PolynomialBasis(2; dim = 2)
    A = designmatrix(L, Φ)
    @test A * [0.0, 0.0, 0.0, 1.0, 0.0, 1.0] ≈ b
    g(x) = 2 - x[1] + 3x[2] + x[1] * x[2]
    ref = Gridap.assemble_vector(v -> a(Gridap.CellField(g, Ω), v), V)
    @test A * [2.0, -1.0, 3.0, 0.0, 1.0, 0.0] ≈ ref

    weights = Diagonal(1.0:6.0)
    fg = FunctionalGaussian(GP(FeatureKernel(Φ, weights)); weak = L)
    P, M, Q = feature_factors(cov(fg, :weak))
    @test P ≈ A
    @test M === weights
    @test Q ≈ A
    prior = GP(HalfIntegerMaternKernel(1, [0.5, 0.5]))
    @test length(vecchia(FunctionalGaussian(prior; weak = L))) == length(b)
end

@testset "Gridap interior penalty form with discontinuous tests" begin
    model = Gridap.CartesianDiscreteModel((0, 1, 0, 1), (2, 2))
    reffe = Gridap.ReferenceFE(Gridap.lagrangian, Float64, 1)
    V = Gridap.TestFESpace(model, reffe; conformity = :L2)
    Ω = Gridap.Triangulation(model)
    Γ = Gridap.BoundaryTriangulation(model)
    Λ = Gridap.SkeletonTriangulation(model)
    dΩ, dΓ, dΛ = Gridap.Measure.((Ω, Γ, Λ), 3)
    nΓ, nΛ = Gridap.get_normal_vector(Γ), Gridap.get_normal_vector(Λ)
    γ, h = 10.0, 0.5
    g(x) = x[1]^2 + x[2]
    f(x) = -2.0
    skeleton(u, v) =
        (γ / h) * jump(v * nΛ) ⋅ jump(u * nΛ) -
        jump(v * nΛ) ⋅ mean(∇(u)) - mean(∇(v)) ⋅ jump(u * nΛ)
    a(u, v) =
        ∫ₕ(∇(v) ⋅ ∇(u)) * dΩ +
        ∫ₕ((γ / h) * v * u - v * (nΓ ⋅ ∇(u)) - (nΓ ⋅ ∇(v)) * u) * dΓ +
        ∫ₕ(skeleton(u, v)) * dΛ
    l(v) = ∫ₕ(v * f) * dΩ + ∫ₕ((γ / h) * v * g - (nΓ ⋅ ∇(v)) * g) * dΓ
    L, b = weakform(a, l, V)
    @test output_shape(L) == (16,)
    @test size(get_coordinates(L)) == (2, 16)
    @test b ≈ Gridap.assemble_vector(l, V)
    Φ = PolynomialBasis(2; dim = 2)
    @test designmatrix(L, Φ) * [0.0, 0.0, 1.0, 1.0, 0.0, 0.0] ≈ b

    # Independently integrate the Matérn-3/2 kernel section using Gridap's
    # own differentiation. This checks every test row, including both traces.
    z = [0.3, 0.7]
    function section(x)
        r = sqrt(3.0) * hypot(x[1] - z[1], x[2] - z[2]) / 0.5
        return (1 + r) * exp(-r)
    end
    ref = Gridap.assemble_vector(v -> a(Gridap.CellField(section, Ω), v), V)
    prior = GP(HalfIntegerMaternKernel(1, [0.5, 0.5]))
    fg = FunctionalGaussian(prior; weak = L, field = EvaluationFunctional([z]))
    C = cov(fg, :weak, :field)
    @test C isa CovarianceMatrix
    @test C[:, 1] ≈ ref
    @test C[1, 1] ≈ cov(fg, :field, :weak)[1, 1]
    K = cov(fg, :weak)
    @test K isa CovarianceMatrix
    @test K[1, 1] > 0
    @test K[[1, 7], [5, 8]] ≈ K[[5, 8], [1, 7]]'
    # Four interior basis functions vanish on the boundary up to roundoff.
    wall, load = weakform((u, v) -> ∫ₕ(v * u) * dΓ, v -> ∫ₕ(v) * dΓ, V)
    @test functional_category(wall) == FACE_INTEGRAL
    @test count(x -> abs(x) < 1.0e-14, load) == 4
    @test designmatrix(wall, Φ)[:, 1] ≈ load
    @test_throws ArgumentError weakform(
        (u, v) -> ∫ₕ(jump(v * nΛ) ⋅ jump(u * nΛ)) * dΛ, l, V,
    )
end

struct GridapCountKernel <: KernelFunctions.Kernel
    calls::Base.RefValue{Int}
end

function (k::GridapCountKernel)(x, y)
    k.calls[] += 1
    return exp(-sum(abs2, x - y))
end

@testset "Gridap local assembly and lazy access" begin
    model = Gridap.CartesianDiscreteModel((0, 1, 0, 1), (24, 1))
    reffe = Gridap.ReferenceFE(Gridap.lagrangian, Float64, 0)
    V = Gridap.TestFESpace(model, reffe; conformity = :L2)
    Ω = Gridap.Triangulation(model)
    # Two distinct rules on the same triangulation, sharing a center point.
    lo, hi = Gridap.Measure(Ω, 1), Gridap.Measure(Ω, 5)
    calls = Ref(0)
    function a(u, v)
        calls[] += 1
        return ∫ₕ(v * u) * lo + ∫ₕ(v * u) * hi
    end
    l(v) = ∫ₕ(v) * lo
    L, b = weakform(a, l, V)
    @test calls[] == 1 # No separate assembly for each quadrature point.
    @test b ≈ fill(1 / 24, 24)
    Φ = PolynomialBasis(2; dim = 2)
    # For piecewise constant tests, y² contributes 1/4 + 1/3 per unit area.
    @test designmatrix(L, Φ)[:, 6] ≈ (1 / 4 + 1 / 3) * b
    k = GridapCountKernel(Ref(0))
    fg = FunctionalGaussian(GP(k); weak = L, field = EvaluationFunctional([[0.5, 0.5]]))
    C = cov(fg, :weak, :field)
    @test k.calls[] == 0
    @test C[1, 1] > 0
    @test k.calls[] == 9 # Only the 3 × 3 unique nodes of the first cell.
end

@testset "Gridap physical partials in 1D and 3D" begin
    for d in (1, 3)
        cube = Tuple(repeat([0.0, 1.0], d))
        model = Gridap.CartesianDiscreteModel(cube, ntuple(i -> 1, d))
        V = Gridap.TestFESpace(model, Gridap.ReferenceFE(Gridap.lagrangian, Float64, 1))
        dΩ = Gridap.Measure(Gridap.Triangulation(model), 3)
        # A linear field with distinct derivatives along every axis.
        slopes = Gridap.VectorValue(ntuple(i -> Float64(i), d))
        a = (u, v) -> ∫ₕ(∇(v) ⋅ ∇(u)) * dΩ
        l = v -> ∫ₕ(∇(v) ⋅ slopes) * dΩ
        L, b = weakform(a, l, V)
        @test length(b) == 2^d
        @test designmatrix(L, PolynomialBasis(1; dim = d)) * collect(0.0:d) ≈ b
    end
end

@testset "Gridap invalid forms and empty test spaces" begin
    model = Gridap.CartesianDiscreteModel((0, 1, 0, 1), (2, 2))
    reffe = Gridap.ReferenceFE(Gridap.lagrangian, Float64, 1)
    V = Gridap.TestFESpace(model, reffe)
    dΩ = Gridap.Measure(Gridap.Triangulation(model), 3)
    l(v) = ∫ₕ(v) * dΩ
    @test_throws ArgumentError weakform((u, v) -> ∫ₕ(u) * dΩ, l, V)
    @test_throws ArgumentError weakform((u, v) -> ∫ₕ(v * u) * dΩ, v -> ∫ₕ(v * Inf) * dΩ, V)
    @test_throws ArgumentError weakform((u, v) -> ∫ₕ(0.0 * v * u) * dΩ, l, V)
    @test_throws ArgumentError weakform((u, v) -> ∫ₕ(v * u * u) * dΩ, l, V)
    @test_throws ArgumentError weakform((u, v) -> ∫ₕ(v * u + v) * dΩ, l, V)
    @test_throws ArgumentError weakform((u, v) -> ∫ₕ(v * tr(Gridap.∇∇(u))) * dΩ, l, V)

    cell = Gridap.CartesianDiscreteModel((0, 1, 0, 1), (1, 1))
    constrained = Gridap.TestFESpace(cell, reffe; dirichlet_tags = "boundary")
    dcell = Gridap.Measure(Gridap.Triangulation(cell), 3)
    @test_throws ArgumentError weakform((u, v) -> ∫ₕ(v * u) * dcell, v -> ∫ₕ(v) * dcell, constrained)
end

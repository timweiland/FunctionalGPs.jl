using FunctionalGPs, FunctionalGPs.Notation, AbstractGPs, KernelFunctions
import FunctionalGPs: integrate
using GaussianMarkovRandomFields, LinearAlgebra, SparseArrays, Statistics, Test
import Ferrite

struct MeshCountKernel <: KernelFunctions.Kernel
    calls::Base.RefValue{Int}
end

function (k::MeshCountKernel)(x, y)
    k.calls[] += 1
    return exp(-sum(abs2, x - y))
end

@testset "Ferrite cell and facet quadrature" begin
    @test !isnothing(Base.get_extension(FunctionalGPs, :FunctionalGPsFerriteExt))
    grid = Ferrite.generate_grid(Ferrite.Triangle, (3, 2))
    Ferrite.addcellset!(grid, "patch", [5, 2])
    Ω = Cells(grid; order = 3)
    Γ = Facets(grid, "right"; order = 3)
    Φ = PolynomialBasis(2; dim = 2)
    @test length(Ω) == 12
    @test entity_ids(Ω) == 1:12
    @test entity_ids(Γ) == collect(Ferrite.getfacetset(grid, "right"))
    @test entity_ids(Cells(grid, "patch")) == collect(Ferrite.getcellset(grid, "patch"))
    @test length(Facets(grid)) == 23
    @test length(Γ) == 2
    @test ∫(Ω) isa LinearMapFunctional
    @test issparse(∫(Ω).W)
    @test issparse(average(Ω).W)
    @test ∫(Ω).W === QuadratureFunctional(Ω).W
    @test integrate(Ω, x -> 1.0) ≈ fill(1 / 3, 12)
    @test integrate(Γ, x -> x[2]) ≈ [-0.5, 0.5]
    @test ∫(Ω)(AbstractGPs.CustomMean(x -> x[1]^2)) ≈ integrate(Ω, x -> x[1]^2)
    @test designmatrix(average(Ω), Φ)[:, 1] ≈ ones(12)
    @test designmatrix(average(Ω), Φ)[:, 2:3] ≈ get_coordinates(Ω)'
    @test get_coordinates(Γ) ≈ [1.0 1.0; -0.5 0.5]
    sub = Cells(grid, [5, 2]; order = 3)
    @test entity_ids(∫(sub)) == [5, 2]
    @test designmatrix(∫(sub), Φ) ≈ designmatrix(∫(Ω), Φ)[[5, 2], :]
    @test entity_ids(-∫(sub) ∘ Laplacian(2)) == [5, 2]
    @test functional_category(average(Ω)) == INTEGRAL
    @test functional_category(-∫(Γ, ∂ₙ)) == FACE_INTEGRAL
    @test get_coordinates(∫(sub) ∘ Laplacian(2)) ≈ get_coordinates(Ω)[:, [5, 2]]
    @test_throws ArgumentError get_coordinates(ones(1, 2) * ∫(sub))
    @test_throws ArgumentError entity_ids(ones(1, 2) * ∫(sub))
end

@testset "Ferrite conservative fluxes" begin
    grid = Ferrite.generate_grid(Ferrite.Triangle, (3, 2))
    Ω, shells = Cells(grid; order = 3), CellBoundaries(grid; order = 3)
    Γ = Facets(grid, "right"; order = 3)
    Φ = PolynomialBasis(2; dim = 2)
    u = [0.0, 0.0, 0.0, 1.0, 0.0, 1.0] # x² + y²
    κ(x) = 1 + x[2]^2
    outflow = -∫(Γ, ∂ₙ; weight = κ)
    balance = -∫(shells, ∂ₙ; weight = κ)
    # ∇⋅((1+y²)∇u) = 4+8y². The right edge has n = (1,0).
    @test designmatrix(outflow, Φ) * u ≈ fill(-8 / 3, 2)
    @test designmatrix(balance, Φ) * u ≈ integrate(Ω, x -> -4 - 8x[2]^2)
    @test designmatrix(∫(shells, ∂ₙ), Φ) ≈ designmatrix(∫(Ω) ∘ Laplacian(2), Φ) atol = 1.0e-12
    @test integrate(shells, x -> 1.0) ≈ fill(2 / 3 + 1 + hypot(2 / 3, 1), 12)
    @test designmatrix(average(shells), Φ)[:, 1] ≈ ones(12)
    @test designmatrix(NormalDerivativeIntegral(CellBoundaries(grid, [4, 1]); weight = 2), Φ) ≈
        2 * designmatrix(∫(shells, ∂ₙ), Φ)[[4, 1], :] atol = 1.0e-12
    @test entity_ids(balance) == entity_ids(Ω)
    @test get_coordinates(balance) == get_coordinates(shells)
    # 13 interior edges, three quadrature points each. Cancellation is exact.
    W = ∫(shells, ∂ₙ).W
    @test size(W) == (12, 23 * 3)
    @test count(iszero, sum(W; dims = 1)) == 13 * 3
    @test all(>(0), sum(∫(shells).W; dims = 1))
    gp = GP(HalfIntegerMaternKernel(3, [0.7, 0.7]))
    local_model = FunctionalGaussian(gp; balance, T = average(Ω))
    @test length(vecchia(local_model)) == 24
    @test length(vecchia(local_model; λ = nothing)) == 24
    fg = FunctionalGaussian(gp; balance, outflow, T = average(Ω))
    C = cov(fg, :balance, :outflow)
    @test C isa CovarianceMatrix
    @test C[1, 2] ≈ cov(fg, :outflow, :balance)[2, 1]
    @test C * ones(2) ≈ Matrix(C) * ones(2)
    @test C[[3, 5, 3], [2, 1]] ≈ Matrix(C)[[3, 5, 3], [2, 1]]
    @test diag(C) ≈ diag(Matrix(C))
    total = sum(("left", "right", "top", "bottom")) do tag
        side = -∫(Facets(grid, tag; order = 3), ∂ₙ; weight = κ)
        sum(side(outflow(gp.kernel)); dims = 1)
    end
    @test sum(C; dims = 1) ≈ total
    # Finite-rank designs survive both the normal derivative and the incidence map.
    coefficients = Diagonal(1.0:6.0)
    finite = FunctionalGaussian(GP(FeatureKernel(Φ, coefficients)); balance, outflow)
    P, M, Q = feature_factors(cov(finite, :balance, :outflow))
    @test M === coefficients
    @test P ≈ designmatrix(balance, Φ)
    @test Q ≈ designmatrix(outflow, Φ)
end

@testset "Ferrite geometry mappings" begin
    for (T, dims) in (
            (Ferrite.Line, (2,)), (Ferrite.Quadrilateral, (2, 1)),
            (Ferrite.Tetrahedron, (1, 1, 1)), (Ferrite.Hexahedron, (2, 1, 1)),
        )
        grid = Ferrite.generate_grid(T, dims)
        Ω, shells = Cells(grid), CellBoundaries(grid)
        Φ = PolynomialBasis(2; dim = length(dims))
        @test sum(integrate(Ω, x -> 1.0)) ≈ 2^length(dims)
        @test designmatrix(∫(shells, ∂ₙ), Φ) ≈ designmatrix(∫(Ω) ∘ Laplacian(length(dims)), Φ) atol = 1.0e-11
    end
    # Bend the right edge to x = 1 + (1-y²)/2. The grid snapshot must keep
    # the geometry and outward normals even after the mesh moves.
    grid = Ferrite.generate_grid(Ferrite.QuadraticQuadrilateral, (1, 1))
    before = Cells(grid)
    Ferrite.transform_coordinates!(grid, x -> Ferrite.Vec((x[1] + (1 + x[1]) * (1 - x[2]^2) / 4, x[2])))
    Ω, Γ = Cells(grid; order = 4), Facets(grid, "right"; order = 4)
    @test only(integrate(before, x -> 1.0)) ≈ 4.0
    @test only(integrate(Ω, x -> 1.0)) ≈ 4 + 2 / 3
    @test only(integrate(Γ, x -> 1.0)) > 2.0
    # On this edge, n ds = (1,y) dy.
    @test vec(designmatrix(∫(Γ, ∂ₙ), PolynomialBasis(2; dim = 2))) ≈ [0, 2, 0, 16 / 3, 0, 4 / 3] atol = 1.0e-12
end

@testset "Ferrite lazy neighborhoods" begin
    grid = Ferrite.generate_grid(Ferrite.Quadrilateral, (4, 2))
    Ω = Cells(grid; order = 2)
    Γ = Facets(grid, "right"; order = 2)
    k = MeshCountKernel(Ref(0))
    fg = FunctionalGaussian(GP(k); T = average(Ω), wall = ∫(Γ))
    C = cov(fg, :T, :wall)
    @test k.calls[] == 0
    @test C[2, 1] > 0
    @test k.calls[] == 4 * 2
    @test length(vecchia(fg)) == 10
    @test precision_matrix(vecchia(fg; λ = nothing)) ≈
        precision_matrix(vecchia(fg; λ = nothing, coordinates = (; T = get_coordinates(Ω), wall = get_coordinates(Γ))))
end

@testset "Ferrite invalid inputs" begin
    grid = Ferrite.generate_grid(Ferrite.Quadrilateral, (2, 1))
    @test_throws ArgumentError Cells(grid; order = 0)
    @test_throws ArgumentError Cells(grid, Int[])
    @test_throws ArgumentError CellBoundaries(grid, [1, 1])
    @test_throws ArgumentError Cells(grid, [0])
    @test_throws ArgumentError Cells(grid, [true])
    @test_throws KeyError Facets(grid, "missing")
    @test_throws ArgumentError Facets(grid, Ferrite.FacetIndex[])
    @test_throws ArgumentError Facets(grid, [Ferrite.FacetIndex(1, 5)])
    sides = [Ferrite.FacetIndex(1, 2), Ferrite.FacetIndex(2, 4)]
    @test_throws ArgumentError Facets(grid, sides)
    for (s, sign) in zip(sides, (1, -1))
        face = Facets(grid, [s])
        @test only(designmatrix(∫(face, ∂ₙ), PolynomialBasis(1; dim = 2))[:, 2]) ≈ 2 * sign
    end
    @test_throws ArgumentError ∫(Cells(grid), ∂ₙ)
    @test_throws ArgumentError ∫(Facets(grid), ∂ₙ; weight = x -> NaN)

    nodes = Ferrite.Node.([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)])
    @test_throws ArgumentError Cells(Ferrite.Grid([Ferrite.Line((1, 2))], nodes))
    triangles = Ferrite.Triangle.([(1, 2, 3), (2, 4, 3), (2, 4, 3)])
    @test_throws ArgumentError CellBoundaries(Ferrite.Grid(triangles, nodes))

    # Matching vertices but different mid-edge nodes on the shared diagonal.
    curved = Ferrite.QuadraticTriangle.([(1, 2, 3, 5, 6, 7), (2, 4, 3, 8, 9, 10)])
    append!(nodes, Ferrite.Node.([(0.5, 0.0), (0.5, 0.5), (0.0, 0.5), (1.0, 0.5), (0.5, 1.0), (0.6, 0.5)]))
    @test_throws ArgumentError CellBoundaries(Ferrite.Grid(curved, nodes))
end

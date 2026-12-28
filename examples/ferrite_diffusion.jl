# Cell balances for -div(κ ∇u) = source on [-1, 1]².
# To try this checkout in a temporary environment, start Julia in the repository root and run
#
#   using Pkg
#   Pkg.activate(; temp = true)
#   Pkg.develop(path = pwd())
#   Pkg.add(["Ferrite", "AbstractGPs"])
#   include("examples/ferrite_diffusion.jl")
using AbstractGPs, FunctionalGPs, FunctionalGPs.Notation
import Ferrite

grid = Ferrite.generate_grid(Ferrite.Triangle, (3, 2))
Ω = Cells(grid; order = 3)
∂Ω = CellBoundaries(grid; order = 3)
Γ = Facets(grid, "right"; order = 3)

# For u(x,y) = x² + y² we know the source and right-wall flux analytically.
κ(x) = 1 + x[2]^2
source(x) = -4 - 8x[2]^2
balance = -∫(∂Ω, ∂ₙ; weight = κ)
outflow = -∫(Γ, ∂ₙ; weight = κ)
rhs = integrate(Ω, source)

# Check the balance on every triangle, including those with no exterior edges.
Φ = PolynomialBasis(2; dim = 2)
u = [0.0, 0.0, 0.0, 1.0, 0.0, 1.0]
@assert entity_ids(balance) == entity_ids(Ω)
@assert designmatrix(balance, Φ) * u ≈ rhs
@assert designmatrix(outflow, Φ) * u ≈ fill(-8 / 3, length(Γ))

# A downstream solver can request individual covariances or local blocks.
prior = GP(HalfIntegerMaternKernel(3, [0.7, 0.7]))
fg = FunctionalGaussian(prior; balance, temperature = average(Ω), outflow)
C = cov(fg, :balance, :outflow)
println("Checked flux balance on ", length(Ω), " triangles.")
println("Lazy balance/outflow covariance has size ", size(C))
println("Cell ", entity_ids(balance)[1], " and ", entity_ids(Γ)[1], " have covariance ", C[1, 1])

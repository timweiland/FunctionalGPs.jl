# Heterogeneous diffusion on a polygonal ring. Start Julia at the repository root
# to run this example in a temporary environment.
#
#   using Pkg
#   Pkg.activate(; temp = true)
#   Pkg.develop(path = pwd())
#   Pkg.add(["Gridap", "AbstractGPs"])
#   include("examples/gridap_diffusion.jl")
using Gridap, AbstractGPs, FunctionalGPs
using FunctionalGPs.Notation: δ

# Map a strip to a ring, identifying the two angular ends of the strip.
polar(p) = Point(p[1] * cos(p[2]), p[1] * sin(p[2]))
model = CartesianDiscreteModel(
    (0.32, 1.0, 0.0, 2π), (4, 24); map = polar, isperiodic = (false, true),
)
reffe = ReferenceFE(lagrangian, Float64, 2)
V = TestFESpace(model, reffe; conformity = :H1, dirichlet_tags = "boundary")
dΩ = Measure(Triangulation(model), 5)

# For u(x,y) = x² + y², the source is -div(κ ∇u) = -4 - 8y².
κ(x) = 1 + x[2]^2
source(x) = -4 - 8x[2]^2
a(u, v) = ∫(κ * (∇(v) ⋅ ∇(u))) * dΩ
l(v) = ∫(v * source) * dΩ

L, b = weakform(a, l, V)
Φ = PolynomialBasis(2; dim = 2)
coefficients = [0.0, 0.0, 0.0, 1.0, 0.0, 1.0]
@assert designmatrix(L, Φ) * coefficients ≈ b
@assert length(b) == num_free_dofs(V) == 336

# The test functions vanish at both walls. Supply any wall observations
# separately, here at one point on each wall.
wall = δ([[0.32, 0.0], [1.0, 0.0]])
prior = GP(HalfIntegerMaternKernel(1, [0.56, 0.56]))
fg = FunctionalGaussian(prior; weak = L, wall)
C = cov(fg, :weak, :wall)
@assert C[1, 1] ≈ cov(fg, :wall, :weak)[1, 1]
println("Checked ", length(b), " weak equations on the ring.")
println("Lazy weak/wall covariance has size ", size(C))
println("First weak equation and inner wall sample have covariance ", C[1, 1])

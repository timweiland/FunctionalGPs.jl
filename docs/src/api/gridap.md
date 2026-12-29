# Gridap weak forms

Add Gridap to your environment with `import Pkg; Pkg.add("Gridap")`.
Loading it activates the optional [`weakform`](@ref) method. Write the
usual Gridap bilinear form `a(u, v)` and load `l(v)`, and supply a finite
element test space `V`. The functional `L` and load vector `b` use Gridap's
free degree-of-freedom ordering. Test function `vᵢ` gives one row of each.

```math
(Lu)_i = a(u, v_i), \qquad b_i = \ell(v_i).
```

The equations `L(u) = b` provide observations of a continuous GP. Gridap
supplies the test functions and quadrature. You can query the GP between
mesh nodes without interpolating it into a finite element trial space.

## Heterogeneous diffusion on a ring

Consider `-div(κ ∇u) = source`. Map a rectangular strip to a polygonal ring
and identify the two angular ends. Choose biquadratic test functions that
vanish on both walls.

```julia
using Gridap, AbstractGPs, FunctionalGPs
using FunctionalGPs.Notation: δ

polar(p) = Point(p[1] * cos(p[2]), p[1] * sin(p[2]))
model = CartesianDiscreteModel(
    (0.32, 1.0, 0.0, 2π), (4, 24); map = polar, isperiodic = (false, true),
)
reffe = ReferenceFE(lagrangian, Float64, 2)
V = TestFESpace(model, reffe; conformity = :H1, dirichlet_tags = "boundary")
dΩ = Measure(Triangulation(model), 5)

κ(x) = 1 + x[2]^2
source(x) = -4 - 8x[2]^2
a(u, v) = ∫(κ * (∇(v) ⋅ ∇(u))) * dΩ
l(v) = ∫(v * source) * dΩ

L, b = weakform(a, l, V)
@assert length(b) == num_free_dofs(V) == 336
```

Both Gridap and `FunctionalGPs.Notation` export `∫`. Importing just `δ` from
the latter leaves Gridap's integral syntax available.

The field `u(x, y) = x² + y²` gives the source above. Check the
assembled rows on the monomials `1, x, y, x², xy, y²` before choosing a GP.

```julia
Φ = PolynomialBasis(2; dim = 2)
coefficients = [0.0, 0.0, 0.0, 1.0, 0.0, 1.0]
@assert designmatrix(L, Φ) * coefficients ≈ b
```

The weak form involves only first derivatives of `u`, so a Matérn-3/2 prior
suffices. The `dirichlet_tags` setting constrains the **test functions**.
To supply values of `u` on the walls, include separate observations, for
example one point on each wall.

```julia
wall = δ([[0.32, 0.0], [1.0, 0.0]])
prior = GP(HalfIntegerMaternKernel(1, [0.56, 0.56]))
fg = FunctionalGaussian(prior; weak = L, wall)
observations = (; weak = b, wall = [0.32^2, 1.0])
C = cov(fg, :weak, :wall)
C[1, 1]  # covariance of the first weak equation and the inner wall value
```

`fg` describes the joint prior. A downstream solver can use the named
observations and query individual covariance entries or blocks. These
two wall samples constrain only their own locations.

For standard Lagrange spaces, `get_coordinates(L)` returns one physical
node per free test degree of freedom. This lets [`vecchia`](functional_gaussian.md) order
weak equations spatially. Discontinuous tests can share node locations.
You can override the ordering coordinates with
`vecchia(fg; coordinates = (; weak = X))`, where each column of `X`
locates one equation. Supply these coordinates explicitly for non-nodal
spaces or spaces with additional linear constraints.

## Boundary and interior facet terms

On a square mesh, use discontinuous test functions to write an interior
penalty form for Poisson's equation with unit source and homogeneous
Dirichlet data. `Γ` denotes the exterior boundary, and `Λ` collects interior
facets. The boundary terms impose the boundary condition weakly.

```julia
using Gridap, AbstractGPs, FunctionalGPs

square = CartesianDiscreteModel((0, 1, 0, 1), (2, 2))
Vdg = TestFESpace(square, ReferenceFE(lagrangian, Float64, 1); conformity = :L2)
Ω = Triangulation(square)
Γ = BoundaryTriangulation(square)
Λ = SkeletonTriangulation(square)
dΩ, dΓ, dΛ = Measure(Ω, 3), Measure(Γ, 3), Measure(Λ, 3)
nΓ, nΛ = get_normal_vector(Γ), get_normal_vector(Λ)
γ, h = 10.0, 0.5

adg(u, v) =
    ∫(∇(v) ⋅ ∇(u)) * dΩ +
    ∫((γ/h)*v*u - v*(nΓ ⋅ ∇(u)) - (nΓ ⋅ ∇(v))*u) * dΓ +
    ∫((γ/h)*jump(v*nΛ) ⋅ jump(u*nΛ) -
      jump(v*nΛ) ⋅ mean(∇(u)) -
      mean(∇(v)) ⋅ jump(u*nΛ)) * dΛ
ldg(v) = ∫(v) * dΩ

Ldg, bdg = weakform(adg, ldg, Vdg)
```

Both traces of the scalar GP use the same value and gradient at an interior
facet. With opposite normals, `jump(u*nΛ)` vanishes. The term involving
`jump(v*nΛ)` and `mean(∇(u))` survives because the **test** functions can
jump. A model with separate GP traces on neighbouring cells would require
a discontinuous trial field.

## Scope and cost

Use a real scalar test space and a bilinear form involving values and first
derivatives of the scalar trial field. The measures in the form specify the
quadrature rules. Reassemble after changing the mesh, coefficients or rules.
The maps store points and weights as `Float64`. A form that cancels completely,
such as a pure jump of a continuous trial field, raises an error. Individual
rows can still be zero or linearly dependent.

The resulting [linear maps](functionals.md) combine GP values and partials
at quadrature points with sparse weights. A covariance entry can require
all pairs of quadrature points in the supports of the two test functions.
Increasing the quadrature degree can therefore affect both accuracy and cost.
The GP covariance describes the finite sums and excludes quadrature error.
To check sensitivity, vary the quadrature degree while keeping the mesh and
test space fixed.

## API reference

```@docs
weakform
```

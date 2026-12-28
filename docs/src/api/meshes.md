# Mesh integration

Add Ferrite to your Julia environment with `import Pkg; Pkg.add("Ferrite")`.
Loading Ferrite activates an optional extension. A grid supplies the geometry
and quadrature rules. You can apply the resulting functionals to a GP, a mean
function or a basis without choosing finite element degrees of freedom.

## Diffusion on a triangular grid

Consider a temperature field `u` with heat flux `-κ ∇u`. The net outward flux
through each cell boundary equals the integral of the heat source inside the
cell. Here we also want average temperatures and the heat leaving through
each edge of the right wall.

```julia
using AbstractGPs, FunctionalGPs, FunctionalGPs.Notation
import Ferrite

grid = Ferrite.generate_grid(Ferrite.Triangle, (3, 2))
Ω = Cells(grid; order = 3)
∂Ω = CellBoundaries(grid; order = 3)
Γ = Facets(grid, "right"; order = 3)

κ(x) = 1 + x[2]^2
source(x) = -4 - 8x[2]^2
balance = -∫(∂Ω, ∂ₙ; weight = κ)
rhs = integrate(Ω, source)
outflow = -∫(Γ, ∂ₙ; weight = κ)

prior = GP(HalfIntegerMaternKernel(3, [0.7, 0.7]))
fg = FunctionalGaussian(prior; balance, temperature = average(Ω), outflow)
C = cov(fg, :balance, :outflow)
C[1, 2]  # covariance of the first cell balance with the second wall flux
```

The 12 rows of `C` correspond to `entity_ids(Ω)`, the two columns to
`entity_ids(Γ)`. A solver can use `rhs` as the observation vector for
`balance`. Constructing `fg` leaves the GP unconditioned.

To check the sign convention, the exact solution `u(x, y) = x² + y²` has the
source above and outward heat flux `-2(1 + y²)` on the right wall.

```julia
Φ = PolynomialBasis(2; dim = 2)
u = [0.0, 0.0, 0.0, 1.0, 0.0, 1.0]
@assert designmatrix(balance, Φ) * u ≈ rhs
@assert designmatrix(outflow, Φ) * u ≈ fill(-8 / 3, 2)
```

## Choosing the rows

| Constructor | One row per | Optional second argument |
|---|---|---|
| `Cells(grid)` | Cell interior | Cell set name or cell indices |
| `CellBoundaries(grid)` | Entire boundary of a cell | Cell set name or cell indices |
| `Facets(grid)` | Unique facet, including interior facets | Facet set name or collection of `Ferrite.FacetIndex` values |

For example, `Cells(grid, [5, 2])` selects cell 5 followed by cell 2.
Named sets use Ferrite's iteration order. To select only an exterior wall,
use its tag as in `Facets(grid, "right")`. Supply each entity at most once.

- `∫(Ω)` integrates a scalar field. `average(Ω)` divides by each entity's
  quadrature measure. `integrate(Ω, f)` returns numerical integrals of a
  known scalar function on the same points. Points are vectors even in 1D.
- `∫(Γ, ∂ₙ)` uses the outward normal of the selected cell at each quadrature
  point. For an interior facet, specifying the other incident cell reverses
  the sign. By default the first incident cell in grid order sets the orientation.
- `CellBoundaries` samples each shared facet once. Its normal derivative enters
  the two cell balances with opposite signs, so interior contributions cancel
  in their sum. Scalar integrals use the same sign on both sides. A weight
  such as `κ` is sampled at construction and multiplies the derivative. This
  assumes a single value of the flux on the shared facet.

Without `FunctionalGPs.Notation`, write `QuadratureFunctional(Ω)` and
`NormalDerivativeIntegral(Γ; weight = κ)`.

## Accuracy and cost

Use a conforming, full-dimensional `Ferrite.Grid` with a single cell type.
The extension copies physical points, weights and normals to Float64 arrays.
Rebuild the rules after moving or refining the mesh. The default `order = 2`
selects Ferrite's reference rule for the shape. The number of points and
polynomial exactness depend on the shape, and some rules have negative weights.

The GP covariance describes the **finite weighted sums** defined by those
rules. Shared facets cancel even at low order, but the integrated source and
boundary flux need not agree for a general solution. There is no automatic
quadrature error estimate. To assess sensitivity, increase the order on a
fixed mesh and compare the covariance entries or predictions of interest.

Geometry is prepared up front. The sparse [linear maps](functionals.md)
keep covariance access lazy. A single scalar integral covariance between
rules with `p` and `q` points can require `p * q` kernel evaluations.
The Vecchia bridge uses quadrature centroids as representative coordinates,
including boundary centroids for cell balances. You can override these with
`coordinates = (; balance = get_coordinates(Ω))` to use cell centers.

## API reference

```@docs
Cells
Facets
CellBoundaries
entity_ids
average
integrate
NormalDerivativeIntegral
FunctionalGPs.Notation.∂ₙ
```

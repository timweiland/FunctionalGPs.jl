# Functionals

Linear functionals are the core abstraction in FunctionalGPs.jl. A linear functional maps a function to a finite-dimensional vector. The most common examples are:

- **Point evaluation**: Evaluate a function at specific input locations
- **Integration**: Integrate a function over specified domains
- **Derivative evaluation**: Evaluate derivatives at specific locations (via composition with differential operators)

## Creating Functionals

### Point Evaluation

```julia
using FunctionalGPs

# Evaluate at three points
X = [0.0, 0.5, 1.0]
δ = EvaluationFunctional(X)
```

### Integration

```julia
using FunctionalGPs

# Integrate over an interval
∫ = VectorizedLebesgueIntegral(Interval(0.0, 1.0))

# Integrate over multiple intervals
intervals = [Interval(0.0, 1.0), Interval(1.0, 2.0)]
∫_vec = VectorizedLebesgueIntegral(intervals)

# `IntegralFunctional` is a shorter alias for the same type
∫ = IntegralFunctional(Interval(0.0, 1.0))
```

### Quadrature and line integrals

Use [`LineIntegral`](@ref) for scalar measurements along arbitrary straight
segments. A single segment gives a length-one output. A vector of endpoint
pairs gives one measurement per pair, in input order.

```julia
using FunctionalGPs, AbstractGPs, KernelFunctions
import KernelFunctions: ⊗

a, b = [0.0, 0.1], [1.0, 0.8]
rays = LineIntegral([(a, b), ([0.2, 1.0], [0.7, 0.0])]; panels = 12)
line_average = LineIntegral(a, b; average = true)
probe = EvaluationFunctional([[0.5, 0.5]])
k = SqExponentialKernel() ⊗ SqExponentialKernel()
joint = FunctionalGaussian(GP(k); rays, probe)
cross = cov(joint, :probe, :rays)[1, 2]

# Integrate the x derivative of the field along the same paths.
dx = rays ∘ PartialDerivative((1, 0))
gradient_cross = dx(probe(k))[1, 1]
```

Coordinates can be real scalars or vectors of any common positive dimension,
including 3D. The default measures `∫ f(x) ds` with respect to arc length.
Reversing the endpoints preserves the measurement. Set `average = true` to
divide by the segment length. A zero-length segment has zero integral and
raises an error for an average.

Each segment uses two Gauss–Legendre nodes per equal panel (eight panels by
default). Each node gets weight `length / (2 * panels)` for the integral
or `1 / (2 * panels)` for the average. This fixed rule has no error estimate.
Try doubling `panels` and comparing the entries you need, especially for long
rays or short kernel length scales. For exact axis-aligned integration with
supported separable kernels, use [`TensorProductFunctional`](@ref).

Use [`QuadratureFunctional`](@ref) for your own nodes and signed weights,
including surface or volume rules. Include any geometric Jacobian and
normalization in the weights.

```julia
using FunctionalGPs, SparseArrays

X = [0.0, 0.5, 1.0]
Q = QuadratureFunctional(X, [1, 4, 1] / 6)
batch = QuadratureFunctional([(X, [1, 4, 1] / 6), ([0.0, 1.0], [-1, 1])])
# The same two measurements using a shared node list.
shared = QuadratureFunctional(X, sparse([1/6 4/6 1/6; -1 0 1]))
```

Both constructors return [`LinearMapFunctional`](@ref) instances of the form
`W * EvaluationFunctional(X)`. Matrix row `i` defines output `i` and column
`j` weights node `X[j]`. For separate rules, the constructor concatenates
their node vectors in rule order and builds sparse weights with one stored
entry per node. For a grid, pass `vec(nodes)` and `vec(weights)` in matching
Julia column-major order. Each vector-valued point counts as one node.

The map preserves the base evaluation's storage and operator support.
Generic kernels may still assemble a dense matrix over all nodes. See
[`examples/tomography.jl`](https://github.com/timweiland/FunctionalGPs.jl/blob/main/examples/tomography.jl)
for a small joint point and ray example using lazy separable factors.

For cell averages, boundary integrals and fluxes on a Ferrite grid, see
[Mesh integration](meshes.md).

### Triangle integrals

Use [`TriangleIntegral`](@ref) to measure a scalar field over flat triangles in
2D or 3D. A list of vertex triples gives one output per triangle. The same
quadrature nodes and weights define each measurement in the mean, the
face–face covariance and the covariance with point observations.

```julia
using FunctionalGPs, AbstractGPs

a, b, c, d = [0.,0.,0.], [1.,0.,0.], [0.,1.,0.], [0.,0.,1.]
faces = TriangleIntegral([(a, b, c), (a, b, d)]; degree = 6, average = true)
probe = EvaluationFunctional([[0.2, 0.3, 0.1]])
k = HalfIntegerMaternKernel(2, ones(3))
joint = FunctionalGaussian(GP(k); faces, probe)
cov(joint, :faces, :probe)
```

Omit `average = true` for integrals in physical area units. The positive
Xiao–Gimbutas rules use 1, 3, 6, 7, 12, 16, 25, 33 or 55 points for degrees
1, 2, 4, 5, 6, 8, 10, 12 or 16 respectively. Doubling the number of nodes
per face roughly quadruples the work for a dense face covariance block.

#### Choosing a rule for a Matérn field

For radial Matérn 3/2 and 5/2, pass the kernel to choose a rule for each face.
The lengthscales can differ by coordinate.

```julia
using FunctionalGPs

k = HalfIntegerMaternKernel(2, [0.8, 0.6])
a, b, c = [0., 0.], [1., 0.], [0., 1.]
Q = TriangleIntegral(k, [(a, b, c), (a, b/8, c/8)]; tol = 1e-3, average = true)
Q(Q(k))
```

The budget controls the RMS difference between the exact and approximate
**face averages of the same centered prior draw**. For an area integral,
scale the budget by the face area. Check the effect on posterior quantities
separately. Derivative observations need their own error analysis.

The selector tries the cheapest rule first. If degree 16 is insufficient,
it splits the triangle into four equal parts and retries on the smaller
triangles. Each level can quadruple the node count. The default allows
three levels and `maxdepth` can range from zero to four. A failed search
raises an error. Rebuild the functional when the kernel parameters change.

##### Where the estimate comes from

Scale the coordinates by the inverse lengthscales. Let `A` map a unit
equilateral triangle to the scaled face in an orthonormal basis of its
plane. Write `J` for its area ratio and `s` for its largest singular
value. Let `μ` be the difference between uniform probability on the
reference triangle and the normalized discrete rule. The squared error is
the spectral integral of `|μ̂(ω)|² S(A⁻ᵀω)/J`, up to Fourier normalization.
In the plane the spectral density is proportional to `(2ν + |ω|²)^(-ν-1)`.
Radial monotonicity therefore bounds the RMS error by `s/√J` times that
on a uniformly scaled reference triangle of side `s`.

For this uniformly scaled triangle, the squared error divided by `s^(2ν)`
increases as `s` decreases to zero. The only scale dependence in the
normalized spectral integral is the factor `(2νs² + |ω|²)^(-ν-1)`. In
physical space each candidate rule integrates polynomials up to at least
`floor(ν)` exactly. Integrating the Taylor expansion of the kernel against
`μ` in both arguments therefore cancels every lower power. The limiting
squared constant is the integral of `c |x-y|^(2ν)` against `μ(x) μ(y)`,
with `c = √3` for 3/2 and `c = -5^(5/2)/45` for 5/2.

Multiply the square root of that constant by `s^(ν+1)/√J` for the estimated
RMS bound. Tests recompute the constants from triangle moments. For
subdivision the triangle inequality bounds the error of the average by the
largest child error. This derivation assumes exact arithmetic. The stored
rules and numerical constants have finite precision.

### Derivative Evaluation

Compose an evaluation functional with a differential operator:

```julia
using FunctionalGPs

δ = EvaluationFunctional([0.0, 0.5, 1.0])
∂x = PartialDerivative((1,))
δ_dx = δ ∘ ∂x  # Evaluate the first derivative
```

### Spatially varying coefficients

[`MultiplyBy`](@ref) multiplies a scalar field by a deterministic real
coefficient. Pass a constant or a callable taking the same scalar or vector
as the field. For advection, the coefficient multiplies the derivative and
only its values are needed.

```julia
using FunctionalGPs, AbstractGPs, KernelFunctions

X = [[-0.4, 0.1], [0.2, 0.5], [0.8, -0.3]]
δ = EvaluationFunctional(X)
Dx, Dy = PartialDerivative((1, 0)), PartialDerivative((0, 1))
advection = MultiplyBy(x -> -x[2]) ∘ Dx + MultiplyBy(x -> x[1]) ∘ Dy
prior = GP(Matern52Kernel())
joint = FunctionalGaussian(prior; values = δ, transport = δ ∘ advection)
cross = cov(joint, :values, :transport)
```

Order matters. `A ∘ Dx` gives `a ∂₁u`, while `Dx ∘ A` gives
`a ∂₁u + (∂₁a) u`. For the latter, supply `derivative(x, α)` for the
coefficient. The tuple `α` counts derivatives along each coordinate, so
`(2, 1)` requests two derivatives in the first coordinate and one in the
second. A scalar input uses a one-element tuple such as `(1,)`.
The product rule can request every nonzero sub-index up to the applied
partial, including mixed partials. Return a finite real number, including
zero for a known vanishing derivative. Return `nothing` for an unavailable
order to get an error identifying the missing index. Real constants have
exact zero derivatives. The package performs no numerical differentiation.

For diffusion with `κ(x) = 1 + x[1]^2`, the negative divergence of the flux
is `-κ Δu - 2x[1] ∂₁u`. In two dimensions, [`Laplacian`](@ref) sums the two
pure second partials. Both expressions below give the same covariance.

```julia
using FunctionalGPs, AbstractGPs, KernelFunctions

Dx, Dy = PartialDerivative((1, 0)), PartialDerivative((0, 1))
κ(x) = 1 + x[1]^2
dκ(x, α) = α == (1, 0) ? 2x[1] : α == (0, 1) ? zero(x[1]) : nothing
A = MultiplyBy(κ; derivative = dκ)
diffusion = -sum(D -> D ∘ A ∘ D, (Dx, Dy))
expanded = -(A ∘ Laplacian(2)) - MultiplyBy(x -> 2x[1]) ∘ Dx
δ = EvaluationFunctional([[0.3, 0.1], [-0.4, 0.7]])
k = Matern52Kernel()
@assert Matrix((δ ∘ diffusion)(δ(k))) ≈ Matrix((δ ∘ expanded)(δ(k)))

path = LineIntegral([0.0, 0.0], [1.0, 0.5]; panels = 4)
joint = FunctionalGaussian(GP(k); values = δ, integrated = path ∘ diffusion)
cross = cov(joint, :values, :integrated)
```

[`QuadratureFunctional`](@ref) and [`LineIntegral`](@ref) evaluate the
operated field at the nodes before applying the quadrature weights.
Analytic integration of a spatial coefficient is unsupported. If you have
already sampled the coefficient, use `Diagonal(κ.(X)) * (δ ∘ Dx)` with
`LinearAlgebra`. The sampled weights are fixed and never differentiated.
Evaluation uses diagonal maps over the underlying covariance, retaining
its native products. Coefficients should be deterministic and inputs
should be treated as fixed.

The kernel must support the requested field derivatives on each argument.
For example, Matérn-5/2 supports second derivatives on each side.
Zero and constant prior means support differentiation. A custom mean can
be multiplied and sampled, but differentiating `AbstractGPs.CustomMean`
is unsupported. See the [heterogeneous diffusion example](https://github.com/timweiland/FunctionalGPs.jl/blob/main/examples/heterogeneous_diffusion.jl)
for a comparison against sampled maps on the full joint covariance.

#### Weighting selected outputs

For a multi-output kernel, apply `Select(i)` first on each argument.
Each selected scalar field can have its own coefficient. For example, the
following observations mix two independent outputs as `x u₁ + (1-x) u₂`
and differentiate the first weighted output as `u₁ + x ∂ₓu₁`.

```julia
using FunctionalGPs, AbstractGPs, KernelFunctions

E = EvaluationFunctional([0.0, 0.3, 0.8])
M = MultiplyBy(identity; derivative = (x, α) -> α == (1,) ? one(x) : zero(x))
mixed = (E ∘ M ∘ Select(1)) + (E ∘ MultiplyBy(x -> 1 - x) ∘ Select(2))
slope = E ∘ PartialDerivative((1,)) ∘ M ∘ Select(1)
prior = GP(BlockDiagonalKernel(SqExponentialKernel(), Matern32Kernel()))
joint = FunctionalGaussian(prior; mixed, slope)
cross = cov(joint, :mixed, :slope)
```

The coefficient acts on the selected output only. Applying `MultiplyBy`
directly to an unselected multi-output field raises an error.

## Combining Functionals

Functionals can be combined using three operators:

| Operator | Description | Example |
|----------|-------------|---------|
| `+` | Sum of functionals (same output shape required) | `δ1 + δ2` |
| `∘` | Composition with differential operators | `δ ∘ ∂x` |
| `⊗` | Tensor product for separable domains | `δ_x ⊗ ∫_y` |

### Stacking Functionals

Use [`StackedLinearFunctional`](@ref) to combine functionals with different output shapes:

```julia
δ = EvaluationFunctional(X)
∂x = PartialDerivative((1,))
δ_dx = δ ∘ ∂x

# Stack function values and derivative observations
stacked = StackedLinearFunctional(δ, δ_dx)
```

### Tensor Products

Use `⊗` for multi-dimensional domains with separable structure:

```julia
# Evaluate at x, integrate over y (axis-aligned line integrals)
k = k_x ⊗ k_y  # Tensor product kernel
δ_x = EvaluationFunctional(x_points)
∫_y = VectorizedLebesgueIntegral(y_intervals)
ℒ = δ_x ⊗ ∫_y
```

### Weighted Observations

[`LinearMapFunctional`](@ref) applies a fixed real matrix to a functional's
output. Use it for weighted averages, contrasts, selection, or aggregation:

```julia
using SparseArrays

L = EvaluationFunctional([0.0, 0.5, 1.0])
W = sparse([0.5 0.5 0.0; 0.0 -1.0 1.0])
weighted = LinearMapFunctional(W, L)  # also W * L
weighted_derivatives = weighted ∘ PartialDerivative((1,))
```

The definition is `weighted(f) = W * vec(L(f))`. `W` must have
`prod(output_shape(L))` columns; the resulting shape is `(size(W, 1),)`.
Tensor-product outputs use Julia's column-major flattening order. Weights may
also mix entries from a `StackedLinearFunctional`. Nested maps, scalar scaling,
sums, and operator composition work with the same functional algebra.

For another functional `M` and matrix `V`, the mean and cross-covariance are

```math
\mathbb{E}[W Lf] = W\,\mathbb{E}[Lf], \qquad
\operatorname{Cov}(W Lf, V Mf) = W\,\operatorname{Cov}(Lf,Mf)\,V^\mathsf{T}.
```

Use mapped functionals directly in `LinearObservation` and `FunctionalGaussian`;
their cross-covariances with ordinary evaluations, derivatives, and integrals
are assembled automatically. For example:

```julia
using AbstractGPs, KernelFunctions

prior = GP(SqExponentialKernel())
points = EvaluationFunctional([0.25])
joint = FunctionalGaussian(prior; weighted = weighted, points = points)
cross = cov(joint, :weighted, :points)
post = condition_on_observation(prior, weighted, [0.3, -0.1]; noise = 0.01)
```

Covariance matrices and rectangular cross-covariances can be prepared directly
for downstream consumers without constructing a posterior or factorising:

```julia
using LinearAlgebra

C = weighted(weighted(prior.kernel))
R = weighted(points(prior.kernel))
entry = C[1, 2]
block = C[[1, 2], [2]]
column = R[:, 1]
variances = diag(C)
```

Entries, selected blocks/columns, views, and diagonals evaluate only the
underlying entries needed by the queried nonzero weight rows. A doubly mapped
entry with row support sizes `s` and `t` evaluates `s*t` base entries, rather
than the full base covariance. CSC weights have cached row indices; zero
weights in dense rows and explicitly stored sparse zeros are skipped too.
Treat weights as fixed: they are stored by reference, and changing sparse
structure after constructing a covariance invalidates the row index cache.
Repeated queries may recompute entries; this is not a covariance-value cache.

For genuinely dense weights, one mapped entry may inherently need the whole
base covariance. Full matrix-vector and dense matrix products apply the factors
in turn, using the base's native operator. The wrapper does not request a dense
base, but the operator's cost and internal materialisation depend on its
implementation; full products can evaluate more entries than a local query.
For Vecchia ordering, supply explicit representative coordinates for each
mapped output as shown in [Vecchia neighborhoods](@ref).

The wrapper preserves the underlying representation. Ordinary scalar point
kernels can be evaluated on demand. Uniform-range Toeplitz construction
evaluates its first column, compact kernels can assemble sparse entries up
front, and custom bulk-only kernels may still allocate a dense matrix.
No linear-map covariance construction invokes inference or factorisation.

Standalone dense conditioning remains an optional convenience. An arbitrary
map generally destroys Toeplitz/Kronecker structure in the resulting covariance,
and factorisation may materialise it. Rank-deficient maps are allowed, but may
need observation noise to obtain a positive-definite covariance. Noise passed to an observation
is already in mapped coordinates: map any input noise covariance separately
as `W * Σ * transpose(W)`. Means and kernels must be supported by the underlying
functional; the wrapper does not add new integration or differentiation rules.

See [`examples/weighted_observations.jl`](https://github.com/timweiland/FunctionalGPs.jl/blob/main/examples/weighted_observations.jl)
for a complete example combining sparse weighted observations with point values.

## API Reference

### Point Evaluation

```@docs
EvaluationFunctional
```

### Integration

```@docs
VectorizedLebesgueIntegral
IntegralFunctional
QuadratureFunctional
LineIntegral
TriangleIntegral
```

### Differential Operators

```@docs
PartialDerivative
MultiplyBy
Laplacian
AbstractLinearFunctionOperator
```

### Combining Functionals

```@docs
StackedLinearFunctional
LinearMapFunctional
TensorProductFunctional
SumLinearFunctional
LinFctlLinFuncOpConcat
```

### Abstract Types

```@docs
AbstractLinearFunctional
AbstractSumLinearFunctional
AbstractLinFctlLinFuncOpConcat
```

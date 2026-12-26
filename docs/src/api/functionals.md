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
average = LineIntegral(a, b; average = true)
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

### Derivative Evaluation

Compose an evaluation functional with a differential operator:

```julia
using FunctionalGPs

δ = EvaluationFunctional([0.0, 0.5, 1.0])
∂x = PartialDerivative((1,))
δ_dx = δ ∘ ∂x  # Evaluate the first derivative
```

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
This interface is suitable for
downstream selected-entry or operator-based approximations. It does not add a
Vecchia neighbourhood/coordinate policy for mapped observations.

The wrapper preserves whatever representation the underlying functional
constructs. The existing stationary and tensor-product paths are lazy, except
that uniform-range Toeplitz construction evaluates its first column. Existing
generic `kernel_evaluate_evaluate` fallbacks call `kernelmatrix`, which may
assemble a full dense base matrix; compact-kernel evaluation and integration
eagerly assemble sparse entries. These underlying assembly paths are unchanged.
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
```

### Differential Operators

```@docs
PartialDerivative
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

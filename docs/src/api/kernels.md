# Kernels

FunctionalGPs.jl provides specialized kernel implementations optimized for linear functional operations (evaluation, differentiation, integration).

## Overview

The kernels module offers:
- **Matérn kernels** with half-integer smoothness and analytic derivatives
- **Wendland kernels** with compact support for sparse computations
- **Kernel trait system** for automatic algorithm selection

All kernels integrate with [KernelFunctions.jl](https://github.com/JuliaGaussianProcesses/KernelFunctions.jl) and can be used anywhere a `Kernel` is expected.

## Correlated outputs

Use `OperatorKernel` when several fields share a latent process. For example,
a stream function ψ gives a divergence-free velocity field with components
`(∂ᵧψ, -∂ₓψ)`. Apply `Select(i)` first (rightmost in a composition), then
take any further spatial derivatives and evaluate the result.

```julia
using AbstractGPs: GP
using FunctionalGPs, LinearAlgebra, Statistics

Dx, Dy = PartialDerivative((1, 0)), PartialDerivative((0, 1))
k = HalfIntegerMaternKernel(2, [0.8, 0.8])
velocity = OperatorKernel(k, (Dy, -Dx))
X = [[0.0, 0.0], [0.3, 0.4]]
Y = [[0.4, -0.2], [-0.3, 0.6], [0.2, 0.5]]
δ = EvaluationFunctional(X)
u = δ ∘ Select(1)
v = EvaluationFunctional(Y) ∘ Select(2)
divergence = (δ ∘ Dx ∘ Select(1)) + (δ ∘ Dy ∘ Select(2))
field = FunctionalGaussian(GP(velocity); u, v, divergence)

C = cov(field, :u, :v)
@assert C[1, 1] ≈ velocity((X[1], 1), (Y[1], 2))
@assert maximum(abs, diag(cov(field, :divergence))) < 1.0e-12
```

The two derivatives in the divergence act on the selected components.
Each component already takes one derivative of ψ, so observing the divergence
requires a kernel that supports two derivatives per argument. See
`examples/divergence_free.jl` for the cross-covariance checks.

### Spatially varying projections

Use [`MultiplyBy`](@ref) inside a row to mix fields with weights that depend
on location. For example, a sensor oriented at angle `θ(x)` measures
`p = cos(θ) u + sin(θ) v`. This third output shares the stream function
with both velocity components.

```julia
using AbstractGPs: GP
using FunctionalGPs, Statistics

Dx, Dy = PartialDerivative((1, 0)), PartialDerivative((0, 1))
θ(x) = x[1] + 2x[2]
M = MultiplyBy(x -> cos(θ(x)); derivative = (x, α) -> α == (1, 0) ? -sin(θ(x)) : nothing)
N = MultiplyBy(x -> sin(θ(x)); derivative = (x, α) -> α == (1, 0) ? cos(θ(x)) : nothing)
k = HalfIntegerMaternKernel(2, [0.8, 0.8])
K = OperatorKernel(k, (Dy, -Dx, M ∘ Dy - N ∘ Dx))
x, y = [0.2, 0.3], [0.4, -0.2]
δ = EvaluationFunctional([x, y])
field = FunctionalGaussian(GP(K); p = δ ∘ Select(3), dp = δ ∘ Dx ∘ Select(3))
@assert cov(field, :p)[1, 2] ≈ cos(θ(x)) * K((x, 1), (y, 3)) +
    sin(θ(x)) * K((x, 2), (y, 3))
```

The order matters. `M ∘ Dy` weights the derivative, while `Dx ∘ M`
differentiates the product. The later `Dx` on output 3 differentiates
both the orientation and the velocity. Supply callbacks for the coefficient
derivatives you need. Here only the first x partial is available.
Use quadrature to integrate a spatially weighted output.

### Independent latents and two fidelities

For independent latent processes with kernels `kₗ`, supply one operator row
per output and one column per latent. The outputs and their blocks are

```math
u_i(x) = \sum_\ell D_{i\ell} f_\ell(x), \qquad
K_{ij}(x,y) = \sum_\ell D_{i\ell}^x D_{j\ell}^y k_\ell(x,y).
```

A real coefficient multiplies the identity. The following model shares
`f₁` between fidelities, with an independent discrepancy `f₂` at high fidelity.
The low, cross and high covariance kernels are `k₁`, `ρ k₁` and `ρ² k₁ + k₂`.

```julia
using AbstractGPs: GP
using FunctionalGPs, KernelFunctions, Statistics

k1, k2 = Matern52Kernel(), Matern32Kernel()
ρ = 0.8
K = OperatorKernel((k1, k2), [1 0; ρ 1])
X, Y = [0.1, 0.3, 0.6], [0.2, 0.7]
low = EvaluationFunctional(X) ∘ Select(1)
high = EvaluationFunctional(Y) ∘ Select(2)
fg = FunctionalGaussian(GP(K); low, high)
@assert cov(fg, :low, :high)[1, 2] ≈ ρ * k1(X[1], Y[2])
@assert cov(fg, :high)[1, 1] ≈ ρ^2 + 1
```

Equivalently, pass `((Identity(), nothing), (ρ * Identity(), Identity()))`.
Use `0` or `nothing` for an absent coupling. Only shared latents contribute to
a block. For independent outputs with separate kernels, use
`BlockDiagonalKernel(k1, k2)`.

Construction caches one scalar kernel per ordered output pair. Swapping the
outputs also swaps the spatial arguments in the covariance symmetry relation.
For observations, `Select` resolves the scalar block before matrix assembly,
preserving its lazy or structured representation. Linear maps and quadrature
can be composed with selections just as with scalar derivatives. Treat the
kernels and coefficients as fixed and reconstruct after parameter changes.

Use scalar kernels on a common input space. Coefficients must be finite real
scalars at each point. `MultiplyBy(0)` omits a coupling, while a callable that
vanishes at some points still participates in differentiation. The scalar
derivative rules and smoothness limits apply to each active latent. Nested
output selections and bare functions inside operator rows are unsupported.

### Multi-output kernel API

```@docs
MultiOutputKernel
OperatorKernel
BlockDiagonalKernel
n_outputs
Select
```

### Implementing a multi-output kernel

Define `n_outputs(k)` and return a scalar kernel for each ordered pair of
outputs. This lets `Select` resolve the requested block before evaluation.

```@docs
FunctionalGPs._block
```

## Matérn Kernels

The Matérn family provides tunable smoothness via the parameter ν. Half-integer values (ν = 1/2, 3/2, 5/2, ...) admit closed-form expressions.

```@docs
HalfIntegerMaternKernel
```

### Native KernelFunctions Matérn kernels

Native `Matern12Kernel` (also named `ExponentialKernel`), `Matern32Kernel`,
`Matern52Kernel`, and `Matern72Kernel` (when available in KernelFunctions) support
the same analytic **1D** derivatives and interval integrals as
`HalfIntegerMaternKernel`. `MaternKernel(ν = p + 1/2)` is also supported for
non-negative integer `p`; other values of ν do not have an analytic implementation
here.

```julia
using FunctionalGPs, KernelFunctions

k = with_lengthscale(Matern52Kernel(), 0.6)
δ = EvaluationFunctional([0.0, 0.3, 0.8])
∂ = PartialDerivative((1,))
∫ = VectorizedLebesgueIntegral([Interval(0.0, 0.4), Interval(0.4, 0.8)])
observations = StackedLinearFunctional([δ, δ ∘ ∂, ∫])
K = observations(observations(k))
```

The analytic 1D paths require `Euclidean()` distance and accept an untransformed
kernel, `ScaleTransform(s)` (including scalar `with_lengthscale`), or a
one-element `ARDTransform([s])`. Scales must be finite and positive, with
lengthscale `ℓ = 1/s`. Lengthscale derivatives propagate through these paths.
Other metrics, including `SqEuclidean` and `WeightedEuclidean`, are rejected for
analytic operations rather than replaced with a different metric. General input
transforms and differentiation with respect to ν are not supported.

In 1D with ν = p + 1/2, `PartialDerivative` enforces a maximum **process observation**
order of p on each argument, including when operators are composed. For example,
Matérn-3/2 supports a first derivative observation but a second derivative
observation has no finite variance. The lower-level `derivative(k, n, m)`
computes partials of the **kernel function** through total order `n + m ≤ 2p`.
Thus `derivative(k, 2, 0)` exists for Matérn-3/2 even though
`PartialDerivative((2,))(k)` is invalid. These limits apply to native and
`HalfIntegerMaternKernel` kernels. Odd derivatives vanish at coincidence.

Native point evaluation retains the original kernel's metric, scales, and input
dimension. Supported 1D kernels use the analytic matrix machinery, including safe
coincident-input limits for lengthscale derivatives; other cases use
KernelFunctions matrix assembly.

Scalar 1D evaluation and derivative matrices retain stationary or signed-stationary
lazy representations (Toeplitz on uniform grids where applicable). Interval
integrals remain lazy sums of these matrices. Use scalar point collections for
the structured 1D derivative path.

### Radial Matérn derivatives in multiple dimensions

Use a multi-index with one entry per coordinate. For example,
`PartialDerivative((1, 1, 0))` differentiates once along each of the first two
axes in 3D. For left and right operators `A` and `B`, the kernel
`A(B(k; arg = 2); arg = 1)` gives their cross-covariance. The default is
`arg = 2`. Operators on the same side accumulate their orders.

For every nonnegative integer `p`, a radial Matérn with `ν = p + 1/2` supports
**total order at most p on each argument**. This is the mean-square
smoothness requirement for observing a derivative of the process. For example,
`(2, 1)` is third order, so a Matérn-7/2 supports this observation on both
sides of a covariance. Chaining one more partial on either side would require
at least Matérn-9/2. Matérn-1/2 supports values only.

| ν | KernelFunctions constructor | Maximum order per argument |
|---|---|---|
| 3/2 | `Matern32Kernel()` | 1 |
| 5/2 | `Matern52Kernel()` | 2 |
| 7/2 | `Matern72Kernel()` when available | 3 |
| 9/2 | `MaternKernel(; ν = 4.5)` | 4 |
| p + 1/2 | `MaternKernel(; ν = p + 0.5)` | p |

`HalfIntegerMaternKernel(p, lengthscales)` supports the same orders.
Use native Euclidean kernels directly or with a single `ScaleTransform(s)`
or `ARDTransform(s)`. Equivalently, `with_lengthscale` takes a scalar or
one lengthscale per coordinate. For `HalfIntegerMaternKernel`, supply one
lengthscale per coordinate directly. Scales and lengthscales must be finite
and positive. Other metrics and transforms are unsupported.

Pass an explicit vector of real coordinate vectors to `EvaluationFunctional`.
For `kernel_evaluate_evaluate` with a partial derivative kernel, a matrix
with one point per row is also accepted. Use explicit points in place of
`FactorizedGrid` for radial derivatives.

Derivatives use the scaled Euclidean distance and analytical limits at repeated
points. Odd total derivatives vanish there. With unit variance and lengthscale
`ℓᵢ`, the variance of a first partial along axis `i` is
`ν / ((ν - 1) * ℓᵢ^2)`. Radial box integrals remain unsupported. For a
separable process with factorwise derivatives and integrals, construct
`k1 ⊗ k2` explicitly. This changes the covariance model.

The derivative kernel precomputes the Cartesian terms and polynomial
coefficients. For combined multi-index `α`, there are
`prod(1 + div(a, 2) for a in α)` terms. High orders across many axes can
therefore be expensive. Even with exact coefficient construction, high
derivatives can overflow or lose precision when terms of opposite sign nearly
cancel. Use `BigFloat` points and lengthscales when checking large orders.
There is no small-distance cutoff.

### Interior Laplacians and boundary normals

On the unit disk, the outward unit normal equals the boundary point. The
following example assembles both observation types at irregularly spaced
locations. The same Laplacian can be written as
`PartialDerivative((2, 0)) + PartialDerivative((0, 2))`.

```julia
using AbstractGPs: GP
using FunctionalGPs, KernelFunctions, LinearAlgebra, Statistics

X = [[-0.4, 0.1], [0.2, 0.5], [0.1, -0.3]]
Y = [[cos(t), sin(t)] for t in (0.0, 0.8, 2.4, 4.7)]
Δ = LinearDifferentialOperator{1}(Dict(1 => Dict((2, 0) => 1.0, (0, 2) => 1.0)))
interior = EvaluationFunctional(X) ∘ Δ
boundary = DirectionalDerivativeFunctional(Y, Y)
k = with_lengthscale(Matern52Kernel(), 0.7)
fg = FunctionalGaussian(GP(k); interior, boundary)

K = cov(fg, :interior, :boundary)
@assert size(K) == (3, 4)
@assert K[1, 2] ≈ cov(fg, :boundary, :interior)[2, 1]
variances = diag(cov(fg, :interior))
weighted = K * ones(length(Y))
```

For a shared direction use, for example,
`DirectionalDerivativeFunctional(X, [2.0, 0.0])` for twice the horizontal
derivative. Directions are **not normalized**. The functional sums sparse
diagonal maps of coordinate partials. Derivative covariance blocks support
lazy indexing, diagonal extraction and matrix-vector products. A full matvec
still visits all point pairs. Ordinary native multidimensional value-only
blocks retain KernelFunctions matrix assembly. No inference or factorization
is needed to access these blocks.

```@docs
DirectionalDerivativeFunctional
```

### Biharmonic observations

The biharmonic operator applies the Laplacian twice. It requires a fourth
derivative observation on each argument, so its self-covariance uses eighth
derivatives of the kernel. A Matérn-9/2 is sufficient.

```julia
using AbstractGPs: GP
using FunctionalGPs, LinearAlgebra, Statistics

X = [[-0.4, 0.1], [0.2, 0.5], [0.1, -0.3]]
Y = [[cos(t), sin(t)] for t in (0.0, 0.8, 2.4, 4.7)]
k = HalfIntegerMaternKernel(4, [1.0, 1.0])
Δ² = PartialDerivative((4, 0)) + 2 * PartialDerivative((2, 2)) + PartialDerivative((0, 4))
fg = FunctionalGaussian(GP(k);
    values = EvaluationFunctional(X),
    interior = EvaluationFunctional(X) ∘ Δ²,
    boundary = DirectionalDerivativeFunctional(Y, Y),
)

A = cov(fg, :interior)
C = cov(fg, :interior, :values)
N = cov(fg, :interior, :boundary)
@assert diag(A) ≈ fill(9^4 * (2 * 4 * 6 * 8) / (7 * 5 * 3), length(X))
@assert diag(C) ≈ fill(9^2 * (2 * 4) / (7 * 5), length(X))
@assert N[1, 2] ≈ cov(fg, :boundary, :interior)[2, 1]
```

### Derivative Kernels

Derivatives of Matérn kernels are computed analytically:

```@docs
derivative
DerivativeKernel1D
```

## Wendland Kernels

Wendland kernels are compactly supported (exactly zero beyond a radius), enabling sparse kernel matrices for large-scale problems.

```@docs
WendlandKernel
WendlandPolynomial
```

## Compact Kernels

The compact kernel hierarchy provides the foundation for Wendland and other compactly-supported kernels.

### Abstract Types

```@docs
AbstractCompactKernel
AbstractCompactRadialKernel
AbstractCompactSignedRadialKernel
```

### Concrete Types

```@docs
CompactPolynomialKernel
CompactSignedPolynomialKernel
```

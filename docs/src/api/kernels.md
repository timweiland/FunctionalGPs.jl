# Kernels

FunctionalGPs.jl provides specialized kernel implementations optimized for linear functional operations (evaluation, differentiation, integration).

## Overview

The kernels module offers:
- **Matérn kernels** with half-integer smoothness and analytic derivatives
- **Wendland kernels** with compact support for sparse computations
- **Kernel trait system** for automatic algorithm selection

All kernels integrate with [KernelFunctions.jl](https://github.com/JuliaGaussianProcesses/KernelFunctions.jl) and can be used anywhere a `Kernel` is expected.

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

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

The analytic paths require `Euclidean()` distance and accept an untransformed
kernel, `ScaleTransform(s)` (including scalar `with_lengthscale`), or a
one-element `ARDTransform([s])`. Scales must be finite and positive, with
lengthscale `ℓ = 1/s`. Lengthscale derivatives propagate through these paths.
Other metrics, including `SqEuclidean` and `WeightedEuclidean`, are rejected for
analytic operations rather than replaced with a different metric. General input
transforms and differentiation with respect to ν are not supported.

For ν = p + 1/2, `PartialDerivative` enforces a maximum **process observation**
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
KernelFunctions matrix assembly. A multidimensional radial
Matérn kernel is **not a tensor product**: multidimensional radial derivatives and
box integrals are not implemented. To model a separable process, explicitly
construct `k1 ⊗ k2`; its 1D factors can use the analytic derivative and integral
machinery. This is a different covariance model from a radial Matérn.

Covariance construction does not perform inference or factorization. Supported
1D evaluation and derivative matrices retain stationary or signed-stationary lazy
representations (Toeplitz on uniform grids where applicable); interval integrals
remain lazy sums of these matrices. Entries and selected blocks can be requested
without materializing the full covariance. Point evaluation in multiple dimensions
or with unsupported metrics/parameters still uses the existing eager `kernelmatrix`
fallback.
Derivative evaluation with vector-valued points also retains the existing eager
fallback; use scalar point collections for the 1D structured path. These are
limitations for downstream consumers requiring lazy access, not inference steps.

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

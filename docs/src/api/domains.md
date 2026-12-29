# Domains

The domains module provides types for representing spatial domains and grids used throughout FunctionalGPs.jl.

## Domain Types

```@docs
Domain
Interval
BoxDomain
SegmentDomain
TriangleDomain
```

## Integrals on segments and triangles

Use [`IntegralFunctional`](@ref) to combine a path integral with point observations.
The outer functional indexes rows and the inner functional indexes columns.

```julia
using FunctionalGPs, AbstractGPs

k = HalfIntegerMaternKernel(2, [0.6, 0.8])
path = SegmentDomain([0.0, 0.0], [1.0, 2.0])
L = IntegralFunctional(path)
P = EvaluationFunctional([[0.2, 0.7], [0.8, 0.4]])

P(L(k))  # 2 × 1, each point against the path
L(P(k))  # 1 × 2, the path against each point
L(L(k))  # 1 × 1, variance of the integral

joint = FunctionalGaussian(GP(k); sensors = P, path = L)
cov(joint, :sensors, :path)  # same block as P(L(k))
```

Pass several segments as `IntegralFunctional(path1, path2)` for one integral
per segment. Use `TriangleDomain(a, b, c)` in the same way for surface integrals.
Both use physical measure, so integrating a constant of one gives the length
or area. Zero and constant GP means are supported.

Covariance blocks evaluate entries lazily using the available kernel formulas.
The following table lists the supported pairings when the corresponding
kernel methods are available.

| Functional | Kernel | Can be paired with |
|:--|:--|:--|
| `IntegralFunctional(segment)` | Radial Matérn (1/2, 3/2, 5/2), tensor Matérn, squared exponential, rational quadratic, compact polynomial | Points and segments |
| `IntegralFunctional(face)` | Same families | Points |
| `IntegralFunctional(face)` | Radial and tensor Matérn | Other 3D triangles |
| [`TriangleFlux`](@ref) | Radial Matérn 3/2 or 5/2 | Points and fluxes |
| [`WeightedIntegral`](@ref) on a segment | Tensor Matérn | Points and weighted or unweighted segments |
| [`WeightedIntegral`](@ref) on a triangle | Tensor Matérn | Points |

A point cross-covariance alone is insufficient to condition on an integral.
The GP also needs the integral's own variance and its covariance with all other
observations. Mixed segment–triangle and flux–area blocks are unsupported.
For explicit fixed quadrature on a segment, use `LineIntegral(a, b; panels = 4)`.

### Derivatives and weights

```julia
using FunctionalGPs, KernelFunctions

a, b, c = zeros(3), [1., 0., 0.], [0., 1., 0.]
face = TriangleDomain(a, b, c)
F = TriangleFlux(face)  # integrate the derivative along the oriented unit normal
k = HalfIntegerMaternKernel(2, ones(3))
P = EvaluationFunctional([[0.3, 0.2, 0.7]])
F(P(k))
F(F(k))

kt = KernelTensorProduct([HalfIntegerMaternKernel(1, [0.6]) for _ in 1:3])
W = WeightedIntegral(SegmentDomain(a, b), (1., -1.))  # weight 1 - t
W(P(kt))
W(W(kt))
Dx = PartialDerivative((1, 0, 0))
(W ∘ Dx)(P(kt))
```

## Grid Types

```@docs
FactorizedGrid
FactorizedBoxDomains
```

## Grid Construction

```@docs
uniform_grid_n
uniform_grid_step
intervals_from_endpoints
```

## Domain Operations

```@docs
volume
get_intervals
```

## Kernel Matrix Computation

Efficient kernel matrix computation for tensor product grids:

```@docs
kernelmatrix(::KernelFunctions.KernelTensorProduct, ::FactorizedGrid, ::FactorizedGrid)
kernelmatrix_diag(::KernelFunctions.KernelTensorProduct, ::FactorizedGrid)
```

# Joint Functional Gaussians

`FunctionalGaussian` represents the joint Gaussian induced by applying a named
collection of linear functionals to a Gaussian process. It owns the joint
mean, the joint covariance (with per-block storage that preserves structured
`CovarianceMatrix` subtypes), and the algebra of marginalising, conditioning,
and likelihood evaluation.

It exists because writing one independent `~ MvNormal(...)` per block in a
probabilistic programming model would drop the cross-covariances induced by
the shared underlying GP. `FunctionalGaussian` collects all functionals into
a single joint object so those cross-covariances are preserved.

## Construction

```julia
using FunctionalGPs, AbstractGPs

f = GP(WendlandKernel(1, 3, 8 // 10))

X_obs  = collect(0.0:0.1:1.0)
X_pred = collect(0.0:0.05:1.0)

fg = FunctionalGaussian(f;
    y  = EvaluationFunctional(X_obs),
    dy = EvaluationFunctional(X_pred) ∘ PartialDerivative((1,)),
    q  = VectorizedLebesgueIntegral([Interval(0.0, 1.0)]),
)
```

The same construction reads as math via the `Notation` submodule (see the
**Notation** page): `δ(X_obs)`, `δ(X_pred) ∘ ∂(1)`, `∫([Interval(0, 1)])`.

```@docs
FunctionalGaussian
```

## Block accessors

Each named block has a row/column range inside the joint mean and covariance.
Per-block accessors return the underlying objects unchanged, so structured
`CovarianceMatrix` subtypes (Toeplitz, Khatri-Rao, sparse, ...) keep their
fast `getindex`/matvec paths.

```julia
keys(fg)              # (:y, :dy, :q)
length(fg)            # total dimension
block_range(fg, :dy)  # row/col range in the joint Σ
mean(fg)              # joint mean Vector
mean(fg, :dy)         # mean of one block (view)
cov(fg)               # joint Σ (BlockMatrix; per-block types retained)
cov(fg, :y)           # self-covariance of :y, e.g. StationaryKernelMatrix
cov(fg, :y, :dy)      # cross-covariance — same structure preservation
```

```@docs
block_range
```

## Deterministic bases and finite Gaussian priors

A downstream solver can use a polynomial trend with an existing Matérn
model. Each column gives the response to one monomial, in exactly the row
order of `cov(model)`. The basis has no coefficient distribution.

```julia
using FunctionalGPs, AbstractGPs, KernelFunctions, LinearAlgebra

Φ = PolynomialBasis(2)
values = EvaluationFunctional([0.0, 0.5, 1.0])
slope = EvaluationFunctional([0.25]) ∘ PartialDerivative((1,))
target = IntegralFunctional(Interval(0.0, 1.0))
model = FunctionalGaussian(GP(Matern52Kernel()); values, slope, target)

P = designmatrix(model, Φ)
@assert P[block_range(model, :slope), :] == [0 1 0.5]
moments = vec(designmatrix(model, Φ, :target))
@assert moments ≈ [1, 1/2, 1/3]
```

The named call evaluates only the target. For Bayes–Sard quadrature, pass
the observation rows of `P`, the target moments and the corresponding
covariance blocks to the external solver. The reproduction constraint is
`P_obs' * w == moments`. The solver handles fitting and any flat prior.
See `examples/basis_features.jl` for a runnable example.

A finite Gaussian prior instead puts a covariance on the coefficients.
The same design now determines the process covariance. Each block keeps
its two designs and the original coefficient covariance.

```julia
C = Diagonal([1.0, 0.4, 0.1])
k = FeatureKernel(Φ, C)
finite = FunctionalGaussian(GP(k); values, slope, target)
K = cov(finite, :values, :target)
A, Cβ, B = feature_factors(K)
@assert Cβ === C
@assert K ≈ A * Cβ * B'
v = ones(length(finite))
@assert cov(finite) * v ≈ P * (C * (P' * v))
```

For a block with `n` rows, `m` columns and `r` features, a product uses
`O((n + m)r)` work plus a product with `C`. An entry uses only two design
rows. Use `feature_factors` on individual feature blocks or on
`kernelmatrix(k, X, Y)`. Sums such as `Matern52Kernel() + k` have additional
covariance terms and do not expose one factor triple.

Use scalar points in one dimension or a vector of coordinate vectors.
For example, `PolynomialBasis(2; dim=2)` orders its columns as
`1, x, y, x², xy, y²`. A grid or array of intervals flattens with the first
index varying fastest. Derivatives include the chain rule for centering and
scaling. Analytic polynomial integration covers one-dimensional intervals.
For other domains, specify a quadrature rule explicitly with
`QuadratureFunctional` or `LineIntegral`. Tensor-product functionals,
multi-output selection and precision-backed coefficient models are outside
this interface.

### Spatially weighted columns

[`MultiplyBy`](@ref) acts on each column of a polynomial or custom basis.
With a differentiable coefficient, `D ∘ M` differentiates the whole product.
In the reverse order, `M ∘ D` only weights the differentiated columns.
Both orders retain feature factors in a `FunctionalGaussian`.

```julia
D = PartialDerivative((1,))
M = MultiplyBy(exp; derivative = (x, α) -> exp(x))
flux = values ∘ D ∘ M ∘ D
weighted = QuadratureFunctional([0.0, 1.0], [0.5, 0.5]) ∘ M
@assert M(Φ)(0.5) ≈ exp(0.5) .* Φ(0.5)

joint = FunctionalGaussian(GP(k); flux, weighted)
U, Cβ, V = feature_factors(cov(joint, :flux, :weighted))
@assert U ≈ designmatrix(flux, Φ)
@assert V ≈ designmatrix(weighted, Φ)
@assert U * Cβ * V' ≈ cov(joint, :flux, :weighted)
```

Supply the coefficient derivatives needed by the product rule and implement
the required partials on any custom basis. A constant `MultiplyBy(2)`
preserves the basis's analytic interval rule. For a callable coefficient,
use explicit quadrature as above. Analytic integration of such products is
unsupported, even if the callable happens to be constant.

### Defining a basis

Provide the column count and a vector of values at a point. A partial can
return another basis with the same columns in derivative form. The following
basis supports evaluations and derivatives of arbitrary order.

```julia
struct Harmonics <: AbstractBasis
    order::Int
end
Base.length(::Harmonics) = 2
(h::Harmonics)(x) = [sin(x + h.order * π/2), cos(x + h.order * π/2)]
(D::PartialDerivative{1,1})(h::Harmonics) = Harmonics(h.order + D.order)

d = PartialDerivative((1,))
@assert designmatrix(values ∘ d, Harmonics(0)) ≈ [cos.(values.X) -sin.(values.X)]
```

To support analytic integrals, also implement
`FunctionalGPs.basis_integral(h::Harmonics, I::Interval)`. Without this
method an interval observation raises an error.

```@docs
AbstractBasis
PolynomialBasis
designmatrix
basis_integral
FeatureKernel
feature_factors
```

## Selected covariance entries

A downstream consumer can work with an `AbstractMatrix`. For example, the
correlations with one output require just its column and the variances.

```julia
using FunctionalGPs, AbstractGPs, KernelFunctions, LinearAlgebra, SparseArrays

function correlations(K, j)
    v = diag(K)
    return K[:, j] ./ sqrt.(v .* v[j])
end

X = [0.1, 0.3, 0.55, 0.85]
W = sparse([0.5 0.5 0 0; 0 0 0.5 0.5])
sensors = FunctionalGaussian(GP(1.5, RationalQuadraticKernel());
    y = EvaluationFunctional([0.05, 0.48, 0.94]),
    averages = W * EvaluationFunctional(X),
)
K = cov(sensors)
r = correlations(K, 2)
@assert r[2] ≈ 1
@assert K[[5, 4, 5], [2, 1]] ≈ cov(sensors, :averages, :y)[[2, 1, 2], [2, 1]]
```

For ordinary point vectors, the generic fallback stores the original kernel
and inputs and evaluates `k(x, y)` on demand, including its metric and
transforms. Keep those inputs fixed. Repeated queries can repeat work. A
matrix-vector product can visit every pair without storing the full matrix.
Sparse maps restrict each entry to the supports of the two weight rows.
Dense maps can require every underlying pair even for one output pair.

Specialized stationary, Toeplitz, sparse and tensor-product methods still
take precedence. Some do work up front, such as computing a Toeplitz column
or assembling compact-support neighbors. If Julia cannot infer a concrete
numeric pair result, or the kernel only implements `kernelmatrix`, that
method may allocate a dense matrix. For custom kernels whose bulk semantics
differ from scalar calls, specialize both forms of `kernel_evaluate_evaluate`.
Point evaluation adds no derivative, integral or nonseparable grid rules.
Use `Matrix(K)` to materialize explicitly. Dense conditioning and likelihood
evaluation still assemble the blocks they need.

### Vecchia neighborhoods

With the optional GaussianMarkovRandomFields package loaded, both local
factorizations request neighborhoods through a symmetric, permuted view of
the covariance. The GMRF keeps the mean and named ranges in their original
order. For the two averages above, supply their representative locations
as columns of a real, finite coordinate matrix.

```julia
using GaussianMarkovRandomFields

locations = (; averages = [0.2 0.7])
g = vecchia(sensors; coordinates = locations)
g_simple = vecchia(sensors; coordinates = locations, λ = nothing)
@assert mean(g) ≈ mean(sensors)
@assert block_range(g_simple, :averages) == 4:5
```

Coordinates affect ordering and sparsity only. Supply one column per
mapped output, in the same spatial dimension as the other blocks. For
sums with different locations, supply coordinates for the combined block
as well. There is no automatic location for a signed or global map. Local solves still
need dense neighborhood matrices, which can become large for large
sparsity radii or poorly localized observations.

### Checking allocations

This small experiment compares allocated bytes after warmup. The figures
depend on the Julia and package versions. The product still does quadratic
work for this kernel.

```julia
function covariance_bytes(n)
    L = EvaluationFunctional([i + 0.12sin(i) for i in 1:n])
    f = GP(RationalQuadraticKernel())
    build() = FunctionalGaussian(f; y = L)
    joint = build()
    A = cov(joint)
    x = ones(n)
    y = similar(x)
    return (
        build = @allocated(build()),
        selection = @allocated(A[[n, 1, n], [2, 1]]),
        diagonal = @allocated(diag(A)),
        product = @allocated(mul!(y, A, x)),
        supernodal = @allocated(vecchia(joint)),
        simplicial = @allocated(vecchia(joint; λ = nothing)),
    )
end
covariance_bytes(16)  # warm up
for n in (256, 512, 1024)
    @show n covariance_bytes(n)
end
```

## Property access

`fg.<block_name>` returns a [`LazyMvNormal`](@ref) over that block: an
`AbstractMvNormal` that does *not* eagerly factorise its covariance, so the
structured per-block matrix flows through to `cov(fg.y)` unchanged.

```julia
fg.y                 # LazyMvNormal{..., StationaryKernelMatrix}
mean(fg.y)
cov(fg.y)            # same object as cov(fg, :y) — no factorisation
var(fg.y)
```

Block-name access takes priority over the underlying struct fields. To access
an internal field that is shadowed by a block name (e.g. a block named `:μ`),
use `getfield(fg, :μ)`.

`propertynames(fg)` returns the block names by default; pass `true` to also
see the struct fields.

## LazyMvNormal

```@docs
LazyMvNormal
```

`LazyMvNormal` is structure-preserving for `mean` / `cov` / `var` / `length`.
For repeated `logpdf` / `rand` calls (e.g. in a tight inference loop), build
the eager `MvNormal` once via `MvNormal(d)` to amortise the Cholesky.

## Marginalisation

```julia
marginal(fg, :dy)            # equivalent to fg.dy
marginal(fg, (:y, :q))       # multi-block, order respected
```

Multi-block marginals materialise a dense joint covariance (the Cholesky for
joint sampling needs it). Single-block marginals keep the structured per-block
matrix.

```@docs
marginal
```

## Conditioning — `posterior`

`FunctionalGPs` extends [`AbstractGPs.posterior`](https://juliagaussianprocesses.github.io/AbstractGPs.jl/stable/api/#AbstractGPs.posterior).
For a `FunctionalGaussian`, posterior conditions the joint Gaussian on
observed values for a subset of named blocks and returns a NamedTuple of
[`LazyMvNormal`](@ref) over the remaining blocks.

```julia
post = posterior(fg, (; y = y_obs); noise = (; y = σ²))
post.dy        # LazyMvNormal over derivative locations
post.q         # LazyMvNormal over the integral
```

`condition` uses block-aware matmul for the cross-block `Σ_lo * (C \\ residual)`
products, so per-block fast matvec paths (Toeplitz, Khatri-Rao, …) are
exploited automatically when the kernel admits them.

`noise` accepts the same forms as [`LinearObservation`](@ref): scalar variance,
vector of variances, or full covariance matrix. Element types propagate, so
`ForwardDiff.Dual` and `BigFloat` hyperparameters trace through cleanly.

```@docs
AbstractGPs.posterior(::FunctionalGaussian, ::NamedTuple)
```

## Marginal log-likelihood

```julia
ℓ = loglikelihood(fg, (; y = y_obs); noise = (; y = σ²))
```

This is the single hook for hyperparameter inference. Inside a Turing model:

```julia
@model function gp_inference(y_obs, X_obs)
    ell ~ LogNormal(log(0.2), 0.5)
    σ² ~ LogNormal(log(0.01), 1.0)
    f = GP(with_lengthscale(SqExponentialKernel(), ell))
    fg = FunctionalGaussian(f; y = EvaluationFunctional(X_obs))
    Turing.@addlogprob! loglikelihood(fg, (; y = y_obs); noise = (; y = σ²))
    return posterior(fg, (; y = y_obs); noise = (; y = σ²))
end
```

A complete runnable example with NUTS hyperparameter sampling lives at
`examples/turing_hyperparams/turing_inference.jl`.

```@docs
FunctionalGPs.loglikelihood(::FunctionalGaussian, ::NamedTuple)
```

## Joint as a flat MvNormal

```@docs
as_mvn
```

`as_mvn(fg)` materialises the full joint covariance and runs Cholesky eagerly,
returning a regular `Distributions.MvNormal`. Reach for it only when you need
a strictly Distributions-compatible flat object — for everything else, prefer
the `LazyMvNormal` paths above.

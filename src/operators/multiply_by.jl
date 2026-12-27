export MultiplyBy, Laplacian

"""
    MultiplyBy(a; derivative=nothing)

Multiply a scalar field pointwise by a finite real constant or a callable
`a(x)` returning a finite real scalar. The input is the scalar or coordinate
vector supplied at evaluation. For fixed sampled weights use
[`LinearMapFunctional`](@ref) instead.

For a multi-output process, select a scalar output first. For example,
`EvaluationFunctional(X) ∘ MultiplyBy(a) ∘ Select(i)` observes `a(x) uᵢ(x)`.

With `Dx = PartialDerivative((1,))`, `MultiplyBy(a) ∘ Dx` gives `a * ∂x u`.
In the reverse order, supply `derivative(x, α)` returning `∂^α a(x)` for
each requested nonzero multi-index (a tuple of integers). Return `nothing`
for unavailable orders. Real constants have exact zero derivatives.
No derivatives are estimated numerically.

```julia
Dx = PartialDerivative((1,))
A = MultiplyBy(x -> x^2; derivative = (x, α) -> α == (1,) ? 2x : nothing)
flux_gradient = EvaluationFunctional([0.1, 0.3]) ∘ Dx ∘ A ∘ Dx
```
"""
struct MultiplyBy{A, D, N} <: AbstractLinearFunctionOperator
    a::A
    derivative::D
    index::NTuple{N, Int}
end

function MultiplyBy(a; derivative = nothing)
    if a isa Real
        isfinite(a) || throw(ArgumentError("MultiplyBy requires a finite coefficient"))
        isnothing(derivative) || throw(ArgumentError("A real constant has exact zero derivatives"))
    elseif a isa Union{Number, AbstractArray} || isnothing(a)
        throw(ArgumentError("Use a real scalar or callable for MultiplyBy and LinearMapFunctional for sampled weights"))
    end
    return MultiplyBy(a, derivative, ())
end

function _coefficient_point_size(x)
    x isa Union{Real, AbstractVector{<:Real}} && !isempty(x) ||
        throw(ArgumentError("MultiplyBy expects a scalar or nonempty real coordinate vector"))
    return size(x)
end

function _coefficient(M::MultiplyBy, x)
    a = M.a
    a isa Real && return a
    α = M.index
    if isempty(α)
        applicable(a, x) || throw(ArgumentError("MultiplyBy needs a callable a(x) for $(typeof(x))"))
        value = a(x)
    else
        length(x) == length(α) || throw(DimensionMismatch("Expected a $(length(α))-dimensional point for derivative $α"))
        applicable(M.derivative, x, α) || _missing_derivative(α)
        value = M.derivative(x, α)
        isnothing(value) && _missing_derivative(α)
    end
    value isa Real && isfinite(value) ||
        throw(ArgumentError("MultiplyBy coefficients and derivatives must return finite real scalars"))
    return value
end

_missing_derivative(α) = throw(ArgumentError("Missing coefficient derivative $α. Supply MultiplyBy(a; derivative = (x, α) -> ...) for this multi-index."))

function _coefficient_partial(M, β)
    all(iszero, β) && return M
    isempty(M.index) || length(M.index) == length(β) ||
        throw(DimensionMismatch("Incompatible coefficient derivative dimensions"))
    α = isempty(M.index) ? β : M.index .+ β
    isnothing(M.derivative) && _missing_derivative(α)
    return MultiplyBy(M.a, M.derivative, α)
end

# Expand only the outer product. Applying the resulting operator recursively
# handles nested coefficients and delegates field derivatives to the kernel.
function _leibniz(D::PartialDerivative{1}, M::MultiplyBy)
    α = Int.(D.multi_idx)
    all(>=(0), α) || throw(ArgumentError("Derivative orders must be nonnegative"))
    M.a isa Real && return M ∘ D
    return sum(Iterators.product(map(n -> 0:n, α)...)) do β
        factor = reduce(Base.checked_mul, binomial.(α, β))
        weight = _coefficient_partial(M, β)
        γ = α .- β
        term = all(iszero, γ) ? weight : weight ∘ PartialDerivative(γ)
        return factor * term
    end
end

"""
    Laplacian(d::Integer)

Return the scalar Laplacian in `d` dimensions by summing the pure
second-order [`PartialDerivative`](@ref) operators. `d` must be positive.
"""
function Laplacian(d::Integer)
    d > 0 || throw(ArgumentError("Laplacian requires a positive dimension"))
    return sum(i -> PartialDerivative(ntuple(j -> i == j ? 2 : 0, Int(d))), 1:d)
end

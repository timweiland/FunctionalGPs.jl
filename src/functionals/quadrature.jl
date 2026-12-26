using SparseArrays: sparse

export QuadratureFunctional, LineIntegral

function _quadrature_point_shape(x)
    x isa Union{Real, AbstractVector{<:Real}} ||
        throw(ArgumentError("expected a real scalar or coordinate vector"))
    length(x) > 0 && all(isfinite, x) ||
        throw(ArgumentError("coordinates must be nonempty and finite"))
    return size(x)
end

"""
    QuadratureFunctional(X, w::AbstractVector)
    QuadratureFunctional(X, W::AbstractMatrix)
    QuadratureFunctional([(X₁, w₁), (X₂, w₂), ...])

Construct a [`LinearMapFunctional`](@ref) from fixed quadrature rules. `X` is a
nonempty vector of scalar or vector locations. A real weight vector gives one
output, `sum(w[j] * f(X[j]) for j in eachindex(X))`. A matrix gives one output
per row, with column `j` referring to `X[j]`; use a sparse matrix to share nodes.
Weights can be signed and include any required Jacobians or normalization.

A vector of rules may have different node counts. Nodes are concatenated in
rule order, preserving the order within each rule, with a sparse row per rule.
The result is always `W * EvaluationFunctional(X)`. Treat inputs as fixed.
Use `QuadratureFunctional(X, w) ∘ D` to integrate a supported operator `D`.
"""
function QuadratureFunctional(X::AbstractVector, W::AbstractMatrix{<:Real})
    isempty(X) && throw(ArgumentError("quadrature needs at least one node"))
    size(W, 1) > 0 || throw(ArgumentError("quadrature needs at least one rule"))
    Base.require_one_based_indexing(X)
    shape = _quadrature_point_shape(first(X))
    all(x -> _quadrature_point_shape(x) == shape, X) ||
        throw(DimensionMismatch("node dimensions differ"))
    all(isfinite, W) || throw(ArgumentError("weights must be finite"))
    # A transposed vector times a vector would give a scalar instead of a 1-vector.
    if W isa Union{Transpose, Adjoint} && parent(W) isa AbstractVector
        W = reshape(parent(W), 1, :)
    end
    return W * EvaluationFunctional(X)
end

QuadratureFunctional(X::AbstractVector, w::AbstractVector{<:Real}) =
    QuadratureFunctional(X, reshape(w, 1, :))

function QuadratureFunctional(rules::AbstractVector{<:Tuple{AbstractVector, AbstractVector}})
    isempty(rules) && throw(ArgumentError("quadrature needs at least one rule"))
    rows = Int[]
    for (i, (X, w)) in enumerate(rules)
        w isa AbstractVector{<:Real} || throw(ArgumentError("rule $i needs real weights"))
        isempty(X) && throw(ArgumentError("rule $i has no nodes"))
        length(X) == length(w) ||
            throw(DimensionMismatch("rule $i needs one weight per node"))
        append!(rows, Iterators.repeated(i, length(X)))
    end
    X = reduce(vcat, first.(rules))
    w = reduce(vcat, last.(rules))
    return QuadratureFunctional(X, sparse(rows, 1:length(w), w))
end

"""
    LineIntegral(a, b; panels=8, average=false)
    LineIntegral([(a₁, b₁), (a₂, b₂), ...]; panels=8, average=false)

Approximate the scalar arc-length integral along each straight segment from
`a` to `b`. Use finite real coordinate vectors of the same dimension, or real
scalars in one dimension. Each segment gives one output in input order.

Apply two-point Gauss–Legendre quadrature on each of `panels` equal subintervals
of `[0, 1]` at `x(t) = (1-t)a + tb`. Each weight is `norm(b-a) / (2panels)`,
or `1 / (2panels)` for the path average. Reversing endpoints preserves the
measurement up to roundoff. Zero-length segments give zero integral and are
rejected for averages. Increase `panels` to check convergence.

Returns a [`QuadratureFunctional`](@ref) with sparse weights. For exact
axis-aligned rules on separable kernels see [`TensorProductFunctional`](@ref).
"""
LineIntegral(a, b; kwargs...) = LineIntegral([(a, b)]; kwargs...)

function LineIntegral(
        segments::AbstractVector{<:Tuple{Any, Any}};
        panels::Integer = 8, average::Bool = false,
    )
    isempty(segments) && throw(ArgumentError("provide at least one segment"))
    0 < panels <= typemax(Int) ÷ 2 || throw(ArgumentError("invalid panel count"))
    rules = map(segments) do (a, b)
        return _segment_rule(a, b, Int(panels), average)
    end
    return QuadratureFunctional(rules)
end

function _segment_rule(a, b, panels, average)
    _quadrature_point_shape(a) == _quadrature_point_shape(b) ||
        throw(DimensionMismatch("endpoint dimensions differ"))
    a, b = float.(a), float.(b)
    len = norm(b - a)
    isfinite(len) || throw(ArgumentError("segment length must be finite"))
    average && iszero(len) && throw(ArgumentError("cannot average a zero-length segment"))

    unit = one(len)
    offset = inv(sqrt(3 * unit))
    n = 2 * panels
    # Odd indices are panel centers in units of 1/n. Symmetric coefficients
    # give the same nodes in reverse order when swapping the endpoints.
    nodes = [
        ((n - i - s) / n) .* a .+ ((i + s) / n) .* b
            for i in 1:2:n for s in (-offset, offset)
    ]
    return nodes, fill((average ? unit : len) / n, n)
end

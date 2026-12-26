using SparseArrays: spdiagm

export DirectionalDerivativeFunctional

"""
    DirectionalDerivativeFunctional(X, direction)
    DirectionalDerivativeFunctional(X, directions)

Observe `dot(vᵢ, ∇f(X[i]))` at a nonempty vector of real vector points.
Pass one shared direction vector or a vector of directions, one per point.
Directions are used as supplied, without normalization. The kernel must
support first partial derivatives in the input dimension.

For example, on the unit circle the position vectors are outward unit normals:
```julia
X = [[1.0, 0.0], [0.0, -1.0]]
normal = DirectionalDerivativeFunctional(X, X)
horizontal = DirectionalDerivativeFunctional(X, [1.0, 0.0])
```
"""
function DirectionalDerivativeFunctional(
        X::AbstractVector{<:AbstractVector{<:Real}}, direction::AbstractVector{<:Real},
    )
    return DirectionalDerivativeFunctional(X, fill(direction, length(X)))
end

function DirectionalDerivativeFunctional(
        X::AbstractVector{<:AbstractVector{<:Real}},
        directions::AbstractVector{<:AbstractVector{<:Real}},
    )
    isempty(X) && throw(ArgumentError("Expected at least one point"))
    length(directions) == length(X) || throw(DimensionMismatch("Expected one direction per point"))
    d = length(first(X))
    d > 0 || throw(ArgumentError("Expected positive point dimension"))
    all(x -> length(x) == d, X) && all(v -> length(v) == d, directions) ||
        throw(DimensionMismatch("Points and directions must all have dimension $d"))
    all(v -> all(isfinite, v), directions) || throw(ArgumentError("Directions must be finite"))

    δ = EvaluationFunctional(X)
    return sum(1:d) do i
        partial = PartialDerivative(ntuple(j -> Int(i == j), d))
        weights = spdiagm(0 => [v[i] for v in directions])
        LinearMapFunctional(weights, δ ∘ partial)
    end
end

export LinearMapFunctional

# Output locations belong to a specific map. A subsequent arbitrary map
# can combine distant rows and must not inherit these coordinates.
struct MapRows{I, C}
    ids::I
    coordinates::Matrix{Float64}
    category::C
end

"""
    LinearMapFunctional(W::AbstractMatrix{<:Real}, L::AbstractLinearFunctional)
    W * L

Apply a fixed matrix to the output of `L`: `L̃(f) = W * vec(L(f))`.
The number of columns of `W` must equal `prod(output_shape(L))`; the output
shape is `(size(W, 1),)`. Multi-axis outputs are flattened in Julia's
column-major order, matching covariance assembly and stacked functionals.

Dense, sparse, and structured real matrices are accepted. Weights are stored by
reference; treat them as fixed (in particular, do not mutate sparse structure
after constructing a covariance, which caches row indices). Covariances retain
the underlying matrix and defer multiplication:
`Cov(W * L(f), V * M(f)) = W * Cov(L(f), M(f)) * transpose(V)`.
The map need not be square or full rank. A singular covariance may require
observation noise before factorisation. Noise supplied to `LinearObservation`
is on the mapped output; map input noise separately as `W * Σ * transpose(W)`.

Composition with a function operator applies the operator before `L`:
`(W * L) ∘ D`. Nested maps can be written `V * (W * L)` and are kept lazy.
Support for means and kernels is inherited from `L`.

Covariance construction does not perform inference or factorisation. Entry,
selected-block/column, and diagonal queries skip zero weights before accessing
the underlying covariance. CSC row indices are cached for efficient sparse-row
queries. A doubly mapped entry needs only the Cartesian product of its weight
row supports; genuinely dense rows can require every underlying covariance
entry. Full products delegate to the underlying matrix's native products.
Existing eager assembly in `L` (e.g. generic `kernelmatrix` fallbacks) is not
made lazy by this wrapper.

# Example
```julia
L = EvaluationFunctional([0.0, 0.5, 1.0])
averages = LinearMapFunctional([0.5 0.5 0.0; 0.0 0.5 0.5], L)
difference = [1.0 0.0 -1.0] * L
```
"""
struct LinearMapFunctional{TW <: AbstractMatrix{<:Real}, TL <: AbstractLinearFunctional, TR} <: AbstractLinearFunctional
    W::TW
    linfctl::TL
    rows::TR

    function LinearMapFunctional(W::AbstractMatrix{<:Real}, L::AbstractLinearFunctional, rows::Union{Nothing, MapRows} = nothing)
        Base.require_one_based_indexing(W)
        size(W, 2) == prod(output_shape(L)) || throw(
            DimensionMismatch("map has $(size(W, 2)) columns but functional output has length $(prod(output_shape(L)))")
        )
        if !isnothing(rows)
            length(rows.ids) == size(rows.coordinates, 2) == size(W, 1) ||
                throw(DimensionMismatch("expected one ID and location per output"))
        end
        return new{typeof(W), typeof(L), typeof(rows)}(W, L, rows)
    end
end

output_shape(L::LinearMapFunctional) = (size(L.W, 1),)

Base.:*(W::AbstractMatrix{<:Real}, L::AbstractLinearFunctional) = LinearMapFunctional(W, L)

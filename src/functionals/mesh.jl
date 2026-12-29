export Cells, Facets, CellBoundaries, entity_ids, average, integrate, NormalDerivativeIntegral

"""
    Cells(grid[, selection]; order = 2)

Snapshot one quadrature rule per cell of a Ferrite grid. Load Ferrite to
activate the extension. Select a named cell set or supply cell indices in
output order. The default uses all cells in grid order. The positive integer
`order` is passed to Ferrite's reference rule and depends on the cell shape.

Use `QuadratureFunctional(Ω)` (or `∫(Ω)` with `FunctionalGPs.Notation`),
`average(Ω)`, or `integrate(Ω, f)`. Rebuild after changing the mesh.
"""
function Cells end

"""
    Facets(grid[, selection]; order = 2)

Snapshot one quadrature rule per unique facet, including interior facets.
A named Ferrite facet set or a collection of `Ferrite.FacetIndex` values
selects oriented facets in iteration order. Normals point out of the selected
cell. Without a selection the first incident cell in grid order owns the facet.
"""
function Facets end

"""
    CellBoundaries(grid[, selection]; order = 2)

Snapshot the entire boundary of each selected cell (same selection as
[`Cells`](@ref)). An interior facet is sampled once. It contributes to both
cells with the same sign for scalar integrals and opposite signs for normal
derivatives. Requires a conforming mesh and a single trace on shared facets.
"""
function CellBoundaries end

# Physical quadrature points and, on facets, normals in a shared orientation.
# Only cell boundaries need a distinct signed map for normal derivatives.
struct MeshQuadrature{R, L, N, S}
    rows::R
    rule::L
    normals::N
    signed_weights::S
end

function _mesh_quadrature(ids, rule, category; normals = nothing, signed_weights = rule.W)
    X, W = rule.linfctl.X, rule.W
    length(ids) == size(W, 1) || throw(DimensionMismatch("expected one rule per entity"))
    measures = vec(sum(W; dims = 2))
    all(x -> isfinite(x) && x > 0, measures) ||
        throw(ArgumentError("mesh entities must have finite positive measure"))
    centers = permutedims((W * stack(X; dims = 1)) ./ measures)
    rows = MapRows(ids, centers, category)
    return MeshQuadrature(rows, rule, normals, signed_weights)
end

Base.length(batch::MeshQuadrature) = length(batch.rows.ids)
function Base.show(io::IO, batch::MeshQuadrature)
    return print(io, "MeshQuadrature(", length(batch), " entities, ", size(batch.rule.W, 2), " points)")
end

"""
    entity_ids(entities)

Return the mesh IDs in output order. For facets these identify the cell
and local facet that determine the orientation. Treat the IDs as read-only.
"""
entity_ids(batch::MeshQuadrature) = batch.rows.ids
function entity_ids(L::LinearMapFunctional)
    isnothing(L.rows) && throw(ArgumentError("this map has no mesh entity IDs"))
    return L.rows.ids
end
entity_ids(L::Union{ScaledLinearFunctional, LinFctlLinFuncOpConcat}) = entity_ids(L.linfctl)

"""
    QuadratureFunctional(entities)

Integrate a scalar field on each mesh entity using its physical quadrature
weights. The resulting linear map retains representative coordinates.
"""
QuadratureFunctional(batch::MeshQuadrature) =
    LinearMapFunctional(batch.rule.W, batch.rule.linfctl, batch.rows)

"""
    integrate(entities, f)

Integrate a deterministic scalar function of position with the same nodes,
weights and row ordering as `QuadratureFunctional(entities)`.
"""
integrate(batch::MeshQuadrature, f) = batch.rule.W * map(f, batch.rule.linfctl.X)

"""
    average(entities)

Construct one average functional per entity, normalized by the quadrature
measure. For cell boundaries this is an average over the whole boundary.
"""
function average(batch::MeshQuadrature)
    W = batch.rule.W
    weights = Diagonal(inv.(vec(sum(W; dims = 2)))) * W
    return LinearMapFunctional(weights, batch.rule.linfctl, batch.rows)
end

"""
    NormalDerivativeIntegral(entities; weight = 1)

Integrate `weight(x) * dot(n(x), ∇u(x))` on [`Facets`](@ref) or
[`CellBoundaries`](@ref). Supply a finite scalar or scalar function. Normals
belong to the facet at each quadrature point. The coefficient is sampled
once at construction and is outside the derivative.
"""
function NormalDerivativeIntegral(batch::MeshQuadrature; weight = 1)
    isnothing(batch.normals) && throw(ArgumentError("normal derivatives require Facets or CellBoundaries"))
    X = batch.rule.linfctl.X
    weights = batch.signed_weights
    if weight !== 1
        weights = weights * _coefficient_weights(MultiplyBy(weight), X)
    end
    return LinearMapFunctional(weights, DirectionalDerivativeFunctional(X, batch.normals), batch.rows)
end

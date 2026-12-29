module FunctionalGPsFerriteExt

import Ferrite as F
import FunctionalGPs as GP
using SparseArrays: sparse

function check_grid(grid::F.Grid{D}, order) where {D}
    order isa Integer && !(order isa Bool) && order > 0 ||
        throw(ArgumentError("quadrature order must be a positive integer"))
    F.getncells(grid) > 0 || throw(ArgumentError("empty grid"))
    C = F.getcelltype(grid)
    isconcretetype(C) || throw(ArgumentError("use a grid with a single cell type"))
    F.getrefdim(C) == D || throw(ArgumentError("embedded cells are unsupported"))
    return C
end

function cell_ids(grid, selection)
    cells = selection isa AbstractString ? F.getcellset(grid, String(selection)) : selection
    ids = isnothing(cells) ? collect(1:F.getncells(grid)) : collect(cells)
    ids isa AbstractVector || throw(ArgumentError("provide a collection of cell IDs"))
    isempty(ids) && throw(ArgumentError("empty cell selection"))
    all(i -> i isa Integer && !(i isa Bool) && 1 <= i <= F.getncells(grid), ids) ||
        throw(ArgumentError("expected valid cell indices"))
    allunique(ids) || throw(ArgumentError("duplicate cell indices"))
    return Int.(ids)
end

# Reuse Ferrite's caches while copying physical coordinates out of each element.
# A quadrature rule may have negative weights, even on a valid element.
function sample(ids, values, cache, normals = nothing)
    rules = Tuple{Vector{Vector{Float64}}, Vector{Float64}}[]
    for id in ids
        F.reinit!(cache, id)
        F.reinit!(values, cache)
        coords = F.getcoordinates(cache)
        qps = 1:F.getnquadpoints(values)
        points = [collect(F.spatial_coordinate(values, q, coords)) for q in qps]
        weights = [F.getdetJdV(values, q) for q in qps]
        if !isnothing(normals)
            for q in qps
                push!(normals, collect(F.getnormal(values, q)))
            end
        end
        push!(rules, (points, weights))
    end
    return GP.QuadratureFunctional(rules)
end

function GP.Cells(grid::F.Grid, selection = nothing; order = 2)
    C = check_grid(grid, order)
    ids = cell_ids(grid, selection)
    ip = F.geometric_interpolation(C)
    qr = F.QuadratureRule{F.getrefshape(C)}(Int(order))
    # Explicitly pass the geometry interpolation, including for curved elements.
    rule = sample(ids, F.CellValues(qr, ip, ip), F.CellCache(grid))
    return GP._mesh_quadrature(ids, rule, GP.INTEGRAL)
end

# Canonicalize by the vertex IDs, never by floating-point coordinates.
facet_key(cell, j) = Tuple(sort(collect(F.facets(cell)[j])))

function facet_nodes(cell, j)
    indices = F.facetdof_indices(F.geometric_interpolation(cell))[j]
    return sort([F.get_node_ids(cell)[i] for i in indices])
end

# One owner per facet. Its outward normal defines the positive direction.
function topology(grid, cells)
    lookup = Dict{Tuple{Vararg{Int}}, Int}()
    owners = F.FacetIndex[]
    rows, cols, signs = Int[], Int[], Int[]
    for (row, i) in enumerate(cells)
        cell = F.getcells(grid, i)
        for j in 1:F.nfacets(cell)
            key = facet_key(cell, j)
            col = get(lookup, key, 0)
            if iszero(col)
                push!(owners, F.FacetIndex(i, j))
                lookup[key] = col = length(owners)
                push!(signs, 1)
            else
                a, b = owners[col]
                a != i || throw(ArgumentError("repeated facet in cell $i"))
                facet_nodes(cell, j) == facet_nodes(F.getcells(grid, a), b) ||
                    throw(ArgumentError("nonmatching geometry nodes on shared facet $key"))
                push!(signs, -1)
            end
            push!(rows, row)
            push!(cols, col)
        end
    end
    B = sparse(rows, cols, signs, length(cells), length(owners))
    any(>(2), vec(sum(abs, B; dims = 1))) && throw(ArgumentError("non-manifold facet"))
    return owners, B
end

function facet_ids(grid, selection)
    isnothing(selection) && return first(topology(grid, 1:F.getncells(grid)))
    facets = selection isa AbstractString ? F.getfacetset(grid, String(selection)) : selection
    ids = collect(facets)
    ids isa AbstractVector || throw(ArgumentError("provide a collection of facet IDs"))
    isempty(ids) && throw(ArgumentError("empty facet selection"))
    seen = Set{Tuple{Vararg{Int}}}()
    for id in ids
        id isa F.FacetIndex || throw(ArgumentError("expected Ferrite.FacetIndex values"))
        i, j = id
        1 <= i <= F.getncells(grid) || throw(ArgumentError("invalid facet cell $i"))
        cell = F.getcells(grid, i)
        1 <= j <= F.nfacets(cell) || throw(ArgumentError("invalid local facet $j"))
        key = facet_key(cell, j)
        key in seen && throw(ArgumentError("select only one side of facet $key"))
        push!(seen, key)
    end
    return ids
end

function facet_rule(grid, ids, order)
    C = F.getcelltype(grid)
    ip = F.geometric_interpolation(C)
    qr = F.FacetQuadratureRule{F.getrefshape(C)}(Int(order))
    normals = Vector{Float64}[]
    rule = sample(ids, F.FacetValues(qr, ip, ip), F.FacetCache(grid), normals)
    return rule, normals
end

function GP.Facets(grid::F.Grid, selection = nothing; order = 2)
    check_grid(grid, order)
    ids = facet_ids(grid, selection)
    rule, normals = facet_rule(grid, ids, order)
    return GP._mesh_quadrature(ids, rule, GP.FACE_INTEGRAL; normals)
end

function GP.CellBoundaries(grid::F.Grid, selection = nothing; order = 2)
    check_grid(grid, order)
    ids = cell_ids(grid, selection)
    owners, B = topology(grid, ids)
    rule, normals = facet_rule(grid, owners, order)
    unsigned = abs.(B) * rule.W
    signed_weights = B * rule.W
    return GP._mesh_quadrature(ids, unsigned * rule.linfctl, GP.FACE_INTEGRAL; normals, signed_weights)
end

end

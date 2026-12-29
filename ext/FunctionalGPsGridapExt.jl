module FunctionalGPsGridapExt

import Gridap as G
import FunctionalGPs as GP
using Gridap.Arrays: ArrayBlock, array_cache, getindex!, testitem
using Gridap.CellData: DomainContribution, get_domains, get_data, is_vector_contribution
using Gridap.FESpaces: SingleFieldFESpace, collect_cell_vector, get_fe_dof_basis,
    get_free_dof_coordinates, has_constraints
using Gridap.ReferenceFEs: LagrangianDofBasis
using SparseArrays: sparse, dropzeros!, nnz, nonzeros, nzrange

# Gridap's own quadrature and test assembly operate on real scalars. Give
# them a trial field whose scalars retain their physical sampling points.
# The same (point, channel) on either side of a facet denotes the same GP.
struct Sample{D}
    x::NTuple{D, Float64}
    channel::Int  # 1 for value, j+1 for the j-th partial
end

# Addition builds a local expression in constant time. Scaling only changes
# the outer factor. We consume each element's expressions before advancing
# the Gridap cache, without forming a vector of global basis probes.
struct Form{D} <: Real
    scale::Float64
    node::Union{Nothing, Sample{D}, Tuple{Form{D}, Form{D}}}
end

Base.zero(::Type{Form{D}}) where {D} = Form{D}(0.0, nothing)
Base.iszero(x::Form) = iszero(x.scale)
Base.:-(x::Form{D}) where {D} = Form{D}(-x.scale, x.node)
function Base.:+(x::Form{D}, y::Form{D}) where {D}
    iszero(x) && return y
    iszero(y) && return x
    return Form{D}(1.0, (x, y))
end
Base.:-(x::Form, y::Form) = x + (-y)

const Coefficient = Union{Integer, AbstractFloat, Rational}
Base.:*(x::Form{D}, a::Coefficient) where {D} = Form{D}(x.scale * a, x.node)
Base.:*(a::Coefficient, x::Form) = x * a
Base.:/(x::Form{D}, a::Coefficient) where {D} = Form{D}(x.scale / a, x.node)
nonlinear() = throw(ArgumentError("weakform requires a linear dependence on the trial field"))
Base.:*(::Form, ::Form) = nonlinear()
Base.:/(::Form, ::Form) = nonlinear()
Base.:/(::Coefficient, ::Form) = nonlinear()
Base.:+(x::Form, a::Coefficient) = iszero(a) ? x : nonlinear()
Base.:+(a::Coefficient, x::Form) = x + a
Base.:-(x::Form, a::Coefficient) = x + (-a)
Base.:-(a::Coefficient, x::Form) = (-x) + a

struct Trial <: Function end

function sample(x::G.Point{D}, channel) where {D}
    return Form{D}(1.0, Sample{D}(Tuple(x), channel))
end

(::Trial)(x) = sample(x, 1)
gradient_at(x::G.Point{D}) where {D} = G.VectorValue(ntuple(i -> sample(x, i + 1), Val(D)))
G.gradient(::Trial) = gradient_at
G.∇∇(::Trial) = throw(ArgumentError("weakform supports only first derivatives of the trial field"))

struct Channel{D}
    index::Dict{NTuple{D, Float64}, Int}
    points::Vector{Vector{Float64}}
    rows::Vector{Int}
    columns::Vector{Int}
    weights::Vector{Float64}
end
function Channel{D}() where {D}
    return Channel{D}(Dict{NTuple{D, Float64}, Int}(), Vector{Float64}[], Int[], Int[], Float64[])
end

function emit!(channels, row, value::Form, scale = 1.0)
    w = scale * value.scale
    iszero(w) && return
    node = value.node
    if node isa Sample
        isfinite(w) && all(isfinite, node.x) || throw(ArgumentError("nonfinite weak form sample or weight"))
        c = channels[node.channel]
        column = get!(c.index, node.x) do
            push!(c.points, collect(node.x))
            length(c.points)
        end
        push!(c.rows, row)
        push!(c.columns, column)
        push!(c.weights, w)
    elseif node isa Tuple
        emit!(channels, row, node[1], w)
        emit!(channels, row, node[2], w)
    end
    return
end

# Interior facet test functions have distinct blocks on the two sides.
function scatter!(channels, rows::ArrayBlock, values::ArrayBlock)
    for i in 1:length(values)
        isnothing(values[i]) || scatter!(channels, rows[i], values[i])
    end
    return
end
function scatter!(channels, rows, values::AbstractVector{<:Form})
    for i in eachindex(rows, values)
        rows[i] > 0 && emit!(channels, rows[i], values[i])
    end
    return
end
scatter!(channels, rows, values) = nonlinear()

function assemble!(channels, ids, values)
    ic, vc = array_cache(ids), array_cache(values)
    for cell in eachindex(ids, values)
        scatter!(channels, getindex!(ic, ids, cell), getindex!(vc, values, cell))
    end
    return
end

# Reuse the nodal positions for spatial ordering, independently of the
# quadrature rule. Moment DOFs need caller-supplied ordering coordinates.
function row_metadata(V, form)
    has_constraints(V) && return nothing
    dofs = testitem(get_data(get_fe_dof_basis(V)))
    dofs isa LagrangianDofBasis || return nothing
    coordinates = stack(Tuple, get_free_dof_coordinates(V))
    d = G.num_cell_dims(G.get_triangulation(V))
    facets = all(t -> G.num_cell_dims(t) < d, get_domains(form))
    category = facets ? GP.FACE_INTEGRAL : GP.INTEGRAL
    return GP.MapRows(1:G.num_free_dofs(V), coordinates, category)
end

function build_map(channels::Vector{Channel{D}}, n, rows) where {D}
    maps = GP.AbstractLinearFunctional[]
    for (i, c) in enumerate(channels)
        isempty(c.weights) && continue
        W = dropzeros!(sparse(c.rows, c.columns, c.weights, n, length(c.points)))
        iszero(nnz(W)) && continue
        all(isfinite, nonzeros(W)) || throw(ArgumentError("nonfinite assembled weight"))
        # A continuous trial jump can cancel an entire set of facet samples.
        keep = findall(j -> !isempty(nzrange(W, j)), axes(W, 2))
        if length(keep) < length(c.points)
            W = W[:, keep]
            δ = GP.EvaluationFunctional(c.points[keep])
        else
            δ = GP.EvaluationFunctional(c.points)
        end
        op = i == 1 ? δ : δ ∘ GP.PartialDerivative(ntuple(j -> Int(j + 1 == i), D))
        push!(maps, GP.LinearMapFunctional(W, op, rows))
    end
    isempty(maps) && throw(ArgumentError("the weak form has no nonzero trial contributions"))
    return reduce(+, maps)
end

function check_form(form)
    if !(form isa DomainContribution) || isempty(get_domains(form)) || !is_vector_contribution(form)
        throw(ArgumentError("expected a Gridap integral with one scalar contribution per test function"))
    end
    return form
end

function GP.weakform(a, l, V::SingleFieldFESpace)
    n = G.num_free_dofs(V)
    n > 0 || throw(ArgumentError("test space has no free degrees of freedom"))
    Ω = G.get_triangulation(V)
    D = G.num_point_dims(Ω)
    channels = [Channel{D}() for _ in 1:(D + 1)]
    u = G.CellField(Trial(), Ω)
    v = G.get_fe_basis(V)
    form = check_form(a(u, v))
    values, ids = collect_cell_vector(V, form)
    for (r, w) in zip(ids, values)
        assemble!(channels, r, w)
    end
    L = build_map(channels, n, row_metadata(V, form))
    b = G.assemble_vector(check_form(l(v)), V)
    eltype(b) <: Real && all(isfinite, b) ||
        throw(ArgumentError("expected a finite real load vector"))
    return L, b
end

end

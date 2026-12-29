export TriangleFlux, WeightedIntegral

struct _FluxFace{D}
    face::D
    normal::Union{Nothing, Vector{Float64}}
end

"""
    TriangleFlux(face::TriangleDomain; normal=nothing)
    TriangleFlux(faces::AbstractVector; normal=nothing)

Integrate a directional derivative over each 3D triangle for a radial
Matérn 3/2 or 5/2. By default the unit normal follows the vertex order.
An explicit direction is shared by the faces and retains its magnitude.
Pair with point evaluations or other fluxes.
"""
struct TriangleFlux{D} <: AbstractLinearFunctional
    domains::Vector{_FluxFace{D}}

    function TriangleFlux(faces::AbstractVector{D}; normal = nothing) where {D <: TriangleDomain}
        isempty(faces) && throw(ArgumentError("provide at least one triangle"))
        all(f -> ndims(f) == 3, faces) || throw(DimensionMismatch("fluxes require 3D triangles"))
        if !isnothing(normal)
            length(normal) == 3 && all(isfinite, normal) || throw(ArgumentError("expected a finite 3D direction"))
            normal = collect(Float64, normal)
        end
        return new{D}([_FluxFace{D}(face, normal) for face in faces])
    end
end
TriangleFlux(face::TriangleDomain; kwargs...) = TriangleFlux([face]; kwargs...)

struct _WeightedFacet{D, W, V}
    domain::D
    weight::W
    other_weight::V
end

"""
    WeightedIntegral(domain::SegmentDomain, weight)
    WeightedIntegral(domain::TriangleDomain, weight, other_weight=(1,))

Integrate with a polynomial weight for a tensor product of scalar
half-integer Matérns. Coefficients are in ascending powers of the segment
parameter on [0,1]. On a triangle use the product of two polynomials in
s and t at a + s(b-a) + t(c-a). Weighted segments support point and
segment covariances. Weighted triangles support point covariances only.
"""
struct WeightedIntegral{R <: _WeightedFacet} <: AbstractLinearFunctional
    domains::Vector{R}

    function WeightedIntegral(d::_Facet, weight, other_weight = (1,))
        w, v = Tuple(weight), Tuple(other_weight)
        for coeffs in (w, v)
            !isempty(coeffs) && all(x -> x isa Real && isfinite(x), coeffs) ||
                throw(ArgumentError("expected finite polynomial coefficients"))
        end
        d isa SegmentDomain && v != (1,) && throw(ArgumentError("a segment takes one polynomial"))
        row = _WeightedFacet(d, w, v)
        return new{typeof(row)}([row])
    end
end

output_shape(L::Union{TriangleFlux, WeightedIntegral}) = size(L.domains)

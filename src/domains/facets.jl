export SegmentDomain, TriangleDomain

function _facet_vertices(points)
    d = length(first(points))
    d > 0 || throw(ArgumentError("expected nonempty coordinate vectors"))
    all(x -> length(x) == d, points) || throw(DimensionMismatch("vertex dimensions differ"))
    T = promote_type(map(x -> float(eltype(x)), points)...)
    vertices = map(x -> collect(T, x), points)
    all(x -> all(isfinite, x), vertices) || throw(ArgumentError("expected finite coordinates"))
    return vertices
end

"""
    SegmentDomain(a, b)

The closed straight segment between two coordinate vectors. Its measure
is physical arclength. Use `IntegralFunctional(SegmentDomain(a, b))` for a
kernel integral or `LineIntegral(a, b; panels=...)` for fixed quadrature.
"""
struct SegmentDomain{T <: Real} <: Domain
    vertices::NTuple{2, Vector{T}}

    function SegmentDomain(a::AbstractVector{<:Real}, b::AbstractVector{<:Real})
        vertices = _facet_vertices((a, b))
        isfinite(norm(vertices[2] - vertices[1])) || throw(ArgumentError("nonfinite length"))
        return new{eltype(first(vertices))}(vertices)
    end
end

"""
    TriangleDomain(a, b, c)

A flat closed triangle with noncollinear vertices in two or three dimensions.
Its measure is physical area. Use `IntegralFunctional(TriangleDomain(a,b,c))`
for integration with a supported kernel. Triangle-pair formulas require 3D.
"""
struct TriangleDomain{T <: Real} <: Domain
    vertices::NTuple{3, Vector{T}}

    function TriangleDomain(a::AbstractVector{<:Real}, b::AbstractVector{<:Real}, c::AbstractVector{<:Real})
        vertices = _facet_vertices((a, b, c))
        length(a) in (2, 3) || throw(DimensionMismatch("expected a 2D or 3D triangle"))
        face = new{eltype(first(vertices))}(vertices)
        area = volume(face)
        isfinite(area) && area > 0 || throw(ArgumentError("expected finite positive area"))
        return face
    end
end

const _Facet = Union{SegmentDomain, TriangleDomain}

Base.ndims(d::_Facet) = length(first(d.vertices))
Base.getindex(d::_Facet, i::Integer) = d.vertices[i]
volume(d::SegmentDomain) = norm(d[2] - d[1])
function volume(d::TriangleDomain)
    u, v = d[2] - d[1], d[3] - d[1]
    return (ndims(d) == 2 ? abs(u[1] * v[2] - u[2] * v[1]) : norm(cross(u, v))) / 2
end

function Base.in(x::AbstractVector{<:Real}, d::SegmentDomain)
    length(x) == ndims(d) || return false
    a, b = d.vertices
    a == b && return x == a
    u = b - a
    i = argmax(abs.(u))
    t = (x[i] - a[i]) / u[i]
    return 0 <= t <= 1 && x - a ≈ t * u
end

function Base.in(x::AbstractVector{<:Real}, d::TriangleDomain)
    length(x) == ndims(d) || return false
    a, b, c = d.vertices
    U = hcat(b - a, c - a)
    t = U \ (x - a)
    tol = 16eps(eltype(t))
    return minimum(t) >= -tol && sum(t) <= 1 + tol && U * t ≈ x - a
end

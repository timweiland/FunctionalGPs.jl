export TriangleIntegral

include("triangle_rules.jl")

function _surface_jacobian(u, v)
    length(u) == 2 && return abs(u[1] * v[2] - u[2] * v[1])
    return norm(cross(u, v))
end

function _triangle_vertices(a, b, c)
    shape = _quadrature_point_shape(a)
    shape == _quadrature_point_shape(b) == _quadrature_point_shape(c) ||
        throw(DimensionMismatch("triangle vertices must have the same dimension"))
    shape in ((2,), (3,)) || throw(ArgumentError("expected 2D or 3D vertices"))
    return float.(a), float.(b), float.(c)
end

function _triangle_rule(vertices, rule, average)
    a, b, c = vertices
    u, v = b - a, c - a
    area = _surface_jacobian(u, v) / 2
    isfinite(area) && area > 0 || throw(ArgumentError("expected a triangle with finite, positive area"))
    T = typeof(area)
    X = [a .+ T(s) .* u .+ T(t) .* v for (s, t, _) in rule]
    scale = average ? one(area) : area
    return X, [T(w) * scale for (_, _, w) in rule]
end

"""
    TriangleIntegral(a, b, c; degree=6, average=false)
    TriangleIntegral([(a₁, b₁, c₁), ...]; degree=6, average=false)

Approximate the integral of a scalar field over one or more flat triangles.
Use finite 2D or 3D coordinate vectors. Each triangle must have positive area.
Set `average=true` to divide each integral by its area.

Choose a symmetric rule of polynomial degree 1, 2, 4, 5, 6, 8, 10, 12 or 16.
The default uses 12 points. The resulting [`QuadratureFunctional`](@ref) uses
the same nodes and weights for the mean and every covariance block. Degree
refers to polynomial exactness on each triangle. Check convergence separately
for nonpolynomial integrands.
"""
TriangleIntegral(a, b, c; kwargs...) = TriangleIntegral([(a, b, c)]; kwargs...)

function TriangleIntegral(
        faces::AbstractVector{<:Tuple{Any, Any, Any}};
        degree::Integer = 6, average::Bool = false,
    )
    isempty(faces) && throw(ArgumentError("provide at least one triangle"))
    rule = _triangle_nodes(degree)
    rules = map(faces) do face
        return _triangle_rule(_triangle_vertices(face...), rule, average)
    end
    return QuadratureFunctional(rules)
end
include("matern_triangle.jl")

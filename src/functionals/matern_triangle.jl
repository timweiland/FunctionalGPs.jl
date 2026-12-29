# The columns after degree are the unit equilateral RMS constants for
# Matérn 3/2 and 5/2, rounded up. The test reconstructs them from moments.
# A centroid rule lacks the second moments needed for the 5/2 bound.
const _matern_triangle_errors = (
    (1, 0.223298, Inf),
    (2, 0.045832, 0.020072),
    (4, 0.020466, 0.005298),
    (5, 0.017742, 0.004624),
    (6, 0.011414, 0.002253),
    (8, 0.007459, 0.001175),
    (10, 0.004379, 0.000567),
    (12, 0.002886, 0.000313),
    (16, 0.00173, 0.000151),
)

function _triangle_error_factor(vertices, scales, p)
    a, b, c = vertices
    length(a) == length(scales) || throw(DimensionMismatch("expected one lengthscale per coordinate"))
    # Columns of the map from a unit equilateral triangle in kernel units.
    u = (b - a) ./ scales
    v = (2 .* ((c - a) ./ scales) .- u) ./ sqrt(3)
    J = _surface_jacobian(u, v)
    isfinite(J) && J > 0 || throw(ArgumentError("invalid scaled triangle area"))
    uu, vv = dot(u, u), dot(v, v)
    s = sqrt((uu + vv + hypot(uu - vv, 2dot(u, v))) / 2)
    return (s / sqrt(J)) * s^(p + 0.5)
end

function _split_triangle_rule(nodes)
    # Four congruent subtriangles. The central one has its apex reversed.
    result = similar(nodes, 0)
    sizehint!(result, 4length(nodes))
    for (x, y, w) in nodes
        push!(
            result, (x / 2, y / 2, w / 4), ((1 + x) / 2, y / 2, w / 4),
            (x / 2, (1 + y) / 2, w / 4), ((1 - x) / 2, (1 - y) / 2, w / 4)
        )
    end
    return result
end

function _matern_triangle_rule(vertices, scales, p, tol, maxdepth)
    factor = _triangle_error_factor(vertices, scales, p)
    for depth in 0:maxdepth
        for rule in _matern_triangle_errors
            factor * rule[p + 1] <= tol || continue
            nodes = _triangle_nodes(first(rule))
            for _ in 1:depth
                nodes = _split_triangle_rule(nodes)
            end
            return nodes
        end
        # The RMS error of the average of four children is at most the
        # largest child error, even when their errors are correlated.
        factor *= 2.0^(-p - 0.5)
    end
    throw(ArgumentError("triangle rule exceeds tol at maxdepth=$maxdepth. Refine the face or increase tol."))
end

"""
    TriangleIntegral(k::HalfIntegerMaternKernel, a, b, c; tol=1e-3, average=false, maxdepth=3)
    TriangleIntegral(k::HalfIntegerMaternKernel, faces; tol=1e-3, average=false, maxdepth=3)

Choose a positive quadrature rule per flat triangle for a radial Matérn 3/2
or 5/2 kernel with one lengthscale per coordinate. The budget `tol` applies
to the prior RMS error of each **average**, in units of the pointwise prior
standard deviation. For the default area integral, multiply this error by
the face area. The estimate concerns field values. It gives no accuracy
guarantee for derivatives, posterior predictions or the PDE solution.

If no single rule meets the budget, split into four congruent triangles,
up to `maxdepth` levels. Failure raises an error. Rebuild the functional
after changing lengthscales or smoothness. The returned quadrature is fixed
and never switches rules between covariance entries.
"""
function TriangleIntegral(
        k::HalfIntegerMaternKernel{P}, faces::AbstractVector{<:Tuple{Any, Any, Any}};
        tol::Real = 1.0e-3, average::Bool = false, maxdepth::Integer = 3
    ) where {P}
    P in (1, 2) || throw(ArgumentError("expected Matérn smoothness 3/2 or 5/2"))
    isempty(faces) && throw(ArgumentError("provide at least one triangle"))
    isfinite(tol) && tol > 0 || throw(ArgumentError("tol must be positive and finite"))
    0 <= maxdepth <= 4 || throw(ArgumentError("maxdepth must be between 0 and 4"))
    scales = k.lengthscales
    all(x -> isfinite(x) && x > 0, scales) || throw(ArgumentError("invalid lengthscales"))
    rules = map(faces) do face
        vertices = _triangle_vertices(face...)
        nodes = _matern_triangle_rule(vertices, scales, P, tol, maxdepth)
        return _triangle_rule(vertices, nodes, average)
    end
    return QuadratureFunctional(rules)
end

TriangleIntegral(k::HalfIntegerMaternKernel, a, b, c; kwargs...) = TriangleIntegral(k, [(a, b, c)]; kwargs...)

module CompactFacets

    using LinearAlgebra

    function geometry(k, points)
        d = length(first(points))
        d > 0 && all(x -> x isa AbstractVector{<:Real} && length(x) == d, points) ||
            throw(DimensionMismatch("expected coordinate vectors of the same positive dimension"))
        X = map(x -> collect(Float64, x), points)
        all(x -> all(isfinite, x), X) || throw(ArgumentError("nonfinite coordinate"))
        ell = Float64.(k.lengthscales)
        ell isa Real || length(ell) == d || throw(DimensionMismatch("lengthscales and coordinates disagree"))
        all(t -> isfinite(t) && t > 0, ell) || throw(ArgumentError("expected positive finite lengthscales"))
        return X, ell, isempty(k.poly.coeffs) ? [0.0] : k.poly.coeffs
    end

    # I_j = integral_0^z (a²+t²)^(j/2) dt.
    function _powers(z, a, n)
        r = hypot(z, a)
        I = Vector{typeof(r)}(undef, n + 1)
        I[1] = z
        if n >= 1
            I[2] = iszero(a) ? z * r / 2 : (z * r + a^2 * asinh(z / a)) / 2
        end
        for j in 2:n
            I[j + 1] = (z * r^j + j * a^2 * I[j - 1]) / (j + 1)
        end
        return I
    end

    function _first(z, h, coeffs)
        h >= 1 && return zero(h)
        s = sqrt(1 - h^2)
        I = _powers(clamp(z, -s, s), h, length(coeffs) - 1)
        return sum(c * I[i] for (i, c) in enumerate(coeffs))
    end

    function _moment(r, h, coeffs)
        return sum(c * (r^(i + 1) - h^(i + 1)) / (i + 1) for (i, c) in enumerate(coeffs))
    end

    function compact_point(a, b, x, ell, coeffs)
        v, y = (b - a) ./ ell, (a - x) ./ ell
        l = norm(v)
        iszero(l) && return zero(l)
        if eltype(v) == Float64 && (l < 1.0e-5 || length(coeffs) > 12)
            return Float64(compact_point(BigFloat.(a), BigFloat.(b), BigFloat.(x), BigFloat.(ell), coeffs))
        end
        u = v / l
        z = dot(y, u)
        h = norm(y - z * u)
        (h >= 1 || hypot(h, clamp(0, z, z + l)) >= 1) && return zero(l)
        return norm(b - a) / l * (_first(z + l, h, coeffs) - _first(z, h, coeffs))
    end

    # Signed primitive of the compact radial field along a polygon edge.
    # b is signed distance to the in-plane origin, h is the plane offset.
    function _compact_edge(z, b, h, coeffs)
        iszero(b) && return zero(z)
        a = hypot(b, h)
        cut = sqrt(max(zero(a), 1 - a^2))
        t = clamp(z, -cut, cut)
        r = hypot(t, a)
        I = _powers(t, a, length(coeffs) - 1)
        even = zero(a)
        odd = asinh(t / a) - 2h / abs(b) * atan((abs(b) / (a + h)) * (t / (r + a)))
        value = zero(a)
        for (i, c) in enumerate(coeffs)
            if isodd(i)
                even = I[i] + h^2 * even
                value += c * even / (i + 1)
            else
                odd = I[i] + h^2 * odd
                value += c * odd / (i + 1)
            end
        end
        tail = atan(z / abs(b)) - atan(t / abs(b))
        return b * value + sign(b) * _moment(one(h), h, coeffs) * tail
    end

    # In scaled coordinates the displacement sweeps a triangle or parallelogram.
    # Project the origin onto its plane and integrate the radial field along
    # the boundary. Divide by the scaled Jacobian before restoring physical units.
    function _plane(y, v, w, triangle, coeffs)
        l = norm(v)
        iszero(l) && return zero(l)
        u = v / l
        k = dot(u, w)
        t = w - k * u
        t -= dot(t, u) * u
        m = norm(t)
        iszero(m) && return zero(m)
        e = t / m
        x0, y0 = dot(y, u), dot(y, e)
        h = norm(y - x0 * u - y0 * e)
        h >= 1 && return zero(l)
        vertices = triangle ? ((x0, y0), (x0 + l, y0), (x0 + k, y0 + m)) :
            ((x0, y0), (x0 + l, y0), (x0 + l + k, y0 + m), (x0 + k, y0 + m))
        total = zero(l)
        for i in eachindex(vertices)
            x1, y1 = vertices[i]
            x2, y2 = vertices[mod1(i + 1, length(vertices))]
            ds = hypot(x2 - x1, y2 - y1)
            iszero(ds) && continue
            tx, ty = (x2 - x1) / ds, (y2 - y1) / ds
            b = x1 * ty - y1 * tx
            z = x1 * tx + y1 * ty
            total += _compact_edge(z + ds, b, h, coeffs) - _compact_edge(z, b, h, coeffs)
        end
        return total / (l * m)
    end

    # When the parallelogram collapses, a second primitive along the
    # common direction gives the double integral by endpoint differences.
    function _parallel(y, v, w, coeffs)
        l = norm(v)
        u = v / l
        m = dot(w, u)
        z = dot(y, u)
        h = norm(y - z * u)
        h >= 1 && return zero(h)
        J(t) = t * _first(t, h, coeffs) - _moment(min(one(h), hypot(h, t)), h, coeffs)
        return (J(z + l + m) - J(z + l) - J(z + m) + J(z)) / (l * m)
    end

    function compact_pair(a, b, c, d, ell, coeffs)
        y, v, w = (a - c) ./ ell, (b - a) ./ ell, (c - d) ./ ell
        area = norm(b - a) * norm(d - c)
        iszero(area) && return zero(area)
        # Bounding box rejection before any special functions.
        lower = max.(min.(a, b) - max.(c, d), min.(c, d) - max.(a, b), 0) ./ ell
        norm(lower) >= 1 && return zero(area)
        u = v / norm(v)
        angle = norm(w - dot(w, u) * u) / norm(w)
        T = eltype(v)
        # Near parallelism makes the signed boundary terms almost cancel.
        if T == Float64 && (length(coeffs) > 12 || angle < 1.0e-4 || min(norm(v), norm(w)) < 1.0e-4)
            return Float64(
                compact_pair(
                    BigFloat.(a), BigFloat.(b), BigFloat.(c),
                    BigFloat.(d), BigFloat.(ell), coeffs
                )
            )
        end
        if angle < 32eps(T)
            return area * _parallel(y, v, w, coeffs)
        end
        return area * _plane(y, v, w, false, coeffs)
    end

    function _jacobian(v, w)
        n = norm(v)
        iszero(n) && return zero(n)
        e = v / n
        return n * norm(w - dot(e, w) * e)
    end

    function compact_triangle(a, b, c, x, ell, coeffs)
        jac = _jacobian(b - a, c - a)
        iszero(jac) && return zero(jac)
        v, w = (b - a) ./ ell, (c - a) ./ ell
        if eltype(v) == Float64 && (length(coeffs) > 12 || _jacobian(v, w) < 1.0e-5 * max(1, norm(v) * norm(w)))
            return Float64(compact_triangle(BigFloat.(a), BigFloat.(b), BigFloat.(c), BigFloat.(x), BigFloat.(ell), coeffs))
        end
        return jac * _plane((a - x) ./ ell, v, w, true, coeffs)
    end

end # module CompactFacets

"""
    FunctionalGPs.segment_point(k::CompactPolynomialKernel, (a, b), x)

Integrate `k(y, x)` in physical arclength along a segment. The polynomial
is integrated only where the segment intersects the kernel support. Inputs
are converted to Float64. The formulas use extra precision for short segments
and high polynomial degrees.

```julia
k = WendlandKernel(2, 1)
FunctionalGPs.segment_point(k, ([-2., 0.], [2., 0.]), [0., 0.])
```
"""
function segment_point(k::CompactPolynomialKernel, edge::Tuple{Any, Any}, x)
    points, ell, coeffs = CompactFacets.geometry(k, (edge..., x))
    return CompactFacets.compact_point(points..., ell, coeffs)
end

"""
    FunctionalGPs.segment_pair(k::CompactPolynomialKernel, (a, b), (c, d))

Integrate `k(x, y)` over two segments in physical arclength. The displacements
form a parallelogram. Parallel segments use a one-dimensional antiderivative.
Nearly parallel segments may require slower high-precision arithmetic.
The return value is Float64.

```julia
edge = ([0., 0.], [1., 0.])
FunctionalGPs.segment_pair(WendlandKernel(2, 1), edge, edge)
```
"""
function segment_pair(k::CompactPolynomialKernel, left::Tuple{Any, Any}, right::Tuple{Any, Any})
    points, ell, coeffs = CompactFacets.geometry(k, (left..., right...))
    return CompactFacets.compact_pair(points..., ell, coeffs)
end

"""
    FunctionalGPs.triangle_point(k::CompactPolynomialKernel, (a, b, c), x)

Integrate `k(y, x)` over a flat triangle in physical area units. The
boundary formula accounts for intersections with the support ball, including
the case where the support lies entirely inside the triangle. Coordinates and
the result use Float64.

```julia
T = ([0.,0.,0.], [2.,0.,0.], [0.,2.,0.])
FunctionalGPs.triangle_point(WendlandKernel(3, 1), T, [0.,0.,0.])
```
"""
function triangle_point(k::CompactPolynomialKernel, face::Tuple{Any, Any, Any}, x)
    points, ell, coeffs = CompactFacets.geometry(k, (face..., x))
    return CompactFacets.compact_triangle(points..., ell, coeffs)
end

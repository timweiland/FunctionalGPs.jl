# Reduce straight facets to line integrals in the scaled lag coordinates.
module RadialFacets

    using LinearAlgebra
    import ..HalfIntegerMaternKernel

    # The panel rules and the geometric predicates below use Float64. Reject AD
    # numbers here instead of silently discarding their tangents.
    const Coordinate = Union{Integer, Float16, Float32, Float64}

    function geometry(k::HalfIntegerMaternKernel{P, D}, vertices, atol = 1.0e-12) where {P, D}
        P in (0, 1, 2) || throw(ArgumentError("facet integrals support Matérn orders 0, 1, 2"))
        isfinite(atol) && atol > 0 || throw(ArgumentError("expected finite positive atol"))
        lengthscales = k.lengthscales
        ell = lengthscales isa Number ? (lengthscales,) : lengthscales
        all(t -> t isa Coordinate && isfinite(t) && t > 0, ell) ||
            throw(ArgumentError("expected finite positive real lengthscales convertible to Float64"))
        points = map(vertices) do x
            x isa AbstractVector && length(x) == D && D > 0 ||
                throw(DimensionMismatch("each vertex must be a vector of length $D"))
            all(t -> t isa Coordinate && isfinite(t), x) ||
                throw(ArgumentError("expected finite coordinates convertible to Float64"))
            return collect(Float64, x)
        end
        return points, collect(Float64, ell)
    end

    _scale(ell, p) = sqrt(2p + 1) ./ ell

    function _k(r, p)
        r > 740 && return 0.0
        return exp(-r) * (1 + (p > 0 ? r : 0.0) + (p == 2 ? r * r / 3 : 0.0))
    end

    function _gauss(n)
        j = collect(1:(n - 1))
        x, V = eigen(SymTridiagonal(zeros(n), j ./ sqrt.(4 .* j .^ 2 .- 1)))
        return (x .+ 1) ./ 2, V[1, :] .^ 2
    end

    const G8 = _gauss(8)
    const G16 = _gauss(16)

    function _panel(f, a, b, rule)
        x, w = rule
        s = 0.0
        for i in eachindex(x)
            s += w[i] * f(muladd(b - a, x[i], a))
        end
        return (b - a) * s
    end

    function _integrate(f, a, b, tol, depth = 20)
        a == b && return 0.0
        u = _panel(f, a, b, G8)
        v = _panel(f, a, b, G16)
        abs(u - v) <= tol + 2.0e-13 * abs(v) && return v
        depth == 0 && error("panel refinement exhausted, unresolved integral")
        m = (a + b) / 2
        return _integrate(f, a, m, tol / 2, depth - 1) + _integrate(f, m, b, tol / 2, depth - 1)
    end

    # Split at the closest point and at scaled distances from it. Avoid missing
    # a very narrow peak on a long segment, even if it is near an endpoint.
    function _along(f, z0, len, tol)
        a, s = 0.0, 0.0
        for z in (-32.0, -4.0, -1.0, 0.0, 1.0, 4.0, 32.0)
            b = (z - z0) / len
            if a < b < 1
                s += _integrate(f, a, b, tol / 8)
                a = b
            end
        end
        return s + _integrate(f, a, 1.0, tol / 8)
    end

    # Moments M_j(d) = integral_0^1 (dt)^j exp(-dt) dt, j=0:3.
    # Use the convergent Taylor series when the antiderivatives would cancel.
    function _moments(d)
        if d < 0.75
            a, b, c, e = 1.0, 0.5, 1 / 3, 0.25
            v = 1.0
            for i in 1:18
                v *= -d / i
                a += v / (i + 1)
                b += v / (i + 2)
                c += v / (i + 3)
                e += v / (i + 4)
                abs(v) < 1.0e-18 && break
            end
            return a, d * b, d^2 * c, d^3 * e
        end
        z = exp(-d)
        a = -expm1(-d) / d
        b = a - z
        c = 2b - d * z
        return a, b, c, 3c - d^2 * z
    end

    # Mean of k(h+t*d) and (t*d)*k(h+t*d) on the unit interval.
    function _kmom(h, d, p)
        h > 740 && return 0.0, 0.0
        a, b, c, e = _moments(d)
        u, z = p == 0 ? 0.0 : 1.0, p == 2 ? 1 / 3 : 0.0
        c0, c1 = 1 + u * h + z * h^2, u + 2z * h
        w = exp(-h)
        return w * (c0 * a + c1 * b + z * c), w * (c0 * b + c1 * c + z * e)
    end

    # Flux factor for planar radial divergence, with an out-of-plane offset H.
    function _flux(rho, H, p)
        rho == 0 && return 0.5 * _k(H, p)
        s = hypot(rho, H) + H
        d = rho * (rho / s)
        v, w = _kmom(H, d, p)
        return (H * v + w) / s
    end

    # Integrate k(abs(z+t*len)) times a linear weight from w0 to w1 over [0,1].
    function _collinear(z, len, w0, w1, p)
        if z + len <= 0
            z = -(z + len)
            w0, w1 = w1, w0
        elseif z < 0
            f = -z / len
            mid = w0 + (w1 - w0) * f
            return f * _collinear(0.0, -z, mid, w0, p) +
                (1 - f) * _collinear(0.0, z + len, mid, w1, p)
        end
        v, w = _kmom(z, len, p)
        return len == 0 ? (w0 + w1) * v / 2 : w0 * v + (w1 - w0) * (w / len)
    end

    function _line(z, len, H, w0, w1, p, tol)
        H == 0 && return _collinear(z, len, w0, w1, p)
        f(t) = (w0 + (w1 - w0) * t) * _k(hypot(H, muladd(len, t, z)), p)
        return _along(f, z, len, tol)
    end

    function _point(W, U, p, tol)
        L = norm(U)
        e = U / L
        z = dot(W, e)
        H = norm(W - z * e)
        H <= 8eps() * norm(W) && (H = 0.0)
        return _line(z, L, H, 1.0, 1.0, p, tol)
    end

    """Covariance of a physical arclength integral on [a,b] and a point x."""
    function radial_point(a, b, x, ell, p; tol = 1.0e-12)
        s = _scale(ell, p)
        u = b - a
        iszero(norm(u)) && return 0.0
        return norm(u) * _point(s .* (a - x), s .* u, p, tol / norm(u))
    end

    # A segment pair with parallel scaled directions reduces to a piecewise
    # linear trapezoidal weight on the scalar lag coordinate.
    function _parallel(W, U, V, p, tol)
        e = U / norm(U)
        z = dot(W, e)
        H = norm(W - z * e)
        H <= 8eps() * norm(W) && (H = 0.0)
        v = dot(V, e)
        z += min(0.0, v)
        m, n = minmax(norm(U), abs(v))
        left = _line(z, m, H, 0.0, 1.0, p, tol)
        right = _line(z + n, m, H, 1.0, 0.0, p, tol)
        middle = n == m ? 0.0 : _line(z + m, n - m, H, 1.0, 1.0, p, tol)
        return (m / n) * (left + right) + (1 - m / n) * middle
    end

    # Integrate a radial function over the affine image of either the unit
    # square or the unit simplex. Return the integral in parameter coordinates.
    function _planar(W, U, V, p, tri, tol)
        L = norm(U)
        e = U / L
        vx = dot(V, e)
        orth = V - vx * e
        vy = norm(orth)
        sine = vy / norm(V)
        if !tri && sine <= 16eps()
            return _parallel(W, U, V, p, tol)
        elseif sine < 1.0e-4 || norm(W) > 1.0e3 * min(L, norm(V))
            # The boundary form loses digits on thin or far-away polygons. Retain
            # the small skew and integrate point-segment covariances instead.
            if tri
                f(t) = (1 - t) * _point(W + t * V, (1 - t) * U, p, tol / 4)
                return _integrate(f, 0.0, 1.0, tol)
            end
            g(t) = _point(W + t * V, U, p, tol / 4)
            return _integrate(g, 0.0, 1.0, tol)
        end
        e2 = orth / vy
        # Reorthogonalize the second axis near parallelism.
        e2 -= dot(e, e2) * e
        e2 /= norm(e2)
        x, y = dot(W, e), dot(W, e2)
        H = norm(W - x * e - y * e2)
        H <= 16eps() * norm(W) && (H = 0.0)
        # For planar lag y and orthogonal offset H, the planar divergence of
        # y*_flux(norm(y),H,p) equals the kernel. Along an oriented edge,
        # dot(y,outward_normal)*ds becomes the constant determinant times dt.
        area = L * vy
        function edge(x0, y0, dx, dy)
            det = x0 * dy - y0 * dx
            iszero(det) && return 0.0
            len = hypot(dx, dy)
            z = (x0 * dx + y0 * dy) / len
            f(t) = _flux(hypot(muladd(t, dx, x0), muladd(t, dy, y0)), H, p)
            return det * _along(f, z, len, tol * area / (4abs(det)))
        end
        result = edge(x, y, L, 0.0) + edge(x + vx, y + vy, -vx, -vy)
        if tri
            result += edge(x + L, y, vx - L, vy)
        else
            result += edge(x + L, y, vx, vy) + edge(x + L + vx, y + vy, -L, 0.0)
        end
        return result / area
    end

    """Covariance of physical segment integrals on [a,b] and [c,d]."""
    function radial_pair(a, b, c, d, ell, p; tol = 1.0e-12)
        s = _scale(ell, p)
        u, v = b - a, c - d
        J = norm(u) * norm(v)
        iszero(J) && return 0.0
        return J * _planar(s .* (a - c), s .* u, s .* v, p, false, tol / J)
    end

    """Covariance of a physical triangle integral and a point x."""
    function radial_triangle(a, b, c, x, ell, p; tol = 1.0e-12)
        s = _scale(ell, p)
        u, v = b - a, c - a
        iszero(norm(u)) && return 0.0
        e = u / norm(u)
        J = norm(u) * norm(v - dot(e, v) * e)
        J <= 8eps() * norm(u) * norm(v) && return 0.0
        return J * _planar(s .* (a - x), s .* u, s .* v, p, true, tol / J)
    end

end

"""
    FunctionalGPs.segment_point(k::HalfIntegerMaternKernel, (a,b), x; atol=1e-12)

Integrate `k(y,x)` in arclength along the straight segment from `a` to `b`.
All points are vectors with one entry per lengthscale. Supports Matérn
smoothness 1/2, 3/2 and 5/2, including distinct lengthscales per axis.
Collinear integrals use elementary antiderivatives. Off the line an
adaptive Gauss rule integrates the remaining scalar function.

```julia
k = HalfIntegerMaternKernel(1, [0.4,0.6])
edge = ([0.,0.], [1.,1.])
FunctionalGPs.segment_point(k, edge, [0.,1.])
```

These facet integrals use Float64 arithmetic and do not support automatic
differentiation. `atol` is a requested absolute quadrature accuracy in
physical units. The panel error estimate is heuristic.
"""
function segment_point(k::HalfIntegerMaternKernel{P}, edge::Tuple{Any, Any}, x; atol = 1.0e-12) where {P}
    (a, b, y), ell = RadialFacets.geometry(k, (edge..., x), atol)
    return RadialFacets.radial_point(a, b, y, ell, P; tol = atol)
end

"""
    FunctionalGPs.segment_pair(k::HalfIntegerMaternKernel, (a,b), (c,d); atol=1e-12)

Integrate the kernel in physical arclength over two straight segments.
Collinear segments use elementary antiderivatives. Parallel, offset
segments reduce to a scalar integral with a trapezoidal weight. Otherwise
the lag sweeps a parallelogram, integrated by its boundary with adaptive
Gauss rules. Nearly parallel segments can require nested quadrature.

```julia
k = HalfIntegerMaternKernel(2, [0.4,0.6])
FunctionalGPs.segment_pair(k, ([0.,0.],[1.,1.]), ([1.,0.],[0.,1.]))
```

The Float64 restrictions and `atol` convention of `segment_point` apply.
Separate numerical integration of covariance entries can affect positive
semidefiniteness near singularity.
"""
function segment_pair(k::HalfIntegerMaternKernel{P}, left::Tuple{Any, Any}, right::Tuple{Any, Any}; atol = 1.0e-12) where {P}
    (a, b, c, d), ell = RadialFacets.geometry(k, (left..., right...), atol)
    return RadialFacets.radial_pair(a, b, c, d, ell, P; tol = atol)
end

"""
    FunctionalGPs.triangle_point(k::HalfIntegerMaternKernel, (a,b,c), x; atol=1e-12)

Integrate `k(y,x)` in physical area over a flat triangle. A planar divergence
identity reduces the integral to three scalar edge integrals. Very thin
triangles can require nested quadrature. Degenerate triangles have zero area.
The Float64 restrictions and `atol` convention of `segment_point` apply.

```julia
k = HalfIntegerMaternKernel(1, [0.5,0.5,0.5])
face = ([0.,0.,0.],[1.,0.,0.],[0.,1.,0.])
FunctionalGPs.triangle_point(k,face,[0.,0.,1.])
```
"""
function triangle_point(k::HalfIntegerMaternKernel{P}, face::Tuple{Any, Any, Any}, x; atol = 1.0e-12) where {P}
    (a, b, c, y), ell = RadialFacets.geometry(k, (face..., x), atol)
    return RadialFacets.radial_triangle(a, b, c, y, ell, P; tol = atol)
end

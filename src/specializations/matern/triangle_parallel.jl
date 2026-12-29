module ParallelRadial

using LinearAlgebra
import ..SkewRadial

import ...RadialFacets: _gauss

function setup(A, B, ell)
    e = ell isa Number ? fill(Float64(ell), 3) : collect(Float64, ell)
    length(e) == 3 && all(v -> isfinite(v) && v > 0, e) || throw(ArgumentError("invalid ell"))
    length(A) == length(B) == 3 || throw(DimensionMismatch())
    all(x -> length(x) == 3 && all(isfinite, x), (A..., B...)) || throw(DimensionMismatch())
    origin = A[1]
    T = map(x -> (x - origin) ./ e, A)
    U = map(x -> (x - origin) ./ e, B)
    N = normal(T)
    M = normal(U)
    return T, U, N, M
end
normal(T) = cross(T[2] - T[1], T[3] - T[1])
parallel_normals(N, M) = norm(cross(N, M)) <= 64eps() * norm(N) * norm(M)

const rules = Dict(n => _gauss(n) for n in (4, 8, 12, 16, 24, 32, 48, 64, 96))
gauss(n) = get(() -> _gauss(n), rules, n)

# M_j(d) = integral from 0 to 1 of t^j exp(-d t), j=0,...,5.
# For small d start with M5 via the positive expansion about t=1.
@inline function moments(d)
    d isa BigFloat && return SkewRadial._Q(d)
    f = exp(-d)
    if d < 3
        s = term = 1 / 6
        for i in 1:40
            term *= d / (6 + i)
            s += term
            term < 1.0e-18 && break
        end
        a5 = s * f
        a4 = (a5 * d + f) / 5
        a3 = (a4 * d + f) / 4
        a2 = (a3 * d + f) / 3
        a1 = (a2 * d + f) / 2
        a0 = a1 * d + f
    else
        a0 = (1 - f) / d
        a1 = (a0 - f) / d
        a2 = (2a1 - f) / d
        a3 = (3a2 - f) / d
        a4 = (4a3 - f) / d
        a5 = (5a4 - f) / d
    end
    return (a0, a1, a2, a3, a4, a5)
end

# J0 and J2 for the 2D radial divergence, in scaled coordinates.
@inline function radial_moments(rho, h, p)
    rho == 0 && h == 0 && return (0.5, 0.25)
    h > 740 && return (0.0, 0.0)
    R = hypot(h, rho)
    delta = rho * (rho / (R + h))
    a, b = h / (R + h), delta / (R + h)
    v = moments(delta)
    c = p == 2 ? one(h) / 3 : zero(h)
    c0 = p == 0 ? 1.0 : 1 + h + c * h * h
    c1 = p == 0 ? 0.0 : delta * (1 + 2c * h)
    c2 = c * delta^2
    m = ntuple(i -> c0 * v[i] + c1 * v[i + 1] + c2 * v[i + 2], 4)
    factor = exp(-h)
    return factor * (a * m[1] + b * m[2]), factor * (2a * a * m[2] + 3a * b * m[3] + b * b * m[4])
end

# A panel has a linear planar coordinate and two quadratic multipliers of J0,J2.
struct Panel{T}
    x::T
    y::T
    dx::T
    dy::T
    c::NTuple{3, T}
    q::NTuple{3, T}
    lo::T
    hi::T
end
struct ParallelPlan{T}
    panels::Vector{Panel{T}}
    h::T
    factor::T
    self::Bool
end
det2(x, y) = x[1] * y[2] - x[2] * y[1]
rot(x) = [x[2], -x[1]]
basis(T, N) = hcat(normalize(T[2] - T[1]), cross(normalize(N), normalize(T[2] - T[1])))
function panel!(panels, x, d, c, q)
    len = norm(d)
    len == 0 && return
    z = dot(x, d) / len
    lo = zero(len)
    # Split near the projected closest point and at kernel-scale distances.
    for cut in (-24.0, -4.0, -1.0, 0.0, 1.0, 4.0, 24.0, Inf)
        hi = min(one(len), (oftype(len, cut) - z) / len)
        hi <= lo && continue
        push!(panels, Panel(x[1], x[2], d[1], d[2], c, q, lo, hi))
        lo = hi
        hi == 1 && break
    end
    return
end

# Integrate multiplier (a+u⋅z)(b+v⋅z) over a triangle or parallelogram of lags.
function polygon!(panels, poly, factor, a, u, b, v)
    orient = sign(det2(poly[2] - poly[1], poly[end] - poly[1]))
    for i in eachindex(poly)
        x = poly[i]
        d = poly[mod1(i + 1, length(poly))] - x
        f = orient * factor
        area = f * det2(x, d)
        lin = f * dot(a * v + b * u, rot(d))
        c = (area * a * b + lin * dot(x, x), 2lin * dot(x, d), lin * dot(d, d))
        q = (
            area * dot(x, u) * dot(x, v), area * (dot(x, u) * dot(d, v) + dot(x, v) * dot(d, u)),
            area * dot(d, u) * dot(d, v),
        )
        all(iszero, c) && all(iszero, q) && continue
        panel!(panels, x, d, c, q)
    end
    return
end

# Prism edge(t) × face(y) with lag z = edge(t)-y and affine weight a+u⋅z.
function prism!(panels, start, stop, face, factor, a, u)
    d = stop - start
    zero2 = zero(start)
    for x in (start, stop)
        polygon!(panels, map(y -> x - y, face), factor / 2, a, u, one(a), zero2)
    end
    orient = sign(det2(face[2] - face[1], face[3] - face[1]))
    for i in 1:3
        y = face[i]
        e = face[mod1(i + 1, 3)] - y
        D = det2(d, e)
        abs(D) <= 64eps() * norm(d) * norm(e) && continue
        v = rot(e) / D
        z = start - y
        b = -0.5 - dot(v, z)
        polygon!(panels, (z, z + d, z + d - e, z - e), factor * orient * sign(D), a, u, b, v)
    end
    return
end

function nearly_aligned(d, e)
    v = abs(det2(d, e)) / (norm(d) * norm(e))
    return 64eps() < v < 1.0e-4
end

function prepare_parallel(A, B, ell; shortcut = true, high = false)
    # Simultaneous translation of both triangles leaves the lag invariant.
    # The divergence of (x-center)*k(x-y)/2 along that translation is k.
    # Each of the six resulting prisms has an affine lag weight.
    T, U, N, M = setup(A, B, ell)
    if high
        e = BigFloat.(ell)
        T = map(x -> (BigFloat.(x) - BigFloat.(A[1])) ./ e, A)
        U = map(x -> (BigFloat.(x) - BigFloat.(A[1])) ./ e, B)
        N, M = normal(T), normal(U)
    end
    panels = Panel{eltype(N)}[]
    L = norm(N) * norm(M)
    L == 0 && return ParallelPlan(panels, zero(L), zero(L), false)
    high || parallel_normals(N, M) || throw(ArgumentError("planes not parallel"))
    Q = basis(T, N)
    X, Y = map(t -> Q' * t, T), map(t -> Q' * t, U)
    factor = norm(normal(A)) * norm(normal(B)) / L
    h = abs(dot(normalize(N), U[1]))
    if shortcut && all(x -> x in B, A)
        # Along each ray through the difference hexagon the triangle
        # overlap is area(A)*(1-t)^2, t from the center to the boundary.
        # Difference hexagon, retaining one of each opposite pair of sectors.
        for i in 1:3
            a = X[mod1(i + 1, 3)] - X[i]
            b = X[mod1(i + 2, 3)] - X[i]
            z = ntuple(_ -> zero(L), 3)
            panel!(panels, a, b - a, z, z)
        end
        return ParallelPlan(panels, zero(L), factor * L, true)
    end
    if !high && any(
            nearly_aligned(X[i] - X[mod1(i + 1, 3)], Y[j] - Y[mod1(j + 1, 3)])
                for i in 1:3 for j in 1:3
        )
        return prepare_parallel(A, B, ell; shortcut, high = true)
    end
    center = sum(X) / 3
    for (face, other, first) in ((X, Y, true), (Y, X, false))
        orient = sign(det2(face[2] - face[1], face[3] - face[1]))
        for i in 1:3
            start = face[i]
            stop = face[mod1(i + 1, 3)]
            n = orient * rot(stop - start) / 2
            a = dot(start - center, n)
            u = first ? zero(n) : -n
            prism!(panels, start, stop, other, 1.0, a, u)
        end
    end
    return ParallelPlan(panels, h, factor, false)
end

function parallel_pair(plan, p; n = 24)
    p in (0, 1, 2) || throw(ArgumentError("p = 0,1,2 required"))
    rule = plan.h isa BigFloat ? SkewRadial._gauss_big(n) : gauss(n)
    return parallel_pair(plan, p, rule)
end

function parallel_pair(plan, p, rule)
    nodes, weights = rule
    λ = sqrt(oftype(plan.h, 2p + 1))
    s = correction = zero(plan.h)
    for panel in plan.panels
        (; x, y, dx, dy, c, q, lo, hi) = panel
        value = zero(plan.h)
        for i in eachindex(nodes)
            t = lo + (hi - lo) * nodes[i]
            r = λ * hypot(x + t * dx, y + t * dy)
            if plan.self
                v = moments(r)
                m1, m2, m3 = ntuple(3) do j
                    return v[j + 1] + (p >= 1 ? r * v[j + 2] : 0.0) +
                        (p == 2 ? (r^2 / 3) * v[j + 3] : 0.0)
                end
                f = m1 - 2m2 + m3
            else
                j0, j2 = radial_moments(r, λ * plan.h, p)
                f = evalpoly(t, c) * j0 + evalpoly(t, q) * j2
            end
            value += weights[i] * f
        end
        u = (hi - lo) * value - correction
        newtotal = s + u
        correction = (newtotal - s) - u
        s = newtotal
    end
    return plan.factor * s
end

function radial_segment_triangle(edge, T, ell, p; n = 24, high = false)
    a, b = edge
    e = ell isa Real ? fill(Float64(ell), 3) : collect(ell)
    all(x -> isfinite(x) && x > 0, e) || throw(ArgumentError("invalid ell"))
    if high
        a, b = BigFloat.(a), BigFloat.(b)
        e = BigFloat.(e)
    end
    face = map(x -> (x - a) ./ e, T)
    N = normal(face)
    d = (b - a) ./ e
    norm(N) * norm(d) == 0 && return 0.0
    h = dot(face[1], normalize(N))
    abs(dot(d, normalize(N))) <= 1.0e-12 * norm(d) || throw(ArgumentError("edge must be parallel to plane"))
    Q = basis(face, N)
    panels = Panel{eltype(N)}[]
    Y = map(x -> Q' * x, face)
    v = Q' * d
    if !high && any(nearly_aligned(v, Y[i] - Y[mod1(i + 1, 3)]) for i in 1:3)
        return radial_segment_triangle(edge, T, ell, p; n, high = true)
    end
    prism!(panels, zero(v), v, Y, one(h), one(h), zero(v))
    plan = ParallelPlan(panels, abs(h), norm(b - a) * norm(normal(T)) / norm(N), false)
    return parallel_pair(plan, p; n = n)
end

end

module SkewRadial

using LinearAlgebra

import ...RadialFacets: _gauss

# One straight subedge in scaled lag space, relative to the orthogonal
# projection of the origin onto its plane and onto its supporting line.
struct Panel{T}
    h::T
    off::T
    z::T
    width::T
    c::T
    b::T
end

struct SkewPlan{T}
    panels::Vector{Panel{T}}
    factor::T
    rankratio::Float64
    minflux::T
end

# The four reference coordinates are the last two barycentric weights on
# each triangle. Facet i omits vertex i (or i-3 on the right triangle).
const NORMALS = Float64[1 -1 0 0 0 0; 1 0 -1 0 0 0; 0 0 0 1 -1 0; 0 0 0 1 0 -1]

function _ridge(i, j)
    if j <= 3
        k = 6 - i - j
        return [(k, 1), (k, 2), (k, 3)]
    elseif i > 3
        k = 12 - i - j
        return [(1, k), (2, k), (3, k)]
    end
    u, v = filter(!=(i), 1:3)
    s, t = filter(!=(j - 3), 1:3)
    return [(u, s), (v, s), (v, t), (u, t)]
end

function _add_edge!(panels, h, x, y, m, C, B, split)
    len = norm(y - x)
    unit = (y - x) / len
    z = dot(unit, x)
    det = dot(cross(x, unit), m)
    iszero(det) && return
    offset = abs(det)
    function add!(start, width)
        push!(panels, Panel(h, offset, start, width, det * width * C, det * width * B))
        return
    end
    if split && 0.0 < -z < len
        add!(z, -z)
        add!(zero(z), len + z)
    else
        add!(z, len)
    end
    return
end

"""
    prepare_skew(left,right,ell; split=true, high_precision=false)

Prepare a geometry-only plan for two nonparallel flat triangles in 3D.
The triangles are 3-tuples of vectors. Lengthscales can be scalar or vector.
When split=true, an edge is split at an interior closest approach to zero.
"""
function prepare_skew(left, right, ell; split = true, high_precision = false)
    return _prepare(left, right, ell, split, high_precision ? BigFloat : Float64)
end

function _prepare(left, right, ell, split, ::Type{T}) where {T}
    length(left) == length(right) == 3 || throw(DimensionMismatch())
    e = ell isa Real ? fill(T(ell), 3) : collect(T, ell)
    length(e) == 3 && all(x -> isfinite(x) && x > 0, e) || throw(ArgumentError("lengthscale"))
    a, b, c = map(x -> collect(T, x), left)
    d, f, g = map(x -> collect(T, x), right)
    all(x -> length(x) == 3 && all(isfinite, x), (a, b, c, d, f, g)) || throw(ArgumentError("vertices"))
    J = norm(cross(b - a, c - a)) * norm(cross(f - d, g - d))
    J > 0 || throw(ArgumentError("degenerate triangle"))
    base = (a - d) ./ e
    L = hcat((b - a) ./ e, (c - a) ./ e, (d - f) ./ e, (d - g) ./ e)
    sv = svd(Float64.(L); full = true)
    ratio = sv.S[3] / sv.S[1]
    ratio > 128eps() || throw(ArgumentError("rank deficient; use parallel reduction"))
    if T == Float64
        n = sv.V[:, 4]
        product = prod(sv.S)
        beta = -(sv.U * Diagonal(inv.(sv.S)) * sv.V[:, 1:3]') * NORMALS
    else
        # Julia stdlib has no generic BigFloat SVD. Recover the null vector
        # and product of singular values from the signed 3-by-3 minors.
        cofactors = [(-1)^i * det(L[:, filter(!=(i), 1:4)]) for i in 1:4]
        product = norm(cofactors)
        n = cofactors / product
        beta = -(L * L' \ (L * T.(NORMALS)))
    end
    # The field n*dot(n,t-center)*k(base+L*t) has divergence k because L*n=0.
    # Integrating on each of the six facets leaves an affine weight. Each
    # prism Jacobian cancels the normal flux up to its sign and prod(sv.S).
    # Orthogonal projection to the lag coordinates. Since L*n=0, on
    # facet i we have n·(t-center)=const[i]+dot(beta[:,i],base+L*t).
    phi = T.(NORMALS)' * n
    active = abs.(phi) .> 128eps(T)
    offset = zeros(T, 6)
    for i in 1:6
        if active[i]
            beta[:, i] ./= phi[i]
            offset[i] = (i in (1, 4) ? 1 / phi[i] : 0.0) - sum(n) / 3 - dot(beta[:, i], base)
        end
    end
    xyz = [(x - y) ./ e for x in (a, b, c), y in (d, f, g)]
    panels = Panel{T}[]
    # A ridge belongs to two prisms. Merge both signed fluxes before
    # integrating, yielding just 6 triangles and 9 parallelograms.
    # For A_j(r) = ∫₀ʳ t^j k(t) dt use the prism field
    # z*offset*A₂(r)/r³ + beta*A₁(r), r=|z|. On each plane its normal
    # component is a sum of two radial functions with constant weights.
    for i in 1:5, j in (i + 1):6
        active[i] || active[j] || continue
        ids = _ridge(i, j)
        q = [xyz[id...] for id in ids]
        m = normalize(cross(q[2] - q[1], q[3] - q[1]))
        all(isfinite, m) || error("degenerate projected ridge")
        h = dot(m, q[1])
        C, B = zero(T), zero(T)
        for (prism, excluded) in ((i, j), (j, i))
            active[prism] || continue
            u, v = first(ids)
            other = excluded <= 3 ? xyz[excluded, v] : xyz[u, excluded - 3]
            # The extra vertex lies in the prism and points inward.
            orient = -sign(dot(m, other - q[1]))
            weight = orient * sign(phi[prism])
            C += weight * h * offset[prism]
            B += weight * dot(m, beta[:, prism])
        end
        for k in eachindex(q)
            _add_edge!(panels, abs(h), q[k], q[mod1(k + 1, length(q))], m, C, B, split)
        end
    end
    return SkewPlan(panels, J / product, ratio, minimum(abs, phi[active]))
end

# Q_j(x)=integral_0^1 u^j exp(-x*u) du. Taylor near zero, incomplete
# gamma recurrence away from zero. The first six moments suffice.
function _Q(x)
    if x < (x isa Float64 ? 1.25 : 0.001)
        v = one(x)
        a, b, c, d, e, f = v, v / 2, v / 3, v / 4, v / 5, v / 6
        for i in 1:(x isa Float64 ? 24 : precision(x))
            v *= -x / i
            a += v / (i + 1)
            b += v / (i + 2)
            c += v / (i + 3)
            d += v / (i + 4)
            e += v / (i + 5)
            f += v / (i + 6)
            abs(v) < eps(typeof(x)) / 32 && break
        end
        return a, b, c, d, e, f
    end
    w = exp(-x)
    a = (1 - w) / x
    b = (a - w) / x
    c = (2b - w) / x
    d = (3c - w) / x
    e = (4d - w) / x
    return a, b, c, d, e, (5 * e - w) / x
end

# Q_j - Q_{j+1} directly. The Taylor coefficients have closed form.
# At x=1.25, the first omitted term for j=0 is below 8e-20.
const DELTA_COEFF = ntuple(5) do i
    ntuple(20) do k
        (-1.0)^(k - 1) / (Float64(factorial(k - 1)) * (i + k - 1) * (i + k))
    end
end

function _dQ(x)
    if x isa Float64 && x < 1.25
        return (
            evalpoly(x, DELTA_COEFF[1]), evalpoly(x, DELTA_COEFF[2]),
            evalpoly(x, DELTA_COEFF[3]), evalpoly(x, DELTA_COEFF[4]),
            evalpoly(x, DELTA_COEFF[5]),
        )
    end
    q0, q1, q2, q3, q4, q5 = _Q(x)
    return q0 - q1, q1 - q2, q2 - q3, q3 - q4, q4 - q5
end

# Radial primitives for the plane, parameterized by scaled radius H
# of the plane and kernel k(r)=exp(-r)*(1+a*r+b*r^2).
struct Layer{T}
    H::T
    A1::T
    A2overH::T
    c0::T
    c1::T
    c2::T
    c3::T
end

function _layer(H, a, b)
    _, q1, q2, q3, q4, _ = _Q(H)
    A1 = H^2 * (q1 + a * H * q2 + b * H^2 * q3)
    A2overH = H^2 * (q2 + a * H * q3 + b * H^2 * q4)
    w = exp(-H)
    return Layer(
        H, A1, A2overH, w * H * (1 + a * H + b * H^2),
        w * (1 + 2a * H + 3b * H^2), w * (a + 3b * H), w * b
    )
end

# The two planar factors are integrals of r*A₂(r)/r³ and r*A₁(r) from
# H to R, divided by rho². Shift the integration variable by H and use
# d = rho²/(R+H) to avoid subtracting nearly equal antiderivatives.
function _primitive(rho, layer)
    (; H, A1, A2overH, c0, c1, c2, c3) = layer
    R = hypot(H, rho)
    R == 0 && return one(R) / 6, zero(R)
    S = R + H
    d = rho * (rho / S)
    m0, m1, m2, m3, m4 = _dQ(d)
    u = evalpoly(d, (c0 * m0, c1 * m1, c2 * m2, c3 * m3))
    v = evalpoly(d, (c0 * m1, c1 * m2, c2 * m3, c3 * m4))
    return (A2overH + d * u) / (R * S), (A1 + d * (u + (d / S) * v)) / 2
end

const DEFAULT_RULE = _gauss(24)

function _gauss_big(n)
    n >= 1 || throw(ArgumentError("positive order required"))
    x, w = zeros(BigFloat, n), zeros(BigFloat, n)
    for i in 1:((n + 1) ÷ 2)
        z = cospi(big(4i - 1) / (4n + 2))
        for iter in 1:30
            a, b = one(z), z
            for j in 2:n
                a, b = b, ((2j - 1) * z * b - (j - 1) * a) / j
            end
            dp = n * (a - z * b) / (1 - z^2)
            if abs(b / dp) < 16eps(BigFloat)
                x[i], x[n + 1 - i] = (1 - z) / 2, (1 + z) / 2
                w[i] = w[n + 1 - i] = 1 / ((1 - z^2) * dp^2)
                break
            end
            iter == 30 && error("Gauss node convergence failure")
            z -= b / dp
        end
    end
    return x, w
end

"""
    skew_pair(plan,p; n=24)

Unnormalized covariance in physical area units for two nonparallel
triangles, for Matérn smoothness p+1/2, p=0,1,2. Uses n Gauss nodes per
panel. Other orders may reuse a rule via skew_pair(plan,p,rule).
"""
function skew_pair(plan, p; n = 24)
    return skew_pair(plan, p, n == 24 ? DEFAULT_RULE : _gauss(n))
end

function skew_pair(plan::SkewPlan{BigFloat}, p; n = 24)
    return skew_pair(plan, p, _gauss_big(n))
end

function skew_pair(plan::SkewPlan{T}, p, rule) where {T}
    p in (0, 1, 2) || throw(ArgumentError("p=0,1,2 supported"))
    alpha = sqrt(T(2p + 1))
    a, b = p > 0 ? one(T) : zero(T), p == 2 ? one(T) / 3 : zero(T)
    x, w = rule
    total, comp = zero(T), zero(T)
    prev = -one(T)
    layer = _layer(zero(T), a, b)
    for panel in plan.panels
        if panel.h != prev
            layer = _layer(alpha * panel.h, a, b)
            prev = panel.h
        end
        bscale = panel.b / (2p + 1)
        s = zero(T)
        @inbounds for k in eachindex(x, w)
            z = muladd(x[k], panel.width, panel.z)
            rho = alpha * hypot(z, panel.off)
            F, G = _primitive(rho, layer)
            s += w[k] * muladd(panel.c, F, bscale * G)
        end
        step = s - comp
        value = total + step
        comp = (value - total) - step
        total = value
    end
    return plan.factor * total
end

end

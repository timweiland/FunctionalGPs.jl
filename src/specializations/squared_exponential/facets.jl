module SmoothFacets

    using Distances: Euclidean
    using KernelFunctions: SqExponentialKernel, RationalQuadraticKernel, TransformedKernel,
        ScaleTransform, ARDTransform
    using LinearAlgebra
    using SpecialFunctions: erf, erfc

    const BaseKernel = Union{SqExponentialKernel, RationalQuadraticKernel}
    const Supported = Union{BaseKernel, TransformedKernel{<:BaseKernel, <:Union{ScaleTransform, ARDTransform}}}

    # Scale *differences* for the kernel, retaining physical length and area outside.
    function geometry(k, points, atol)
        isfinite(atol) && atol > 0 || throw(ArgumentError("expected finite positive atol"))
        base = k isa TransformedKernel ? k.kernel : k
        # Inspect the original metric. KernelFunctions.metric may return SqEuclidean
        # as an optimization for Euclidean and custom squared distances differ.
        base.metric isa Euclidean || throw(ArgumentError("Euclidean metric required"))
        if base isa RationalQuadraticKernel && only(base.α) != 2
            throw(ArgumentError("RationalQuadraticKernel requires α = 2"))
        end
        dim = length(first(points))
        dim > 0 && all(x -> x isa AbstractVector && length(x) == dim, points) ||
            throw(DimensionMismatch("vertices must have the same positive dimension"))
        all(x -> all(isfinite, x), points) || throw(ArgumentError("nonfinite coordinate"))
        scales = if k isa BaseKernel
            1.0
        elseif k.transform isa ScaleTransform
            only(k.transform.s)
        else
            length(k.transform.v) == dim || throw(DimensionMismatch("ARD scale dimension"))
            k.transform.v
        end
        all(x -> isfinite(x) && x > 0, scales) ||
            throw(ArgumentError("positive finite kernel scales required"))
        # Use at least Float64 precision for endpoint differences.
        vertices = map(x -> collect(1.0 .* x), points)
        return base, scales, vertices
    end

    # Re-evaluate ill-conditioned differences with guard digits.
    function retry(f, args...)
        T = promote_type(map(eltype, args)...)
        return convert(T, f(map(x -> x .* big"1.0", args)...; guarded = true))
    end

    # For thin triangles compute the area before rounding the two long,
    # nearly parallel edge differences to working precision.
    function jacobian(a, b, c; guarded = false)
        u, v = b - a, c - a
        l = norm(u)
        iszero(l) && return zero(l)
        e = u / l
        h = norm(v - dot(e, v) * e)
        !guarded && h < 1.0e-5 * norm(v) && return retry(jacobian, a, b, c)
        h <= 8eps(Float64) * norm(v) && return zero(h)
        return l * h
    end

    function gaussian_mass(x, y)
        a, b = x / sqrt(2), y / sqrt(2)
        if x > 0
            diff = erfc(a) - erfc(b)
        elseif y < 0
            diff = erfc(-b) - erfc(-a)
        else
            diff = erf(b) - erf(a)
        end
        return sqrt(π / 2) * diff
    end

    # Mean Gaussian density over [x,x+m]. Expand at the midpoint for short intervals.
    function gaussian_mean(x, m)
        y = x + m / 2
        if m * max(1, abs(y)) < 1.0e-4
            return exp(-y^2 / 2) * (1 + m^2 * (y^2 - 1) / 24)
        end
        return gaussian_mass(x, x + m) / m
    end

    function line(::SqExponentialKernel, z, u)
        m = norm(u)
        e = u / m
        x = dot(e, z)
        return exp(-sum(abs2, z - x * e) / 2) * gaussian_mean(x, m)
    end

    # Difference of arctangents with a positive angular increment.
    angle(x, m, p) = atan(2sqrt(p) * m, 4p + x * (x + m))

    function rq_line(z, u; guarded = false)
        m = norm(u)
        e = u / m
        x = dot(e, z)
        p = 1 + sum(abs2, z - x * e) / 4
        y = x + m
        a = angle(x, m, p) / (m * p * sqrt(p))
        b = (p - x * y / 4) / (2p * (p + x^2 / 4) * (p + y^2 / 4))
        !guarded && a + b < 1.0e-4 * a && return retry(rq_line, z, u)
        return a + b
    end

    line(::RationalQuadraticKernel, z, u) = rq_line(z, u)

    # On parallel segments the lag reduces to a single scalar projection plus a
    # constant perpendicular offset. Difference a second primitive at four corners.
    function parallel(k, z, u, v; guarded = false)
        m = norm(u)
        e = u / m
        x, l = dot(e, z), dot(e, v)
        h2 = sum(abs2, z - x * e)
        p = 1 + h2 / 4
        # Remove an affine term before differencing in either Gaussian tail.
        side = x + min(l, 0) >= 0 ? 1 : (x + m + max(l, 0) <= 0 ? -1 : 0)
        function F(t)
            if k isa RationalQuadraticKernel
                return t * atan(t / (2sqrt(p))) / (p * sqrt(p))
            end
            a = t / sqrt(oftype(t, 2))
            shift = side == 0 ? erf(a) : -side * erfc(side * a)
            return t * sqrt(oftype(t, π) / 2) * shift + exp(-t^2 / 2)
        end
        terms = (F(x + m + l), -F(x + m), -F(x + l), F(x))
        s = sum(terms)
        if !guarded && abs(s) < 1.0e-5 * sum(abs, terms)
            return retry((args...; guarded) -> parallel(k, args...; guarded), z, u, v)
        end
        factor = k isa SqExponentialKernel ? exp(-h2 / 2) : one(p)
        return factor * s / (m * l)
    end

    # Exact edge mean of D^-1 for D(t) = 1 + |z+t*u|²/4.
    function edge(z, u)
        m = norm(u)
        e = u / m
        x = dot(e, z)
        p = 1 + sum(abs2, z - x * e) / 4
        return 2angle(x, m, p) / (m * sqrt(p))
    end

    # Parameter domain is either the unit square or the unit right triangle.
    # Write D(s,t) = 1 + |z + s*u + t*v|²/4. Let y₀=(s₀,t₀) minimize D in R².
    # Then div((y-y₀)/(2D(y₀) D(y))) = D(y)^(-2). Each edge contributes
    # an arctangent times its signed distance factor in parameter coordinates.
    function plane(k::RationalQuadraticKernel, z, u, v, triangle, atol; guarded = false)
        m = norm(u)
        e = u / m
        l = dot(e, v)
        w = v - l * e
        n = norm(w)
        if !triangle && n <= 8eps(Float64) * norm(v)
            return parallel(k, z, u, v)
        end
        again = (args...; guarded) -> plane(k, args..., triangle, atol; guarded)
        !guarded && n < 1.0e-4 * norm(v) && return retry(again, z, u, v)
        f = w / n
        a, b = dot(e, z), dot(f, z)
        t = -b / n
        s = -(a + l * t) / m
        p = 1 + sum(abs2, z - a * e - b * f) / 4
        terms = if triangle
            (s * edge(z, v), t * edge(z, u), (1 - s - t) * edge(z + u, v - u))
        else
            (s * edge(z, v), (1 - s) * edge(z + u, v), t * edge(z, u), (1 - t) * edge(z + v, u))
        end
        result = sum(terms)
        !guarded && result <= 1.0e-5 * sum(abs, terms) && return retry(again, z, u, v)
        return result / (2p)
    end

    # Conditional Gaussian integration leaves one smooth integral. Split at
    # projected endpoints and closest approach before testing panel convergence.
    function gauss(n)
        j = 1:(n - 1)
        F = eigen(SymTridiagonal(zeros(n), j ./ sqrt.(4 .* j .^ 2 .- 1)))
        return F.values, 2 .* F.vectors[1, :] .^ 2
    end

    const GL12 = gauss(12)
    const GL24 = gauss(24)

    function panel(f, a, b, rule)
        nodes, weights = rule
        h = (b - a) / 2
        return h * sum(weights[i] * f(a + h * (1 + nodes[i])) for i in eachindex(nodes))
    end

    function adaptive(f, a, b, atol, depth = 0)
        lo, hi = panel(f, a, b, GL12), panel(f, a, b, GL24)
        abs(hi - lo) <= atol * (b - a) + 64eps(Float64) * abs(hi) && return hi
        depth < 16 || error("Gaussian facet quadrature did not converge")
        c = (a + b) / 2
        return adaptive(f, a, c, atol, depth + 1) + adaptive(f, c, b, atol, depth + 1)
    end

    function transitions!(cuts, x, slope)
        iszero(slope) && return
        for target in (-10, 0, 10)
            t = (target - x) / slope
            0 < t < 1 && push!(cuts, t)
        end
        return
    end

    function plane(k::SqExponentialKernel, z, u, v, triangle, atol)
        m = norm(u)
        e = u / m
        x, l = dot(e, z), dot(e, v)
        w, h = z - x * e, v - l * e
        n = norm(h)
        !triangle && n <= 8eps(Float64) * norm(v) && return parallel(k, z, u, v)
        cuts = [zero(x + l), one(x + l)]
        transitions!(cuts, x, l)
        transitions!(cuts, x + m, triangle ? l - m : l)
        !iszero(n) && transitions!(cuts, dot(w, h) / n, n)
        sort!(unique!(cuts))
        function integrand(t)
            width = triangle ? 1 - t : one(t)
            r2 = sum((w[i] + t * h[i])^2 for i in eachindex(h))
            return width * exp(-r2 / 2) * gaussian_mean(x + t * l, m * width)
        end
        return sum(adaptive(integrand, cuts[i], cuts[i + 1], atol) for i in 1:(length(cuts) - 1))
    end

end # module SmoothFacets

"""
    FunctionalGPs.segment_point(k, (a, b), x; atol=1e-12)

Integrate `k(y, x)` over the segment from `a` to `b` with physical arclength.
Supports Euclidean `SqExponentialKernel()` and `RationalQuadraticKernel(α=2)`,
optionally composed with a positive `ScaleTransform` or `ARDTransform`.
All vertices are coordinate vectors. The `atol` keyword is accepted for
consistency with numerical facet integrals and does not affect closed forms.

```julia
using FunctionalGPs, KernelFunctions
k = SqExponentialKernel() ∘ ARDTransform([2.0, 0.5])
FunctionalGPs.segment_point(k, ([0.,0.], [1.,1.]), [0.,1.])
```
"""
function segment_point(k::SmoothFacets.Supported, segment::Tuple{Any, Any}, x; atol = 1.0e-12)
    base, s, (a, b, c) = SmoothFacets.geometry(k, (segment..., x), atol)
    length_ab = norm(b - a)
    iszero(length_ab) && return zero(length_ab)
    return length_ab * SmoothFacets.line(base, s .* (a - c), s .* (b - a))
end

"""
    FunctionalGPs.segment_pair(k, (a, b), (c, d); atol=1e-12)

Integrate the kernel over both segments with physical arclength on each.
For the kernels supported by [`segment_point`](@ref), use a closed form for
rational quadratic (α = 2) and parallel squared exponential segments.
Other squared exponential pairs use adaptive one-dimensional quadrature.
The panel error check targets absolute accuracy `atol` in physical units,
with a roundoff floor and no relative guarantee in Gaussian tails. Check
positive definiteness separately for ill-conditioned covariance matrices.
"""
function segment_pair(k::SmoothFacets.Supported, left::Tuple{Any, Any}, right::Tuple{Any, Any}; atol = 1.0e-12)
    base, s, (a, b, c, d) = SmoothFacets.geometry(k, (left..., right...), atol)
    area = norm(b - a) * norm(d - c)
    iszero(area) && return zero(area)
    return area * SmoothFacets.plane(base, s .* (a - c), s .* (b - a), s .* (c - d), false, atol / area)
end

"""
    FunctionalGPs.triangle_point(k, (a, b, c), x; atol=1e-12)

Integrate `k(y,x)` over the flat triangle with physical area, including
triangles embedded in higher dimensions. For the kernels supported by
[`segment_point`](@ref), use a closed form for rational quadratic (α = 2)
and adaptive one-dimensional quadrature for squared exponential.
Numerically collinear vertices give zero area. The numerical tolerance
convention matches `segment_pair`.
"""
function triangle_point(k::SmoothFacets.Supported, triangle::Tuple{Any, Any, Any}, x; atol = 1.0e-12)
    base, s, (a, b, c, y) = SmoothFacets.geometry(k, (triangle..., x), atol)
    area_scale = SmoothFacets.jacobian(a, b, c)
    iszero(area_scale) && return zero(area_scale)
    return area_scale * SmoothFacets.plane(base, s .* (a - y), s .* (b - a), s .* (c - a), true, atol / area_scale)
end

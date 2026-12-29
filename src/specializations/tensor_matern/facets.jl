module TensorMaternFacets

    using LinearAlgebra
    using Polynomials: coeffs
    using ..FunctionalGPs: HalfIntegerMaternKernel, NativeAnalyticMaternKernel, _analytic_matern_1d

    using ..FunctionalGPs: DerivativeKernel1D, HalfIntegerMaternDerivativeEvenKernel, HalfIntegerMaternDerivativeOddKernel

    include("simplex.jl")
    include("triangles.jl")

    function geometry(k, a, b, x, y, weights; triangle = false)
        factors = map(factor, k.kernels)
        n = length(factors)
        n > 0 && length(a) == length(b) == length(x) == length(y) == n ||
            throw(DimensionMismatch("expected one coordinate per kernel factor"))
        any(isempty, weights) && throw(ArgumentError("empty polynomial"))
        T = promote_type(Float64, eltype(a), eltype(b), eltype(x), eltype(y))
        u = T.(a) .- T.(x)
        v = T.(b) .- T.(a)
        w = triangle ? T.(y) .- T.(a) : T.(x) .- T.(y)
        all(isfinite, u) && all(isfinite, v) && all(isfinite, w) ||
            throw(ArgumentError("expected finite coordinates"))
        R = promote_type(T, map(f -> typeof(f.scale), factors)..., map(eltype, weights)...)
        return (; factors, u, v, w, R)
    end

    function point(k, a, b, x, weight)
        (; factors, u, v, R) = geometry(k, a, b, x, x, (weight,))
        len = norm(v)
        iszero(len) && return zero(R)
        cuts = [zero(len), one(len)]
        for j in eachindex(u)
            iszero(v[j]) && continue
            t = -u[j] / v[j]
            0 < t < 1 && push!(cuts, t)
        end
        sort!(cuts)
        value = zero(R)
        work = workspace(factors, (weight,), R, Val(1))
        for i in 1:(length(cuts) - 1)
            lo, hi = cuts[i], cuts[i + 1]
            hi > lo || continue
            lag(j) = u[j] .+ (lo, hi) .* v[j]
            value += (hi - lo) * simplex(work, factors, lag, (((lo, hi), weight),))
        end
        return len * value
    end

    offset(u, v, w, x) = u + v * x[1] + w * x[2]

    # Clip a convex polygon by the two half-planes of an affine coordinate lag.
    function split_polygon(poly, u, v, w)
        neg, pos = similar(poly, 0), similar(poly, 0)
        x = last(poly)
        f = offset(u, v, w, x)
        for y in poly
            g = offset(u, v, w, y)
            if f < 0 < g || f > 0 > g
                t = f / (f - g)
                z = x .+ t .* (y .- x)
                push!(neg, z)
                push!(pos, z)
            end
            g <= 0 && push!(neg, y)
            g >= 0 && push!(pos, y)
            x, f = y, g
        end
        return neg, pos
    end

    function partition(u, v, w, triangle)
        a, b = zero(eltype(u)), one(eltype(u))
        parts = triangle ? [[(a, a), (b, a), (a, b)]] : [[(a, a), (b, a), (b, b), (a, b)]]
        for j in eachindex(u)
            for i in eachindex(parts)
                poly = parts[i]
                low, high = extrema(x -> offset(u[j], v[j], w[j], x), poly)
                low < 0 < high || continue
                parts[i], second = split_polygon(poly, u[j], v[j], w[j])
                push!(parts, second)
            end
        end
        return parts
    end

    function polygon(k, a, b, x, y, w1, w2; triangle = false)
        (; factors, u, v, w, R) = geometry(k, a, b, x, y, (w1, w2); triangle)
        # Exterior product avoids cancellation in the Gram determinant.
        if triangle
            area2 = zero(R)
            for i in eachindex(w), j in 1:(i - 1)
                area2 += (v[i] * w[j] - v[j] * w[i])^2
            end
            jac = sqrt(area2)
        else
            jac = norm(v) * norm(w)
        end
        iszero(jac) && return zero(R)
        value = zero(R)
        work = workspace(factors, (w1, w2), R, Val(2))
        for poly in partition(u, v, w, triangle)
            a0 = first(poly)
            for i in 2:(length(poly) - 1)
                r, s = poly[i], poly[i + 1]
                det = abs((r[1] - a0[1]) * (s[2] - a0[2]) - (r[2] - a0[2]) * (s[1] - a0[1]))
                det > 0 || continue
                vertices = (a0, r, s)
                lag(j) = map(z -> offset(u[j], v[j], w[j], z), vertices)
                weights = ((map(first, vertices), w1), (map(last, vertices), w2))
                value += det * simplex(work, factors, lag, weights)
            end
        end
        return jac * value
    end

end # module

"""
    FunctionalGPs.segment_point(k::KernelTensorProduct, (a,b), x; weight=(1,))

Covariance of a line integral along a straight segment with a value at x.
Use one scalar half-integer Matérn factor per coordinate. The integral uses
physical arclength. The weight coefficients are in ascending powers of t
for the point a+t(b-a), 0 ≤ t ≤ 1.

```julia
k = HalfIntegerMaternKernel(1,0.3) ⊗ HalfIntegerMaternKernel(2,0.5)
edge = ([0.,0.], [1.,1.])
FunctionalGPs.segment_point(k,edge,[0.3,0.7]; weight=(1.,-1.))
```
"""
function segment_point(k::KernelTensorProduct, edge::Tuple{Any, Any}, x; weight = (1,))
    return TensorMaternFacets.point(k, edge..., x, weight)
end

"""
    FunctionalGPs.segment_pair(k::KernelTensorProduct, (a,b), (c,d);
                               weight=(1,), other_weight=(1,))

Covariance of two straight segment integrals for a product of scalar
half-integer Matérn kernels. Each polynomial weight uses the corresponding
normalized segment parameter as in [`segment_point`](@ref). Unweighted integrals
are invariant to endpoint reversal. A zero-length segment contributes zero.

The algorithm splits the parameter square at coordinate coincidences and
integrates the resulting exponential polynomials on triangles. It is intended
for low polynomial degrees. Very short lengthscales and nearly degenerate
geometry may require higher precision.
"""
function segment_pair(
        k::KernelTensorProduct, left::Tuple{Any, Any}, right::Tuple{Any, Any};
        weight = (1,), other_weight = (1,)
    )
    return TensorMaternFacets.polygon(k, left..., right..., weight, other_weight)
end

"""
    FunctionalGPs.triangle_point(k::KernelTensorProduct, (a,b,c), x;
                                 weight=(1,), other_weight=(1,))

Covariance of a flat triangle integral with a point under a product of scalar
half-integer Matérn kernels. Physical area measure is multiplied by the product
of two polynomials in s and t at a+s(b-a)+t(c-a), with coefficients in ascending
powers. Sum such covariances for a nonseparable polynomial weight.
"""
function triangle_point(
        k::KernelTensorProduct, face::Tuple{Any, Any, Any}, x;
        weight = (1,), other_weight = (1,)
    )
    a, b, c = face
    return TensorMaternFacets.polygon(k, a, b, x, c, weight, other_weight; triangle = true)
end

"""
    FunctionalGPs.prepare_triangle_pair(k::KernelTensorProduct, left, right)

Cache the geometric partition of two flat triangles, each a tuple of three
vertices in three dimensions. The plan uses Float64 coordinates and may be
reused with other tensor Matérn orders, lengthscales and partial derivatives
on the same pair of triangles. Rebuild the plan when either triangle moves.
"""
function prepare_triangle_pair(k::KernelTensorProduct, left::Tuple{Any, Any, Any}, right::Tuple{Any, Any, Any})
    length(k.kernels) == 3 || throw(DimensionMismatch("expected three kernel factors"))
    foreach(TensorMaternFacets.factor, k.kernels)
    return TensorMaternFacets.prepare(left, right)
end

"""
    FunctionalGPs.triangle_pair(k::KernelTensorProduct, left, right)
    FunctionalGPs.triangle_pair(k::KernelTensorProduct, plan)

Covariance of two integrals with respect to physical area on flat triangles
in three dimensions. Use a scalar half-integer Matérn on each coordinate.
The integration uses a divergence identity in parameter space followed by
exact formulas for exponential polynomials on tetrahedra. The signed sum
can lose accuracy for nearly degenerate faces or very short lengthscales.
Degenerate triangles have zero measure.

```julia
using FunctionalGPs, KernelFunctions
a = ([0.,0.,0.], [1.,0.,0.], [0.,1.,0.])
b = ([0.,0.,0.], [1.,0.,0.], [0.,0.,1.])
k = KernelTensorProduct([HalfIntegerMaternKernel(1,0.3) for _ in 1:3])
plan = FunctionalGPs.prepare_triangle_pair(k,a,b)
FunctionalGPs.triangle_pair(k,plan)
dz = PartialDerivative((0,0,1))
FunctionalGPs.triangle_pair(dz(k;arg=1),plan)
```
"""
function triangle_pair(k::KernelTensorProduct, left::Tuple{Any, Any, Any}, right::Tuple{Any, Any, Any})
    return TensorMaternFacets.pair(k, TensorMaternFacets.prepare(left, right))
end
function triangle_pair(k::KernelTensorProduct, plan::TensorMaternFacets.TrianglePairPlan)
    return TensorMaternFacets.pair(k, plan)
end

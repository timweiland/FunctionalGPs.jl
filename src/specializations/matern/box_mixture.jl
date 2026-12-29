using SpecialFunctions: erfc

"""
    FunctionalGPs.MaternBoxMixture(k::HalfIntegerMaternKernel; terms=129)

Approximate a radial Matérn 3/2 or 5/2 kernel by a positive mixture of
squared exponentials. Use this same kernel for both point observations
and axis-aligned box integrals. A mixture term separates by coordinate,
so each box–box entry takes O(terms × dimension) work.

The finite mixture changes the prior. It is infinitely differentiable at
the origin even though the original Matérn kernel has finite smoothness.
The approximation uses a fixed log-scale range and no error certificate.
Check convergence in `terms` against the accuracy required by your application.
The calculations use Float64 and do not support automatic differentiation.

```julia
k = HalfIntegerMaternKernel(1, [0.4,0.6])
mix = FunctionalGPs.MaternBoxMixture(k)
cells = IntegralFunctional(BoxDomain((0.,1.), (0.,0.5)))
points = EvaluationFunctional([[0.2,0.4], [1.,0.5]])
Kcc = cells(cells(mix))
Kcp = cells(points(mix))
Kpp = points(points(mix))
```
"""
struct MaternBoxMixture{D} <: KernelFunctions.Kernel
    inverse_lengths::NTuple{D, Float64}
    scales::Vector{Float64}
    weights::Vector{Float64}

    function MaternBoxMixture(k::HalfIntegerMaternKernel{P, D}; terms::Integer = 129) where {P, D}
        P in (1, 2) || throw(ArgumentError("expected a Matérn 3/2 or 5/2 kernel"))
        terms >= 2 || throw(ArgumentError("at least two mixture terms are required"))
        D > 0 || throw(ArgumentError("expected a positive dimension"))
        inverse_lengths = ntuple(D) do i
            ell = _mixture_coordinate(k.lengthscales[i])
            scale = sqrt(2P + 1) / ell
            isfinite(scale) && scale > 0 || throw(ArgumentError("invalid lengthscale"))
            return scale
        end

        # For r² = sum((x-y)² * inverse_lengths²), the Matérn is
        # E[exp(-r²/(4T))], T ~ Gamma(P+1/2,1). Integrate in z=log(T)
        # with a positive trapezoidal rule and restore unit variance.
        z = range(-28.0, 4.0; length = terms)
        weights = exp.((P + 0.5) .* z .- exp.(z))
        weights[1] *= 0.5
        weights[end] *= 0.5
        weights ./= sum(weights)
        return new{D}(inverse_lengths, 0.5 .* exp.(-0.5 .* z), weights)
    end
end

function _mixture_coordinate(x)
    x isa Union{Integer, Float16, Float32, Float64} && isfinite(Float64(x)) ||
        throw(ArgumentError("expected finite machine-real inputs"))
    return Float64(x)
end

function (k::MaternBoxMixture{D})(x, y) where {D}
    length(x) == length(y) == D || throw(DimensionMismatch("expected $D coordinates"))
    radius2 = 0.0
    for i in 1:D
        radius2 += ((_mixture_coordinate(x[i]) - _mixture_coordinate(y[i])) * k.inverse_lengths[i])^2
    end
    return sum(w * exp(-s^2 * radius2) for (w, s) in zip(k.weights, k.scales))
end

# G_j = ∫₀¹ t^j exp(-(a+b*t)^2) dt for j=0,1. Evaluate on one tail with
# erfc. For tiny intervals a power series avoids cancellation in both moments.
function _mixture_moments(a, b)
    if a > 28 || a + b < -28
        return 0.0, 0.0
    elseif b * (abs(a) + b) < 0.2
        u, v = 0.0, 1.0
        g, h = 1.0, 0.5
        for j in 1:24
            u, v = v, (-2a * b * v - 2b * b * u) / j
            g += v / (j + 1)
            h += v / (j + 2)
            abs(u) + abs(v) < 1.0e-18 && break
        end
        return exp(-a^2) * g, exp(-a^2) * h
    end
    c = a + b
    erfdiff = a >= 0 ? erfc(a) - erfc(c) : erfc(-c) - erfc(-a)
    g = sqrt(pi) / 2 * erfdiff / b
    h = ((exp(-a^2) - exp(-c^2)) / (2b) - a * g) / b
    return g, h
end

function _mixture_axis(bounds, point::Real, s)
    a, b = bounds
    return (b - a) * first(_mixture_moments((a - point) * s, (b - a) * s))
end

function _mixture_axis(left, right::Tuple, s)
    # Differences of two uniform interval coordinates have a trapezoidal
    # density. Split it into two linear ramps and a constant middle.
    (a, b), (c, d) = isless(right, left) ? (right, left) : (left, right)
    m, n = minmax(b - a, d - c)
    m == 0 && return 0.0
    z = (a - d) * s
    ramp1 = last(_mixture_moments(z, m * s))
    ramp2 = last(_mixture_moments((c - b) * s, m * s))
    mid = m == n ? 0.0 : first(_mixture_moments(z + m * s, (n - m) * s))
    return m * (m * (ramp1 + ramp2) + (n - m) * mid)
end

function _mixture_bounds(A, D)
    ndims(A) == D || throw(DimensionMismatch("expected a $D-dimensional box"))
    return ntuple(i -> map(_mixture_coordinate, A.bounds[i]), D)
end

function _mixture_integral(k::MaternBoxMixture{D}, left, right) where {D}
    total = 0.0
    for (w, s) in zip(k.weights, k.scales)
        factor = 1.0
        for i in 1:D
            factor *= _mixture_axis(left[i], right[i], s * k.inverse_lengths[i])
        end
        total += w * factor
    end
    return total
end

function (k::MaternBoxMixture{D})(A::BoxDomain, x) where {D}
    length(x) == D || throw(DimensionMismatch("expected $D coordinates"))
    return _mixture_integral(k, _mixture_bounds(A, D), ntuple(i -> _mixture_coordinate(x[i]), D))
end
(k::MaternBoxMixture)(x, A::BoxDomain) = k(A, x)
function (k::MaternBoxMixture{D})(A::BoxDomain, B::BoxDomain) where {D}
    return _mixture_integral(k, _mixture_bounds(A, D), _mixture_bounds(B, D))
end

function (L::VectorizedLebesgueIntegral{<:BoxDomain})(k::MaternBoxMixture; arg = 2)
    return IntegralPVCrosscov(k, L.domains, arg)
end
function (L::VectorizedLebesgueIntegral{<:BoxDomain})(pv::IntegralPVCrosscov{I, <:MaternBoxMixture}) where {I}
    return I == 2 ? kernel_integrate_integrate(pv.k, L.domains, pv.domains) :
        kernel_integrate_integrate(pv.k, pv.domains, L.domains)
end

_mixture_inputs(X) = X
_mixture_inputs(X::FactorizedGrid) = _grid_to_colvecs(X)
_mixture_inputs(X::AbstractArray{<:Interval}) = map(BoxDomain, X)
function _mixture_matrix(k, X, Y)
    u, v = _mixture_inputs(X), _mixture_inputs(Y)
    Base.require_one_based_indexing(u, v)
    return PairwiseCovariance{Float64, typeof(k), typeof(u), typeof(v)}(k, u, v)
end
kernel_integrate_integrate(k::MaternBoxMixture, A, B = A) = _mixture_matrix(k, A, B)
kernel_integrate_evaluate(k::MaternBoxMixture, A, X) = _mixture_matrix(k, A, X)
kernel_evaluate_evaluate(k::MaternBoxMixture, X, Y = X) = _mixture_matrix(k, X, Y)

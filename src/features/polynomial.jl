export PolynomialBasis

"""
    PolynomialBasis(degree::Integer; dim=1, center=0, scale=1)

All monomials of total degree at most `degree` in the coordinates
`zᵢ = (xᵢ - centerᵢ) / scaleᵢ`. The center and strictly positive scale
can each be a finite real scalar or a collection of `dim` such values.

Columns are ordered by increasing total degree, then lexicographically
decreasing exponent tuple. In one dimension this gives `1, z, …, z^degree`.
For `PolynomialBasis(2; dim=2)` the order is `1, x, y, x², xy, y²`.
Partials are with respect to the original coordinates. Analytic interval
integrals are supported in one dimension, including after differentiation.
"""
struct PolynomialBasis{D, C, S} <: AbstractBasis
    powers::Vector{NTuple{D, Int}}
    center::C
    scale::S
    orders::NTuple{D, Int}
end

function PolynomialBasis(degree::Integer; dim::Integer = 1, center = 0, scale = 1)
    degree >= 0 || throw(ArgumentError("degree must be nonnegative"))
    dim > 0 || throw(ArgumentError("dim must be positive"))
    d = Int(dim)
    c = _basis_coordinates(center, d)
    s = _basis_coordinates(scale, d)
    all(>(0), s) || throw(ArgumentError("scale must be positive"))
    powers = NTuple{d, Int}[]
    for total in 0:Int(degree)
        _monomials!(powers, (), total)
    end
    return PolynomialBasis(powers, c, s, ntuple(_ -> 0, d))
end

function _basis_coordinates(x, d)
    v = x isa Real ? ntuple(_ -> x, d) : Tuple(x)
    length(v) == d || throw(DimensionMismatch("Expected $d coordinates"))
    all(t -> t isa Real && isfinite(t), v) || throw(ArgumentError("Expected finite real coordinates"))
    return v
end

function _monomials!(powers::Vector{NTuple{D, Int}}, prefix, total) where {D}
    if length(prefix) == D - 1
        push!(powers, (prefix..., total))
    else
        for n in total:-1:0
            _monomials!(powers, (prefix..., n), total - n)
        end
    end
    return powers
end

Base.length(Φ::PolynomialBasis) = length(Φ.powers)

function (D::PartialDerivative{1})(Φ::PolynomialBasis)
    length(D.multi_idx) == length(Φ.orders) || throw(DimensionMismatch("Partial and basis dimensions differ"))
    all(>=(0), D.multi_idx) || throw(ArgumentError("Derivative orders must be nonnegative"))
    orders = Base.checked_add.(Φ.orders, Int.(D.multi_idx))
    return PolynomialBasis(Φ.powers, Φ.center, Φ.scale, orders)
end

# Falling factorial including the chain rule, computed in the coordinate
# arithmetic to avoid overflowing an intermediate integer factorial.
function _power_coefficient(z, scale, n, order)
    c = one(z)
    for i in 0:(order - 1)
        c = c * (n - i) / scale
    end
    return c
end

function _power_partial(z, scale, n, order)
    n < order && return zero(z)
    return _power_coefficient(z, scale, n, order) * z^(n - order)
end

function (Φ::PolynomialBasis{D})(x::Union{Real, AbstractVector{<:Real}}) where {D}
    length(x) == D || throw(DimensionMismatch("Expected a point of dimension $D"))
    z = ntuple(i -> (x[i] - Φ.center[i]) / Φ.scale[i], D)
    return [prod(_power_partial.(z, Φ.scale, p, Φ.orders)) for p in Φ.powers]
end

function basis_integral(Φ::PolynomialBasis{1}, I::Interval)
    c, s, m = only(Φ.center), only(Φ.scale), only(Φ.orders)
    a, b = (I.lower - c) / s, (I.upper - c) / s
    return map(Φ.powers) do (n,)
        n < m && return zero(a)
        k = n - m + 1
        # Factor b^k - a^k for close endpoints so a thin cell retains
        # its physical width even if the normalized endpoints round together.
        if signbit(a) == signbit(b)
            q = one(a)
            for i in 1:(k - 1)
                q = b * q + a^i
            end
            integral = volume(I) * q / k
        else
            integral = s * (b^k - a^k) / k
        end
        return _power_coefficient(a, s, n, m) * integral
    end
end

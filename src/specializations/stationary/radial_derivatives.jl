# A Cartesian monomial in u = z/‖z‖ times a univariate function of r = ‖z‖.
struct RadialTerm{D, F}
    powers::NTuple{D, Int}
    factor::F
end

"""
    _radial_terms(prepare, α)
    _radial_sum(terms, r, u)

Plan and evaluate the Cartesian partial with multi-index α of a profile φ(‖z‖).
For n = sum(α), `prepare(n, m, count)` returns a callable of r computing
`count * r^(2m-n) * ((1/r)d/dr)^m φ(r)`, including its finite limit at zero.
A common factor such as exp(-r) can be taken out and applied once by the caller.
Pass u = z/r off the origin and a zero tuple at the origin. Coordinate scales
and right-argument signs are external to this plan.

Each βᵢ counts pairs of derivatives hitting the same quadratic coordinate in
r²/2. All other derivatives contribute one zᵢ = r uᵢ each. Thus the number of
radial differentiations is m = n - sum(β), and 2m-n powers of r are available
to cancel singularities. The number of terms is ∏ᵢ (1 + floor(αᵢ/2)).
"""
function _radial_terms(prepare, α::NTuple{D, Int}) where {D}
    n = sum(α)
    pairs = CartesianIndices(map(a -> 0:div(a, 2), α))
    terms = vec(
        map(pairs) do β
            powers = α .- 2 .* Tuple(β)
            # αᵢ! / (2^βᵢ βᵢ! (αᵢ-2βᵢ)!), formed exactly, one pair at a time.
            count = big(1)
            for i in 1:D, j in 1:β[i]
                k = α[i] - 2 * (j - 1)
                count = div(count * k * (k - 1), 2j)
            end
            RadialTerm(powers, prepare(n, n - sum(Tuple(β)), count))
        end
    )
    # Unroll the short sums common in gradient and Hessian covariances.
    # Longer plans stay in vectors so compilation doesn't grow with order.
    return length(terms) <= 4 ? Tuple(terms) : terms
end

# Avoid dynamic integer exponentiation for common low powers.
@inline function _radial_power(t, n)
    n == 0 && return one(t)
    n == 1 && return t
    n == 2 && return t * t
    return t^n
end

@inline function _radial_sum(terms, r, u)
    if iszero(r)
        # Only the last term (maximal pairing on every axis) can be constant.
        term = last(terms)
        return all(iszero, term.powers) ? term.factor(r) : zero(r)
    end
    result = zero(r)
    for term in terms
        value = term.factor(r)
        for i in eachindex(term.powers)
            value *= _radial_power(u[i], term.powers[i])
        end
        result += value
    end
    return result
end

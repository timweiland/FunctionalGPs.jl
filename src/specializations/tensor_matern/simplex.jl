# A change of sign in one coordinate changes the polynomial and the exponent.
# After splitting there, the exponent is affine and the polynomial can be
# integrated term by term in a Bernstein basis on each simplex.

function factor(k::HalfIntegerMaternKernel{P, 1}) where {P}
    ell = only(k.lengthscales)
    isfinite(ell) && ell > 0 || throw(ArgumentError("expected a finite positive lengthscale"))
    return (; scale = sqrt(2P + 1) / ell, poly = coeffs(k.poly))
end
factor(k::NativeAnalyticMaternKernel) = factor(_analytic_matern_1d(k))
factor(k) = throw(ArgumentError("expected scalar half-integer Matérn factors, got $(typeof(k))"))

# M(r) is the exponential divided difference at the vertices z, with each
# vertex repeated r[i] times, multiplied by (sum(r)-1)!. For clustered nodes
# expand at the smallest active exponent. The complete homogeneous polynomials
# h_k have generating function prod((1 - x[i]*t)^(-r[i])). Differentiating
# it gives the recurrence below for h_k divided by the rising factorial (n)_k.
function series(z, r, low)
    n = sum(r)
    x = map((v, count) -> iszero(count) ? zero(v) : v - z[low], z, r)
    d = zero.(x)
    term = total = one(z[low])
    small = 0
    for k in 1:10000
        d = x .* (term .+ d) ./ (n + k - 1)
        term = sum(r .* d) / k
        total += term
        # Keep two extra terms for derivatives at coincident exponents.
        small = term <= eps(one(term)) * total ? small + 1 : 0
        small >= 3 && return exp(z[low]) * total
    end
    error("exponential divided difference did not converge")
end

function moment(z, r, cache)
    low = high = findfirst(>(0), r)::Int
    for i in eachindex(r)
        iszero(r[i]) && continue
        z[i] < z[low] && (low = i)
        z[i] > z[high] && (high = i)
    end
    span = z[high] - z[low]
    n = sum(r)
    span <= n && return series(z, r, low)
    haskey(cache, r) && return cache[r]
    a = Base.setindex(r, r[low] - 1, low)
    b = Base.setindex(r, r[high] - 1, high)
    result = (n - 1) * (moment(z, a, cache) - moment(z, b, cache)) / span
    cache[r] = result
    return result
end

function workspace(factors, weights, T, ::Val{D}) where {D}
    degree = sum(f -> length(f.poly) - 1, factors) + sum(w -> length(w) - 1, weights)
    b = zeros(T, ntuple(_ -> degree + 1, D))
    return (; b, source = similar(b), cache = Dict{NTuple{D + 1, Int}, T}())
end

# The first D Bernstein indices index an array. The remaining index is
# determined by the total degree. Updating in reverse preserves the inputs.
function multiply!(work, degree, q, coefficients)
    (; b, source) = work
    length(coefficients) == 1 && isone(first(coefficients)) && return degree
    D = ndims(b)
    origin = oneunit(CartesianIndex{D})
    for i in CartesianIndices(ntuple(_ -> 0:degree, D))
        sum(Tuple(i)) > degree && continue
        source[i + origin] = b[i + origin]
        b[i + origin] *= last(coefficients)
    end
    # Horner evaluation of P(q) times the original polynomial. Elevate the
    # original polynomial one degree per step by multiplying by the constant 1.
    for l in (length(coefficients) - 1):-1:1
        degree += 1
        for i in reverse(CartesianIndices(ntuple(_ -> 0:degree, D)))
            h = degree - sum(Tuple(i))
            h < 0 && continue
            idx = i + origin
            old = acc = zero(eltype(b))
            if h > 0
                old = h * source[idx]
                acc = h * b[idx] * last(q)
            end
            for j in 1:D
                i[j] == 0 && continue
                prev = idx - CartesianIndex(ntuple(k -> Int(k == j), D))
                old += i[j] * source[prev]
                acc += i[j] * b[prev] * q[j]
            end
            source[idx] = old / degree
            b[idx] = (acc + coefficients[l] * old) / degree
        end
    end
    return degree
end

# For a multi-index alpha of total degree n the integral of B_alpha times
# the exponential equals n!/(n+D)! * M(alpha+1), by the Dirichlet integral.
function integrate(work, degree, z)
    (; b, cache) = work
    D = ndims(b)
    empty!(cache)
    value = zero(eltype(b))
    for idx in CartesianIndices(b)
        h = degree + D - sum(Tuple(idx))
        h < 0 && continue
        counts = (Tuple(idx)..., h + 1)
        value += b[idx] * moment(z, counts, cache)
    end
    for i in 1:D
        value /= degree + i
    end
    return value
end

function simplex(work, factors, lag, weights)
    work.b[1] = one(eltype(work.b))
    z = ntuple(_ -> zero(eltype(work.b)), ndims(work.b) + 1)
    degree = 0
    for j in eachindex(factors)
        q = lag(j) .* factors[j].scale
        z = z .- q
        degree = multiply!(work, degree, q, factors[j].poly)
    end
    for (coords, coeffs) in weights
        degree = multiply!(work, degree, coords, coeffs)
    end
    return integrate(work, degree, z)
end

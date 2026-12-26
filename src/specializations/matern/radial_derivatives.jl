# Let B_q = (2q-1)!! P_q be the reverse Bessel polynomial, B_0 = 1.
# Its coefficients satisfy B′_q - B_q = -r B_{q-1}. Thus for D = (1/r)d/dr,
# D^m φ = (-1)^m exp(-r) / (2p-1)!! times
#   B_{p-m}                       for m ≤ p,
#   B_{m-p-1} / r^(2(m-p)-1)     for m > p (differentiate exp(-r) further).
# Multiplying by r^(2m-n) cancels the entire denominator when n ≤ 2p.
struct MaternRadialFactor
    power::Int
    coefficients::Vector{Float64}
    exact::Vector{Rational{BigInt}}
end

function _matern_factor(p, denominator, n, m, count)
    q = m <= p ? p - m : m - p - 1
    power = m <= p ? 2m - n : 2p + 1 - n
    # B_q is monic. Work backwards to obtain the exact scaled coefficients
    # without subtracting nearly equal polynomial terms.
    coeffs = Vector{Rational{BigInt}}(undef, q + 1)
    c = isodd(m) ? -count : count
    coeffs[end] = c // denominator
    for i in q:-1:1
        c = div(c * i * (2q - i + 1), 2 * (q - i + 1))
        coeffs[i] = c // denominator
    end
    return MaternRadialFactor(power, Float64.(coeffs), coeffs)
end

@inline function (f::MaternRadialFactor)(r::T) where {T}
    # The point type is unknown when constructing the derivative. Retain
    # exact coefficients for arbitrary precision inputs and their AD tangents.
    coeffs = T <: Union{Float16, Float32, Float64} ? f.coefficients : f.exact
    v = T(last(coeffs))
    for j in (length(coeffs) - 1):-1:1
        v = muladd(v, r, T(coeffs[j]))
    end
    return _radial_power(r, f.power) * v
end

# In difference coordinates each right derivative contributes a minus sign.
# Store the combined multi-index and right order to enforce both smoothness
# bounds when chaining operators. Neither p nor the order specializes the type.
struct RadialMaternDerivative{D, Scales <: NTuple{D, Real}, Terms} <: Kernel
    p::Int
    scales::Scales
    α::NTuple{D, Int}
    right::Int
    terms::Terms
end

function _radial_partial(k::Kernel, multi_idx::NTuple{D, Integer}, arg) where {D}
    if k isa HalfIntegerMaternKernel
        p = _matern_order(k)
        length(k.lengthscales) == D || throw(DimensionMismatch("Expected $D Matérn lengthscales"))
        scales = ntuple(i -> inv(k.lengthscales[i]), D)
    elseif k isa NativeAnalyticMaternKernel
        p = _analytic_matern_order(k)
        if k isa TransformedKernel && k.transform isa ARDTransform
            length(k.transform.v) == D || throw(DimensionMismatch("Expected $D ARD scales"))
            scales = Tuple(k.transform.v)
        else
            s = k isa TransformedKernel ? _matern_scale(k) : 1
            scales = ntuple(_ -> s, D)
        end
    else
        throw(ArgumentError("Use ScaleTransform or ARDTransform on a native Matérn, or specify lengthscales directly on HalfIntegerMaternKernel"))
    end
    all(s -> isfinite(s) && s > 0, scales) || throw(ArgumentError("Matérn input scales must be finite and positive"))
    return _matern_partial(p, promote(scales...), ntuple(_ -> 0, D), 0, multi_idx, arg)
end

function _radial_partial(k::RadialMaternDerivative, multi_idx::NTuple{M, Integer}, arg) where {M}
    M == length(k.α) || throw(DimensionMismatch("Expected a $(length(k.α))-dimensional partial"))
    return _matern_partial(k.p, k.scales, k.α, k.right, multi_idx, arg)
end

function _matern_partial(p, scales, α, right, multi_idx, arg)
    previous = arg == 1 ? sum(α) - right : right
    order = 0
    for n in multi_idx
        0 <= n <= p - previous - order ||
            throw(ArgumentError("Matérn ν = $(p + 0.5) supports orders 0 to $p per argument"))
        order += Int(n)
    end
    combined = α .+ Int.(multi_idx)
    denominator = prod(big(1):2:(2p - 1))
    terms = _radial_terms(combined) do n, m, count
        _matern_factor(p, denominator, n, m, count)
    end
    return RadialMaternDerivative(p, scales, combined, arg == 1 ? right : right + order, terms)
end

function (k::RadialMaternDerivative{D})(x, y) where {D}
    length(x) == length(y) == D || throw(DimensionMismatch("Expected two $D-dimensional points"))
    S = float(promote_type(eltype(k.scales), eltype(x), eltype(y)))
    a = sqrt(S(2 * k.p + 1))
    z = ntuple(i -> a * k.scales[i] * (oftype(a, x[i]) - oftype(a, y[i])), Val(D))
    r = zero(S)
    factor = isodd(k.right) ? -one(S) : one(S)
    for i in 1:D
        # Skip hypot(0, 0) for lengthscale AD at repeated points.
        iszero(z[i]) || (r = hypot(r, z[i]))
        factor *= _radial_power(a * k.scales[i], k.α[i])
    end
    divisor = iszero(r) ? one(r) : r
    u = map(t -> t / divisor, z)
    return factor * exp(-r) * _radial_sum(k.terms, r, u)
end

# Keep the point collections by reference. Standard AbstractMatrix indexing,
# diagonal extraction and matvecs need only scalar evaluations.
struct RadialMaternMatrix{T, K, X, Y} <: CovarianceMatrix{T}
    kernel::K
    left::X
    right::Y
end

Base.size(A::RadialMaternMatrix) = (length(A.left), length(A.right))
function Base.getindex(A::RadialMaternMatrix, i::Int, j::Int)
    @boundscheck checkbounds(A, i, j)
    return A.kernel(A.left[i], A.right[j])
end

kernel_evaluate_evaluate(k::RadialMaternDerivative, X) = kernel_evaluate_evaluate(k, X, X)

function kernel_evaluate_evaluate(k::RadialMaternDerivative{D}, X, Y) where {D}
    left = X isa AbstractMatrix ? eachrow(X) : X
    right = Y isa AbstractMatrix ? eachrow(Y) : Y
    for points in (left, right)
        points isa FactorizedGrid && throw(ArgumentError("Use explicit points for radial Matérn derivatives"))
        all(x -> length(x) == D, points) || throw(DimensionMismatch("Expected $D-dimensional points"))
    end
    S = float(promote_type(eltype(k.scales), eltype(eltype(left)), eltype(eltype(right))))
    return RadialMaternMatrix{S, typeof(k), typeof(left), typeof(right)}(k, left, right)
end

# KernelFunctions sums and variance scales call kernelmatrix on their terms.
# Keep these compositions lazy too, without changing ordinary Matérn matrices.
kernelmatrix(k::RadialMaternDerivative, X::AbstractVector, Y::AbstractVector) =
    kernel_evaluate_evaluate(k, X, Y)

# Stationary but generally not radial after differentiation. Store the axes
# (with repetitions) and the number differentiated on the right, since each
# right derivative only changes the sign in difference coordinates.
struct RadialMaternDerivative{P, D, N, T} <: Kernel
    scales::NTuple{D, T}
    axes::NTuple{N, Int}
    right::Int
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
    p in (1, 2, 3) || throw(ArgumentError("Multidimensional Matérn derivatives require ν = 3/2, 5/2 or 7/2"))
    base = RadialMaternDerivative{p, D, 0, eltype(scales)}(scales, (), 0)
    return _radial_partial(base, multi_idx, arg)
end

function _radial_partial(k::RadialMaternDerivative{P, D, N, T}, multi_idx::NTuple{M, Integer}, arg) where {P, D, N, T, M}
    M == D || throw(DimensionMismatch("Expected a $D-dimensional partial"))
    limit = min(P, 2)
    previous = arg == 1 ? N - k.right : k.right
    all(n -> 0 <= n <= limit, multi_idx) && previous + sum(multi_idx) <= limit ||
        throw(ArgumentError("Multidimensional Matérn ν = $(P + 0.5) supports orders 0 to $limit per argument"))
    axes = (k.axes..., (i for i in 1:D for _ in 1:multi_idx[i])...)
    right = arg == 1 ? k.right : k.right + length(axes) - N
    return RadialMaternDerivative{P, D, length(axes), T}(k.scales, axes, right)
end

# Write zᵢ = √(2ν) sᵢ (xᵢ - yᵢ), r = ‖z‖ and u = z/r. For f(r), let
# A, B, C, E be successive applications of (1/r)d/dr to f. The Cartesian
# tensors use only A, Br² (order two), Br, Cr³ (three), B, Cr², Er⁴ (four).
# Cancel inverse powers analytically before evaluating, including at r = 0.
function (k::RadialMaternDerivative{P, D, N, T})(x, y) where {P, D, N, T}
    length(x) == length(y) == D || throw(DimensionMismatch("Expected two $D-dimensional points"))
    S = float(promote_type(T, eltype(x), eltype(y)))
    a = sqrt(S(2P + 1))
    z(i) = a * k.scales[i] * (oftype(a, x[i]) - oftype(a, y[i]))
    r = zero(S)
    for i in 1:D
        t = z(i)
        # Skip hypot(0, 0) for lengthscale AD at repeated points.
        iszero(t) || (r = hypot(r, t))
    end
    factor = isodd(k.right) ? -one(S) : one(S)
    for i in k.axes
        factor *= a * k.scales[i]
    end
    divisor = iszero(r) ? one(r) : r
    u = map(i -> z(i) / divisor, k.axes)
    return factor * exp(-r) * _matern_tensor(Val(P), k.axes, u, r)
end

# Remove exp(-r) and the common denominator from all coefficients.
function _matern_tensor(::Val{P}, axes::NTuple{N, Int}, u, r) where {P, N}
    denom = P == 1 ? 1 : P == 2 ? 3 : 15
    A = P == 1 ? -one(r) : P == 2 ? -(1 + r) : -(3 + 3r + r^2)
    N == 1 && return A * r * u[1] / denom

    δ(i, j) = axes[i] == axes[j]
    if N == 2
        Br² = P == 1 ? r : P == 2 ? r^2 : (1 + r) * r^2
        return (A * δ(1, 2) + Br² * u[1] * u[2]) / denom
    end

    # Only ν ≥ 5/2 reaches these orders.
    B = P == 2 ? one(r) : 1 + r
    Cr² = P == 2 ? -r : -r^2
    if N == 3
        pairs = δ(1, 2) * u[3] + δ(1, 3) * u[2] + δ(2, 3) * u[1]
        return r * (B * pairs + Cr² * prod(u)) / denom
    end

    Er⁴ = P == 2 ? r * (1 + r) : r^3
    doubles = δ(1, 2) * δ(3, 4) + δ(1, 3) * δ(2, 4) + δ(1, 4) * δ(2, 3)
    singles = δ(1, 2) * u[3] * u[4] + δ(1, 3) * u[2] * u[4] + δ(1, 4) * u[2] * u[3] +
        δ(2, 3) * u[1] * u[4] + δ(2, 4) * u[1] * u[3] + δ(3, 4) * u[1] * u[2]
    return (B * doubles + Cr² * singles + Er⁴ * prod(u)) / denom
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

function kernel_evaluate_evaluate(k::RadialMaternDerivative{P, D, N, T}, X, Y) where {P, D, N, T}
    left = X isa AbstractMatrix ? eachrow(X) : X
    right = Y isa AbstractMatrix ? eachrow(Y) : Y
    for points in (left, right)
        points isa FactorizedGrid && throw(ArgumentError("Use explicit points for radial Matérn derivatives"))
        all(x -> length(x) == D, points) || throw(DimensionMismatch("Expected $D-dimensional points"))
    end
    S = float(promote_type(T, eltype(eltype(left)), eltype(eltype(right))))
    return RadialMaternMatrix{S, typeof(k), typeof(left), typeof(right)}(k, left, right)
end

# KernelFunctions sums and variance scales call kernelmatrix on their terms.
# Keep these compositions lazy too, without changing ordinary Matérn matrices.
kernelmatrix(k::RadialMaternDerivative, X::AbstractVector, Y::AbstractVector) =
    kernel_evaluate_evaluate(k, X, Y)

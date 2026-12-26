import LazyArrays: BroadcastArray
using SparseArrays: AbstractSparseMatrix

# Keep products compositional. LazyArrays can turn (A + B) * x into a lazy
# vector whose entries multiply scalar rows, even when A and B have native
# products. Feeding that expression to a sparse map can also recurse.
abstract type ComposedCovariance{T} <: CovarianceMatrix{T} end

struct CovarianceSum{T, A <: AbstractMatrix, B <: AbstractMatrix} <: ComposedCovariance{T}
    left::A
    right::B
end

function CovarianceSum(A, B)
    size(A) == size(B) || throw(DimensionMismatch("covariance matrices must have matching sizes"))
    T = Base.promote_op(+, eltype(A), eltype(B))
    return CovarianceSum{T, typeof(A), typeof(B)}(A, B)
end

# A mixed sum (e.g. sparse plus pairwise) would otherwise use dense array
# addition. Mean vectors use the same functional sum machinery.
_add_covariances(A, B) = A + B
_add_covariances(A::AbstractSparseMatrix, B::AbstractSparseMatrix) = A + B
_add_covariances(A::AbstractMatrix, B::AbstractMatrix) = CovarianceSum(A, B)

Base.:+(A::CovarianceMatrix, B::CovarianceMatrix) = CovarianceSum(A, B)
Base.transpose(A::CovarianceSum) = CovarianceSum(transpose(A.left), transpose(A.right))
Base.adjoint(A::CovarianceSum) = CovarianceSum(adjoint(A.left), adjoint(A.right))
Base.size(A::CovarianceSum) = size(A.left)
Base.getindex(A::CovarianceSum, i::Int, j::Int) = A.left[i, j] + A.right[i, j]
_covariance_matvec(A::CovarianceSum, x) = A.left * x + A.right * x

struct ScaledCovariance{T, S <: Number, K <: AbstractMatrix} <: ComposedCovariance{T}
    scale::S
    matrix::K
end

function ScaledCovariance(α, A)
    T = Base.promote_op(*, typeof(α), eltype(A))
    return ScaledCovariance{T, typeof(α), typeof(A)}(α, A)
end

Base.:*(α::Number, A::CovarianceMatrix) = ScaledCovariance(α, A)
Base.transpose(A::ScaledCovariance) = ScaledCovariance(A.scale, transpose(A.matrix))
Base.adjoint(A::ScaledCovariance) = ScaledCovariance(conj(A.scale), adjoint(A.matrix))
Base.size(A::ScaledCovariance) = size(A.matrix)
Base.getindex(A::ScaledCovariance, i::Int, j::Int) = A.scale * A.matrix[i, j]
_covariance_matvec(A::ScaledCovariance, x) = A.scale * (A.matrix * x)

Base.:*(A::CovarianceMatrix, α::Number) = α * A
Base.:/(A::CovarianceMatrix, α::Number) = inv(α) * A
Base.:-(A::CovarianceMatrix, B::CovarianceMatrix) = A === B ? zero(eltype(A)) * A : A + (-1) * B

# Scalar offsets act on every entry, including off-diagonal entries.
Base.:+(A::CovarianceMatrix, α::Number) = BroadcastArray(+, A, α)
Base.:+(α::Number, A::CovarianceMatrix) = BroadcastArray(+, A, α)
Base.:-(A::CovarianceMatrix, α::Number) = BroadcastArray(-, A, α)
Base.:-(α::Number, A::CovarianceMatrix) = BroadcastArray(-, α, A)

function LinearAlgebra.mul!(y::AbstractVector, A::ComposedCovariance, x::AbstractVector)
    return mul!(y, A, x, true, false)
end

function LinearAlgebra.mul!(y::AbstractVector, A::ComposedCovariance, x::AbstractVector, α::Number, β::Number)
    length(x) == size(A, 2) || throw(DimensionMismatch("input length does not match covariance"))
    length(y) == size(A, 1) || throw(DimensionMismatch("output length does not match covariance"))
    z = _covariance_matvec(A, x)
    # Do not read uninitialised output when β is zero.
    if iszero(β)
        y .= α .* z
    else
        y .= α .* z .+ β .* y
    end
    return y
end

function Base.:*(A::ComposedCovariance, X::StridedMatrix)
    size(A, 2) == size(X, 1) || throw(DimensionMismatch("RHS does not match covariance"))
    Y = Matrix{promote_type(eltype(A), eltype(X))}(undef, size(A, 1), size(X, 2))
    for j in axes(X, 2)
        mul!(view(Y, :, j), A, view(X, :, j))
    end
    return Y
end

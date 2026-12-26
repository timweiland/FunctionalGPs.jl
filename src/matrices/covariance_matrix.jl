export CovarianceMatrix

"""
    CovarianceMatrix{T}

Abstract supertype for covariance-like matrices with element type `T`.

Subtypes should implement the standard array interface (`size`, `axes`,
`getindex`, etc.) while delaying materialisation whenever possible. The type
hierarchy enables lazy covariance algebra without modifying generic
`AbstractMatrix` behaviour.
"""
abstract type CovarianceMatrix{T} <: AbstractMatrix{T} end

# Keep the original kernel and points. In particular, a metric or transform
# need not admit a representation in terms of scaled Euclidean distances.
struct PairwiseCovariance{T, K, X, Y} <: CovarianceMatrix{T}
    kernel::K
    left::X
    right::Y
end

Base.size(A::PairwiseCovariance) = (length(A.left), length(A.right))
Base.@propagate_inbounds function Base.getindex(A::PairwiseCovariance, i::Int, j::Int)
    return A.kernel(A.left[i], A.right[j])
end

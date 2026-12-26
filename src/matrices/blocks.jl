using BlockArrays: BlockMatrix, mortar, blocks, blockisequal

# Mark just the block grids assembled here, leaving BlockArrays' indexing
# and blockwise products intact.
struct CovarianceBlocks{M <: AbstractMatrix} <: AbstractMatrix{M}
    data::Matrix{M}
end

Base.size(B::CovarianceBlocks) = size(B.data)
Base.getindex(B::CovarianceBlocks, i::Int, j::Int) = B.data[i, j]

# BlockArrays scales the grid of blocks. Keep its storage type so a
# scaled stack retains the same diagonal access path.
Base.:*(α::Number, B::CovarianceBlocks) = CovarianceBlocks(α * B.data)
Base.:*(B::CovarianceBlocks, α::Number) = CovarianceBlocks(B.data * α)

# mortar otherwise converts blocks with narrower element types to dense arrays.
_promote_covariance(T, A) = eltype(A) === T ? A : ScaledCovariance(one(T), A)

function _covariance_mortar(blocks)
    T = mapreduce(eltype, promote_type, blocks)
    promoted = map(A -> _promote_covariance(T, A), blocks)
    return mortar(CovarianceBlocks(promoted))
end

const BlockCovariance = BlockMatrix{<:Any, <:CovarianceBlocks}

function Base.:+(A::BlockCovariance, B::BlockCovariance)
    blockisequal(axes(A), axes(B)) || return CovarianceSum(A, B)
    return _covariance_mortar(map(_add_covariances, blocks(A), blocks(B)))
end
_add_covariances(A::BlockCovariance, B::BlockCovariance) = A + B

# Julia 1.10 implements diag via linear indexing, which reshapes a BlockMatrix
# through a dense array. Use two-dimensional indices even for rectangular stacks.
function LinearAlgebra.diag(A::BlockCovariance, k::Integer = 0)
    n = length(diagind(A, k))
    return eltype(A)[A[i + max(-k, 0), i + max(k, 0)] for i in 1:n]
end

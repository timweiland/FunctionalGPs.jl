# A single mapped axis of a covariance matrix. Nesting represents W * K * Vᵀ
# without multiplying the weights together or materialising the base covariance.
using SparseArrays: AbstractSparseMatrixCSC, nonzeros, rowvals, nzrange, nnz

# Row-oriented indices into the original CSC storage, built without copying its
# values. Repeated row queries take O(nnz(row)), not O(number of columns).
struct SparseMapRows
    offsets::Vector{Int}
    columns::Vector{Int}
    positions::Vector{Int}
end

_map_rows(::AbstractMatrix) = nothing
function _map_rows(W::AbstractSparseMatrixCSC)
    counts = zeros(Int, size(W, 1))
    for p in 1:nnz(W)
        counts[rowvals(W)[p]] += 1
    end
    offsets = [1; 1 .+ cumsum(counts)]
    next = copy(offsets)
    columns = Vector{Int}(undef, nnz(W))
    positions = similar(columns)
    for j in axes(W, 2), p in nzrange(W, j)
        i = rowvals(W)[p]
        q = next[i]
        columns[q] = j
        positions[q] = p
        next[i] += 1
    end
    return SparseMapRows(offsets, columns, positions)
end

_map_row(W::AbstractMatrix, ::Nothing, i) = ((j, W[i, j]) for j in axes(W, 2))
_map_row(W::Diagonal, ::Nothing, i) = ((i, W.diag[i]),)
_map_row(W::AbstractSparseMatrixCSC, rows::SparseMapRows, i) =
    ((rows.columns[q], nonzeros(W)[rows.positions[q]]) for q in rows.offsets[i]:(rows.offsets[i + 1] - 1))
function _map_row(W::Union{Transpose{<:Real, <:AbstractSparseMatrixCSC}, Adjoint{<:Real, <:AbstractSparseMatrixCSC}}, ::Nothing, i)
    P = parent(W)
    return ((rowvals(P)[p], nonzeros(P)[p]) for p in nzrange(P, i))
end

struct LinearMapCovariance{Arg, T, TW <: AbstractMatrix{<:Real}, TK <: AbstractMatrix, TR} <: ComposedCovariance{T}
    W::TW
    K::TK
    rows::TR
end

function _map_covariance(W::AbstractMatrix, K::AbstractMatrix, arg::Integer, rows = _map_rows(W))
    size(W, 2) == size(K, arg) || throw(DimensionMismatch("map and covariance dimensions disagree"))
    T = promote_type(eltype(W), eltype(K))
    return LinearMapCovariance{arg, T, typeof(W), typeof(K), typeof(rows)}(W, K, rows)
end

Base.size(A::LinearMapCovariance{1}) = (size(A.W, 1), size(A.K, 2))
Base.size(A::LinearMapCovariance{2}) = (size(A.K, 1), size(A.W, 1))

function Base.getindex(A::LinearMapCovariance{1, T}, i::Int, j::Int) where {T}
    @boundscheck checkbounds(A, i, j)
    value = zero(T)
    for (k, w) in _map_row(A.W, A.rows, i)
        iszero(w) && continue
        value += w * A.K[k, j]
    end
    return value
end

function Base.getindex(A::LinearMapCovariance{2, T}, i::Int, j::Int) where {T}
    @boundscheck checkbounds(A, i, j)
    value = zero(T)
    for (k, w) in _map_row(A.W, A.rows, j)
        iszero(w) && continue
        value += A.K[i, k] * w
    end
    return value
end

Base.transpose(A::LinearMapCovariance{Arg}) where {Arg} =
    _map_covariance(A.W, transpose(A.K), 3 - Arg, A.rows)
Base.adjoint(A::LinearMapCovariance{Arg}) where {Arg} =
    _map_covariance(A.W, adjoint(A.K), 3 - Arg, A.rows)

_covariance_matvec(A::LinearMapCovariance{1}, x) = A.W * (A.K * x)
_covariance_matvec(A::LinearMapCovariance{2}, x) = A.K * (transpose(A.W) * x)

function Base.Matrix(A::LinearMapCovariance{TArg, T}) where {TArg, T}
    # Materialise by matvecs to retain native sparse / Kronecker / Toeplitz paths.
    result = Matrix{T}(undef, size(A))
    e = zeros(T, size(A, 2))
    for j in axes(A, 2)
        e[j] = one(T)
        mul!(view(result, :, j), A, e)
        e[j] = zero(T)
    end
    return result
end

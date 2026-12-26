using SparseArrays: spzeros

export ZeroPVCrosscov

"""
    ZeroPVCrosscov

PV crosscovariance representing the identically-zero cross-covariance that
arises when a linear functional is applied to the zero kernel. Stores only the
shape of the random-variable dimension and which kernel argument it came from;
all covariance matrices it produces are zero matrices of the appropriate size.
"""
struct ZeroPVCrosscov <: ProcessVectorCrossCovariance
    batch_size::Tuple{Vararg{Int}}
    randvar_arg::Int

    function ZeroPVCrosscov(batch_size::Tuple, randvar_arg::Integer)
        argi = Int(randvar_arg)
        @assert argi ∈ (1, 2)
        return new(Tuple(Int.(batch_size)), argi)
    end
end

randvar_batch_size(pv::ZeroPVCrosscov) = pv.batch_size
randvar_arg(pv::ZeroPVCrosscov) = pv.randvar_arg

function kernelmatrix(pv::ZeroPVCrosscov, X::AbstractVector)
    return _zero_pv_matrix(pv, length(X))
end

function _zero_pv_matrix(pv::ZeroPVCrosscov, m::Integer)
    n = randvar_length(pv)
    return pv.randvar_arg == 1 ? spzeros(n, m) : spzeros(m, n)
end

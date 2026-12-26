# The map acts only on the finite random vector; the process argument remains free.
struct LinearMapPVCrosscov{TW <: AbstractMatrix, TP <: ProcessVectorCrossCovariance} <: ProcessVectorCrossCovariance
    W::TW
    pv_crosscov::TP
end

randvar_arg(pv::LinearMapPVCrosscov) = randvar_arg(pv.pv_crosscov)
randvar_batch_size(pv::LinearMapPVCrosscov) = (size(pv.W, 1),)

function kernelmatrix(pv::LinearMapPVCrosscov, X::AbstractVector)
    return _map_covariance(pv.W, kernelmatrix(pv.pv_crosscov, X), randvar_arg(pv))
end

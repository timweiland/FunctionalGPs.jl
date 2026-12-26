_functional_mean_fn_fallback(L::LinearMapFunctional, m, args...; kwargs...) =
    L.W * vec(L.linfctl(m, args...; kwargs...))

function _linear_map_kernel(L::LinearMapFunctional, k; arg::Integer = 2)
    arg in (1, 2) || throw(ArgumentError("arg must be 1 or 2"))
    return LinearMapPVCrosscov(L.W, L.linfctl(k; arg = arg))
end

(L::LinearMapFunctional)(k::Kernel; arg::Integer = 2) =
    _linear_map_kernel(L, k; arg = arg)

# Disambiguate the generic kernel algebra in functional_kernel/base.jl.
for TK in (KernelSum, ScaledKernel, LinearlyScaledKernel, TransformedMultiOutputKernel{<:MultiOutputKernel})
    @eval (L::LinearMapFunctional)(k::$TK; arg::Integer = 2) =
        _linear_map_kernel(L, k; arg = arg)
end

function (L::LinearMapFunctional)(::ZeroKernel; arg::Integer = 2)
    arg in (1, 2) || throw(ArgumentError("arg must be 1 or 2"))
    return ZeroPVCrosscov(output_shape(L), arg)
end

function _linear_map_crosscov(L::LinearMapFunctional, pv)
    return _map_covariance(L.W, L.linfctl(pv), randproc_arg(pv))
end

(L::LinearMapFunctional)(pv::ProcessVectorCrossCovariance) = _linear_map_crosscov(L, pv)
(L::LinearMapFunctional)(pv::EvaluationPVCrosscov) = _linear_map_crosscov(L, pv)
(L::LinearMapFunctional)(pv::AbstractSumPVCrosscov) = _linear_map_crosscov(L, pv)
(L::LinearMapFunctional)(pv::ConstantScaledPVCrosscov) = _linear_map_crosscov(L, pv)
(L::LinearMapFunctional)(pv::ZeroPVCrosscov) = _zero_pv_matrix(L, pv)

# Retain the observation blocks used by sequential conditioning. Multiplying the
# entire block row/column would erase the partition expected by that API.
function (L::LinearMapFunctional)(pv::StackedPVCrosscov)
    bs = [L(p) for p in pv.pv_crosscovs]
    return randvar_arg(pv) == 2 ? _covariance_mortar(reshape(bs, 1, :)) : _covariance_mortar(reshape(bs, :, 1))
end

function _functional_on_linear_map(L::AbstractLinearFunctional, pv::LinearMapPVCrosscov)
    return _map_covariance(pv.W, L(pv.pv_crosscov), randvar_arg(pv))
end

(L::AbstractLinearFunctional)(pv::LinearMapPVCrosscov) = _functional_on_linear_map(L, pv)

# These functionals also define generic crosscov methods, so resolve the two
# dispatch axes explicitly. All transformations act on the still-free process.
for TL in (LinearMapFunctional, ScaledLinearFunctional, AbstractSumLinearFunctional, AbstractLinFctlLinFuncOpConcat)
    @eval (L::$TL)(pv::LinearMapPVCrosscov) = _functional_on_linear_map(L, pv)
end

(L::StackedLinearFunctional)(pv::LinearMapPVCrosscov) = _apply_to_single_pv(L, pv)

function _operator_on_linear_map(D::AbstractLinearFunctionOperator, pv::LinearMapPVCrosscov)
    return LinearMapPVCrosscov(pv.W, D(pv.pv_crosscov))
end

(D::AbstractLinearFunctionOperator)(pv::LinearMapPVCrosscov) = _operator_on_linear_map(D, pv)
for TD in (AbstractScaledLinearFunctionOperator, AbstractSumLinearFunctionOperator, AbstractConcatenatedLinearFunctionOperator)
    @eval (D::$TD)(pv::LinearMapPVCrosscov) = _operator_on_linear_map(D, pv)
end
(::Identity)(pv::LinearMapPVCrosscov) = pv

# A coefficient stays attached to its own argument until that argument is
# evaluated. In particular a derivative on the opposite side passes through.
struct CoefficientKernel{M <: MultiplyBy, K <: Kernel} <: Kernel
    multiplier::M
    kernel::K
    arg::Int
end

function (k::CoefficientKernel)(x, y)
    point = k.arg == 1 ? x : y
    _coefficient_point_size(point)
    return _coefficient(k.multiplier, point) * k.kernel(x, y)
end

_unselected_coefficient() = throw(
    ArgumentError(
        "MultiplyBy requires a scalar field. Select an output first with MultiplyBy(a) ∘ Select(i)."
    )
)

function (M::MultiplyBy)(k::Kernel; arg::Integer = 2)
    arg in (1, 2) || throw(DomainError(arg, "arg must be 1 or 2"))
    k isa MultiOutputKernel && _unselected_coefficient()
    k isa ZeroKernel && return k
    M.a isa Real && return _scaled_kernel(k, M.a)
    return CoefficientKernel(M, k, Int(arg))
end

# Preserve operator order until the other output resolves the scalar block.
function (M::MultiplyBy)(k::TransformedMultiOutputKernel; arg::Integer = 2)
    arg in (1, 2) || throw(DomainError(arg, "arg must be 1 or 2"))
    arg == pinned_arg(k) || _unselected_coefficient()
    return _accumulate_op(M, k)
end

# Keep sums and constant scales on the outside, as in operator_kernel/base.jl.
(M::MultiplyBy)(k::KernelSum; arg::Integer = 2) =
    mapreduce(t -> M(t; arg), +, k.kernels)
(M::MultiplyBy)(k::ScaledKernel; arg::Integer = 2) = ScaledKernel(M(k.kernel; arg), k.σ²)
(M::MultiplyBy)(k::LinearlyScaledKernel; arg::Integer = 2) =
    LinearlyScaledKernel(M(k.kernel; arg), k.scalar)

function _partial_product(D, k, arg)
    arg in (1, 2) || throw(DomainError(arg, "arg must be 1 or 2"))
    if arg == k.arg
        return _leibniz(D, k.multiplier)(k.kernel; arg)
    end
    return k.multiplier(D(k.kernel; arg); arg = k.arg)
end

(D::PartialDerivative{1})(k::CoefficientKernel; arg::Integer = 2) =
    _partial_product(D, k, arg)
# Resolve the 1D partial's generic Kernel method.
(D::PartialDerivative{1, 1})(k::CoefficientKernel; arg::Integer = 2) =
    _partial_product(D, k, arg)

# On the free process argument the coefficient is still a function. On the
# finite argument it becomes an ordinary fixed linear map, never differentiated.
struct CoefficientPVCrosscov{M <: MultiplyBy, P <: ProcessVectorCrossCovariance} <: ProcessVectorCrossCovariance
    multiplier::M
    inner::P
end

randvar_arg(pv::CoefficientPVCrosscov) = randvar_arg(pv.inner)
randvar_batch_size(pv::CoefficientPVCrosscov) = randvar_batch_size(pv.inner)

function _multiply_process(M, pv)
    return M.a isa Real ? M.a * pv : CoefficientPVCrosscov(M, pv)
end

function (M::MultiplyBy)(pv::EvaluationPVCrosscov)
    pv.k isa MultiOutputKernel && _unselected_coefficient()
    return _multiply_process(M, pv)
end
(::MultiplyBy)(::MultiOutputPVCrosscov) = _unselected_coefficient()
(M::MultiplyBy)(pv::Union{IntegralPVCrosscov, TensorProductCrosscov, CoefficientPVCrosscov}) = _multiply_process(M, pv)

(D::PartialDerivative{1})(pv::CoefficientPVCrosscov) = _leibniz(D, pv.multiplier)(pv.inner)

_coefficient_points(X) = X
_coefficient_points(X::FactorizedGrid) = _grid_to_colvecs(X)
_coefficient_points(X::AbstractMatrix) = eachrow(X)

function _coefficient_weights(M, X)
    points = _coefficient_points(X)
    shape = isempty(points) ? () : _coefficient_point_size(first(points))
    weights = map(points) do x
        _coefficient_point_size(x) == shape || throw(DimensionMismatch("Coefficient point dimensions differ"))
        return _coefficient(M, x)
    end
    # A piecewise coefficient like x -> x < 0 ? 0 : x can yield Vector{Real}.
    # Promote just these mixed samples so the joint covariance stays concrete.
    if !isconcretetype(eltype(weights)) && !isempty(weights)
        T = mapreduce(typeof, promote_type, weights)
        return Diagonal(convert(Vector{T}, weights))
    end
    return Diagonal(weights)
end

function (L::EvaluationFunctional)(k::CoefficientKernel; arg::Integer = 2)
    pv = L(k.kernel; arg)
    return arg == k.arg ? LinearMapPVCrosscov(_coefficient_weights(k.multiplier, L.X), pv) :
        k.multiplier(pv)
end

function (L::EvaluationFunctional)(pv::CoefficientPVCrosscov)
    return _map_covariance(_coefficient_weights(pv.multiplier, L.X), L(pv.inner), randproc_arg(pv))
end

kernelmatrix(pv::CoefficientPVCrosscov, X::AbstractVector) = EvaluationFunctional(X)(pv)

kernelmatrix(k::CoefficientKernel, X::AbstractVector) = kernel_evaluate_evaluate(k, X)
kernelmatrix(k::CoefficientKernel, X::AbstractVector, Y::AbstractVector) =
    kernel_evaluate_evaluate(k, X, Y)

function kernel_evaluate_evaluate(k::CoefficientKernel, X)
    return _map_covariance(_coefficient_weights(k.multiplier, X), kernel_evaluate_evaluate(k.kernel, X), k.arg)
end
function kernel_evaluate_evaluate(k::CoefficientKernel, X, Y)
    W = _coefficient_weights(k.multiplier, k.arg == 1 ? X : Y)
    return _map_covariance(W, kernel_evaluate_evaluate(k.kernel, X, Y), k.arg)
end

_unsupported_coefficient_integral() = throw(ArgumentError("Analytic integration of a spatial coefficient is unsupported. Use QuadratureFunctional or LineIntegral."))

function _integrate_coefficient(L, k, arg)
    arg == k.arg && _unsupported_coefficient_integral()
    return k.multiplier(L(k.kernel; arg))
end

(L::VectorizedLebesgueIntegral{<:Interval})(k::CoefficientKernel; arg = 2) =
    _integrate_coefficient(L, k, arg)
(L::VectorizedLebesgueIntegral{<:BoxDomain})(k::CoefficientKernel; arg = 2) =
    _integrate_coefficient(L, k, arg)
(::VectorizedLebesgueIntegral)(::CoefficientPVCrosscov) = _unsupported_coefficient_integral()

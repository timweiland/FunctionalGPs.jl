# VectorizedLebesgueIntegral applied to Kernels → creates IntegralPVCrosscov

import KernelFunctions: KernelTensorProduct

# Generic construction - works for any kernel with 1D interval domains
function (ℒ::VectorizedLebesgueIntegral{Interval{T}})(
        k::Kernel;
        arg = 2,
    ) where {T}
    return IntegralPVCrosscov(k, ℒ.domains, arg)
end

# Resolve the intersection of interval integration and generic kernel sums.
function (ℒ::VectorizedLebesgueIntegral{Interval{T}})(k::KernelSum; arg = 2) where {T}
    return mapreduce(kernel -> ℒ(kernel; arg = arg), +, k.kernels)
end

# Disambiguation for ScaledKernel - scale the result
function (ℒ::VectorizedLebesgueIntegral{Interval{T}})(
        k::ScaledKernel;
        arg = 2,
    ) where {T}
    return k.σ² * ℒ(k.kernel; arg = arg)
end

function (ℒ::VectorizedLebesgueIntegral{Interval{T}})(
        k::LinearlyScaledKernel;
        arg = 2,
    ) where {T}
    return k.scalar * ℒ(k.kernel; arg = arg)
end

# Disambiguation for ZeroKernel
function (ℒ::VectorizedLebesgueIntegral{Interval{T}})(
        ::ZeroKernel;
        arg = 2,
    ) where {T}
    argi = Int(arg)
    @assert argi ∈ (1, 2)
    return ZeroPVCrosscov(output_shape(ℒ), argi)
end

# Disambiguation for TransformedMultiOutputKernel
(ℒ::VectorizedLebesgueIntegral{Interval{T}})(
    sk::TransformedMultiOutputKernel{<:MultiOutputKernel};
    arg = 2,
) where {T} = _functional_on_transformed(ℒ, sk; arg = arg)

function cancel_integral(
        k::DerivativeKernel1D{N, M},
        ℒ::VectorizedLebesgueIntegral{Interval{T}};
        arg = 2,
        same_arg = true,
    ) where {T, N, M}
    eval_b = EvaluationFunctional(map(d -> d.upper, ℒ.domains))
    eval_a = EvaluationFunctional(map(d -> d.lower, ℒ.domains))
    if arg == 2
        k_integrated =
            same_arg ? derivative(k.original_kernel, N, M - 1) :
            derivative(k.original_kernel, N - 1, M)
        return eval_b(k_integrated) - eval_a(k_integrated)
    else
        k_integrated =
            same_arg ? derivative(k.original_kernel, N - 1, M) :
            derivative(k.original_kernel, N, M - 1)
        return eval_b(k_integrated; arg = arg) - eval_a(k_integrated; arg = arg)
    end
end

# Main entry point - delegates to trait-based helper
function (ℒ::VectorizedLebesgueIntegral{Interval{T}})(
        k::DerivativeKernel1D{N, M};
        arg = 2,
    ) where {T, N, M}
    return _apply_integral_to_derivative_kernel(
        kernel_structure(k.original_kernel), k, ℒ; arg = arg
    )
end

# Stationary kernels: can always cancel, even for "wrong argument" case
# This exploits the property ∂k/∂x = -∂k/∂y for stationary kernels k(x,y) = φ(x-y)
function _apply_integral_to_derivative_kernel(
        ::StationaryKernelTrait,
        k::DerivativeKernel1D{N, M},
        ℒ::VectorizedLebesgueIntegral{Interval{T}};
        arg = 2,
    ) where {T, N, M}
    if ((N == 0) && (arg == 1)) || ((M == 0) && (arg == 2))
        return -cancel_integral(k, ℒ; arg = arg, same_arg = false)
    end
    return cancel_integral(k, ℒ; arg = arg)
end

# Non-stationary kernels: error for "wrong argument" case
function _apply_integral_to_derivative_kernel(
        ::KernelStructureTrait,
        k::DerivativeKernel1D{N, M},
        ℒ::VectorizedLebesgueIntegral{Interval{T}};
        arg = 2,
    ) where {T, N, M}
    if ((N == 0) && (arg == 1)) || ((M == 0) && (arg == 2))
        error("Integration of derivative kernel on non-matching argument not implemented for non-stationary kernels")
    end
    return cancel_integral(k, ℒ; arg = arg)
end

box_integrals(x, y) = throw(MethodError(box_integrals, (x, y)))

function box_integrals(k::KernelTensorProduct, domains::FactorizedBoxDomains; arg = 2)
    if length(k.kernels) != ndims(domains)
        throw(
            ArgumentError(
                "Number of kernels $(length(k.kernels)) must match number of domains $(length(domains))",
            ),
        )
    end
    ℒs = map(VectorizedLebesgueIntegral, get_intervals(domains))
    return mapreduce(
        args -> ((cur_k, cur_ℒ) = args; cur_ℒ(cur_k; arg = arg)),
        ⊗,
        zip(k.kernels, ℒs),
    )
end

function (ℒ::VectorizedLebesgueIntegral{BoxDomain{T}})(
        k::KernelTensorProduct;
        arg = 2,
    ) where {T}
    return box_integrals(k, ℒ.domains; arg = arg)
end

########### Native Matérn dimensional restrictions ###########
function (ℒ::VectorizedLebesgueIntegral{BoxDomain{T}})(
        k::NativeAnalyticMaternKernel; arg = 2,
    ) where {T}
    throw(
        ArgumentError(
            "Analytic radial Matérn integrals require 1D Interval domains; " *
                "box integrals are supported for explicit KernelTensorProduct models",
        )
    )
end

########### Squared Exponential multi-D integration support ###########
# SE kernels have tensor product structure, so multi-D box integrals
# decompose into products of 1D integrals.

using KernelFunctions: SqExponentialKernel, TransformedKernel, ScaleTransform, ARDTransform

function (ℒ::VectorizedLebesgueIntegral{BoxDomain{T}})(
        k::SqExponentialKernel;
        arg = 2,
    ) where {T}
    M = ndims(ℒ.domains)
    k_tensor = _to_tensor_product(k, M)
    return box_integrals(k_tensor, ℒ.domains; arg = arg)
end

function (ℒ::VectorizedLebesgueIntegral{BoxDomain{T}})(
        k::TransformedKernel{<:SqExponentialKernel, <:ScaleTransform};
        arg = 2,
    ) where {T}
    M = ndims(ℒ.domains)
    k_tensor = _to_tensor_product(k, M)
    return box_integrals(k_tensor, ℒ.domains; arg = arg)
end

function (ℒ::VectorizedLebesgueIntegral{BoxDomain{T}})(
        k::TransformedKernel{<:SqExponentialKernel, <:ARDTransform};
        arg = 2,
    ) where {T}
    M = ndims(ℒ.domains)
    k_tensor = _to_tensor_product(k, M)
    return box_integrals(k_tensor, ℒ.domains; arg = arg)
end

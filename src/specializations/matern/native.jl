# Native KernelFunctions kernels retain their original point-evaluation semantics.
# Conversion to our analytic polynomial representation is restricted to 1D
# Euclidean kernels, where the two representations are mathematically identical.
using KernelFunctions: Matern12Kernel, Matern32Kernel, Matern52Kernel, MaternKernel,
    TransformedKernel, ScaleTransform, ARDTransform

# Matern72Kernel was added during the KernelFunctions 0.10 series.
@static if isdefined(KernelFunctions, :Matern72Kernel)
    const NativeMaternKernel = Union{
        Matern12Kernel, Matern32Kernel, Matern52Kernel, KernelFunctions.Matern72Kernel,
        MaternKernel,
    }
    _matern_order(::KernelFunctions.Matern72Kernel) = 3
else
    const NativeMaternKernel = Union{
        Matern12Kernel, Matern32Kernel, Matern52Kernel, MaternKernel,
    }
end

const NativeScaledMaternKernel = TransformedKernel{
    <:NativeMaternKernel, <:Union{ScaleTransform, ARDTransform},
}
const NativeAnalyticMaternKernel = Union{NativeMaternKernel, NativeScaledMaternKernel}

_matern_order(::Matern12Kernel) = 0
_matern_order(::Matern32Kernel) = 1
_matern_order(::Matern52Kernel) = 2

function _matern_order(k::MaternKernel)
    p = only(k.ν) - 1 / 2
    return isfinite(p) && p >= 0 && isinteger(p) ? Int(p) : nothing
end

_matern_base(k::NativeMaternKernel) = k
_matern_base(k::NativeScaledMaternKernel) = k.kernel
_matern_scale(::NativeMaternKernel) = 1.0
_matern_scale(k::TransformedKernel{<:NativeMaternKernel, <:ScaleTransform}) = only(k.transform.s)

function _matern_scale(k::TransformedKernel{<:NativeMaternKernel, <:ARDTransform})
    length(k.transform.v) == 1 || throw(
        ArgumentError(
            "Scalar Matérn derivatives and interval integrals require a one-element ARD scale",
        )
    )
    return only(k.transform.v)
end

function _analytic_matern_order(k::NativeAnalyticMaternKernel)
    base = _matern_base(k)
    KernelFunctions.metric(base) isa Euclidean || throw(
        ArgumentError(
            "Analytic Matérn operations require the Euclidean metric; " *
                "the supplied metric cannot be replaced by Euclidean distance",
        )
    )
    p = _matern_order(base)
    p === nothing && throw(
        ArgumentError(
            "Analytic Matérn operations require half-integer ν = p + 1/2 (p ≥ 0)",
        )
    )
    return p
end

function _analytic_matern_1d(k::NativeAnalyticMaternKernel)
    p = _analytic_matern_order(k)
    s = _matern_scale(k)
    isfinite(s) && s > 0 || throw(
        ArgumentError(
            "Analytic Matérn operations require a finite, positive input scale",
        )
    )
    return HalfIntegerMaternKernel(p, [inv(s)])
end

# No dimension-independent stationary_kernel_spec is supplied: its fixed number
# of scales would bind a dimension-free native kernel to 1D.
function kernel_structure(k::NativeAnalyticMaternKernel)
    return KernelFunctions.metric(_matern_base(k)) isa Euclidean ?
        StationaryKernelTrait() : GenericKernelTrait()
end

# Use safe distances for 1D evaluation too: FTC cancellation returns the original
# kernel, and native pairwise distances can give NaN lengthscale gradients at
# coincidence. Other dimensions, metrics, and parameter values keep native
# evaluation semantics rather than being coerced to the analytic representation.
_matern_1d_points(X::AbstractVector{<:Real}) = X
_matern_1d_points(::Any) = nothing

function _matern_1d_points(X::AbstractVector{<:AbstractVector{<:Real}})
    all(x -> length(x) == 1, X) || return nothing
    return map(only, X)
end

function _matern_evaluation_kernel(k::NativeAnalyticMaternKernel)
    base = _matern_base(k)
    KernelFunctions.metric(base) isa Euclidean || return nothing
    _matern_order(base) === nothing && return nothing
    if k isa TransformedKernel && k.transform isa ARDTransform
        length(k.transform.v) == 1 || return nothing
    end
    s = _matern_scale(k)
    isfinite(s) && s > 0 || return nothing
    return _analytic_matern_1d(k)
end

function kernel_evaluate_evaluate(k::NativeAnalyticMaternKernel, X)
    points = _matern_1d_points(X)
    points === nothing && return _evaluation_fallback(k, X)
    analytic = _matern_evaluation_kernel(k)
    analytic === nothing && return _evaluation_fallback(k, X)
    return kernel_evaluate_evaluate(analytic, points)
end

function kernel_evaluate_evaluate(k::NativeAnalyticMaternKernel, X, Y)
    left = _matern_1d_points(X)
    right = _matern_1d_points(Y)
    if left === nothing || right === nothing
        return _evaluation_fallback(k, X, Y)
    end
    analytic = _matern_evaluation_kernel(k)
    analytic === nothing && return _evaluation_fallback(k, X, Y)
    return kernel_evaluate_evaluate(analytic, left, right)
end

function derivative(k::NativeAnalyticMaternKernel, n::Int, m::Int)
    n >= 0 && m >= 0 || throw(ArgumentError("Derivative orders must be non-negative"))
    n == 0 && m == 0 && return k
    dk = derivative(_analytic_matern_1d(k), n, m)
    # Keep the original kernel for subsequent differentiation and FTC cancellation.
    return DerivativeKernel1D{n, m}(k, dk.derivative_kernel)
end

function radial_antiderivative(k::NativeAnalyticMaternKernel, order::Union{Val{1}, Val{2}})
    return radial_antiderivative(_analytic_matern_1d(k), order)
end

function kernel_integrate_evaluate(k::NativeAnalyticMaternKernel, domains, X)
    points = _matern_1d_points(X)
    points === nothing && throw(ArgumentError("Matérn interval integrals require 1D evaluation points"))
    return kernel_integrate_evaluate(_analytic_matern_1d(k), domains, points)
end

function kernel_integrate_integrate(k::NativeAnalyticMaternKernel, domains)
    return kernel_integrate_integrate(_analytic_matern_1d(k), domains)
end

function kernel_integrate_integrate(k::NativeAnalyticMaternKernel, domains1, domains2)
    return kernel_integrate_integrate(_analytic_matern_1d(k), domains1, domains2)
end

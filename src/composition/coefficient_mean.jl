using AbstractGPs: ConstMean, CustomMean

# Retain the factors so that outer partials can use the same product rule as
# kernels. CustomMean is opaque and can only be used without differentiation.
struct CoefficientMean{M <: MultiplyBy, F <: MeanFunction} <: MeanFunction
    multiplier::M
    inner::F
end

(M::MultiplyBy)(m::MeanFunction) = CoefficientMean(M, m)
(::MultiplyBy)(m::ZeroMean{T}) where {T} = m

function mean_vector(m::CoefficientMean, X::AbstractVector)
    points = _coefficient_points(X)
    return _coefficient_weights(m.multiplier, points) * mean_vector(m.inner, points)
end

(D::PartialDerivative{1})(m::CoefficientMean) = _leibniz(D, m.multiplier)(m.inner)
(D::PartialDerivative{1})(m::ConstMean{T}) where {T} =
    all(iszero, D.multi_idx) ? m : ZeroMean{T}()

function (D::PartialDerivative{1})(m::CustomMean)
    all(iszero, D.multi_idx) && return m
    throw(ArgumentError("Cannot differentiate CustomMean. Use ZeroMean, ConstMean or a mean with a PartialDerivative implementation."))
end

struct OperatorSumMean{T <: Tuple} <: MeanFunction
    terms::T
end

mean_vector(m::OperatorSumMean, X::AbstractVector) = sum(t -> mean_vector(t, X), m.terms)
(D::PartialDerivative{1})(m::OperatorSumMean) = OperatorSumMean(map(D, m.terms))
(S::AbstractSumLinearFunctionOperator)(m::MeanFunction) = OperatorSumMean(map(t -> t(m), summands(S)))
(::AbstractSumLinearFunctionOperator)(m::ZeroMean{T}) where {T} = m
(S::ConstantScaledLinearFunctionOperator)(m::MeanFunction) = MultiplyBy(scale(S))(linfuncop(S)(m))
(::ConstantScaledLinearFunctionOperator)(m::ZeroMean{T}) where {T} = m

_functional_mean_fn_fallback(::VectorizedLebesgueIntegral, ::Union{CoefficientMean, OperatorSumMean}) =
    _unsupported_coefficient_integral()

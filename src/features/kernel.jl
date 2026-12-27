export FeatureKernel, feature_factors

"""
    FeatureKernel(Φ::AbstractBasis, C::AbstractMatrix{<:Real})

Kernel of a finite expansion with zero-mean Gaussian coefficients of
covariance `C`: `k(x, y) = dot(Φ(x), C, Φ(y))`. The real matrix must be
symmetric with one row and column per basis function. The caller must
ensure it is finite and positive semidefinite. No factorisation or inverse
is computed. Keep the basis and covariance fixed after construction.

`kernelmatrix` and linear functionals retain the designs and `C`, including
structured matrices such as `Diagonal`. See [`feature_factors`](@ref).
Rank deficiency is allowed. Operations requiring positive definiteness may
need observation noise or an additional kernel.
"""
struct FeatureKernel{B <: AbstractBasis, D <: AbstractBasis, M <: AbstractMatrix{<:Real}} <: Kernel
    left::B
    right::D
    C::M

    function FeatureKernel(Φ::AbstractBasis, C::AbstractMatrix{<:Real})
        Base.require_one_based_indexing(C)
        r = length(Φ)
        r > 0 || throw(ArgumentError("A basis must have at least one column"))
        size(C) == (r, r) || throw(DimensionMismatch("Expected a $r × $r coefficient covariance"))
        issymmetric(C) || throw(ArgumentError("Coefficient covariance must be symmetric"))
        return new{typeof(Φ), typeof(Φ), typeof(C)}(Φ, Φ, C)
    end

    # An operator on one argument changes only its basis, never the coefficients.
    function FeatureKernel(k::FeatureKernel, D::AbstractLinearFunctionOperator, arg::Integer)
        arg in (1, 2) || throw(DomainError(arg, "arg must be 1 or 2"))
        left = arg == 1 ? D(k.left) : k.left
        right = arg == 2 ? D(k.right) : k.right
        return new{typeof(left), typeof(right), typeof(k.C)}(left, right, k.C)
    end
end

function (k::FeatureKernel)(x, y)
    p, q = k.left(x), k.right(y)
    T = promote_type(eltype(p), eltype(k.C), eltype(q))
    return dot(convert(AbstractVector{T}, p), k.C, convert(AbstractVector{T}, q))
end
# Intersection with the generic one-dimensional kernel derivative.
(D::PartialDerivative{1, 1})(k::FeatureKernel; arg::Integer = 2) = FeatureKernel(k, D, arg)

struct FeatureCovariance{T, P, M, Q} <: ComposedCovariance{T}
    left::P
    C::M
    right::Q
end

function FeatureCovariance(P::AbstractMatrix{<:Real}, C, Q::AbstractMatrix{<:Real})
    size(C) == (size(P, 2), size(Q, 2)) || throw(DimensionMismatch("Incompatible feature dimensions"))
    T = promote_type(eltype(P), eltype(C), eltype(Q))
    return FeatureCovariance{T, typeof(P), typeof(C), typeof(Q)}(P, C, Q)
end

"""
    feature_factors(K)

Return `(P, C, Q)` such that `K = P * C * transpose(Q)` for a feature
covariance, e.g. `kernelmatrix(k, X, Y)` or `cov(fg, :a, :b)` for a
[`FeatureKernel`](@ref). These are borrowed references. Do not mutate them.
For a stack, request the individual blocks.
"""
feature_factors(K::FeatureCovariance) = (K.left, K.C, K.right)

Base.size(K::FeatureCovariance) = (size(K.left, 1), size(K.right, 1))
function Base.getindex(K::FeatureCovariance{T}, i::Int, j::Int) where {T}
    return convert(T, dot(view(K.left, i, :), K.C, view(K.right, j, :)))
end

# Keep factors accessible when BlockArrays requires a common element type.
function _promote_covariance(T, K::FeatureCovariance{S, P, M, Q}) where {S, P, M, Q}
    return FeatureCovariance{T, P, M, Q}(K.left, K.C, K.right)
end
Base.transpose(K::FeatureCovariance{T, P, M, Q}) where {T, P, M, Q} =
    FeatureCovariance{T, Q, M, P}(K.right, K.C, K.left)
Base.adjoint(K::FeatureCovariance) = transpose(K)
Base.Matrix(K::FeatureCovariance{T}) where {T} = convert(Matrix{T}, (K.left * K.C) * transpose(K.right))
_covariance_matvec(K::FeatureCovariance, x) = K.left * (K.C * (transpose(K.right) * x))

# Capture each functional image once. A stack retains its partition so
# FunctionalGaussian can share each design across an entire block row/column.
struct FeaturePVCrosscov{K, F, P} <: ProcessVectorCrossCovariance
    kernel::K
    functional::F
    design::P
    arg::Int
end

randvar_arg(pv::FeaturePVCrosscov) = pv.arg
randvar_batch_size(pv::FeaturePVCrosscov) = output_shape(pv.functional)
_feature_design(L, Φ) = designmatrix(L, Φ)
_feature_design(L::StackedLinearFunctional, Φ) = map(l -> designmatrix(l, Φ), L.linfunctionals)

function _feature_crosscov(L, k, arg)
    arg in (1, 2) || throw(ArgumentError("arg must be 1 or 2"))
    P = _feature_design(L, arg == 1 ? k.left : k.right)
    return FeaturePVCrosscov(k, L, P, Int(arg))
end

# Direct kernel transforms and the free argument of a cross-covariance use
# the same basis algebra as a composed observation.
for Op in (PartialDerivative{1}, MultiplyBy, AbstractSumLinearFunctionOperator, ConstantScaledLinearFunctionOperator)
    @eval (D::$Op)(k::FeatureKernel; arg::Integer = 2) = FeatureKernel(k, D, arg)
    @eval function (D::$Op)(pv::FeaturePVCrosscov)
        k = D(pv.kernel; arg = randproc_arg(pv))
        return FeaturePVCrosscov(k, pv.functional, pv.design, pv.arg)
    end
end

_feature_parts(P::Tuple) = P
_feature_parts(P::AbstractMatrix) = (P,)
function _feature_matrix(P, C, Q)
    # Promote once per design, before multiplying. Otherwise a Float32
    # intermediate can lose precision in only one orientation of a block.
    T = promote_type(eltype(C), map(eltype, _feature_parts(P))..., map(eltype, _feature_parts(Q))...)
    widen_design(A) = convert(AbstractMatrix{T}, A)
    if P isa AbstractMatrix && Q isa AbstractMatrix
        left = widen_design(P)
        return FeatureCovariance(left, C, P === Q ? left : widen_design(Q))
    end
    left = map(widen_design, _feature_parts(P))
    right = P === Q ? left : map(widen_design, _feature_parts(Q))
    return _covariance_mortar([FeatureCovariance(p, C, q) for p in left, q in right])
end

function _feature_covariance(L, pv)
    k = pv.kernel
    P = pv.design
    Q = if L === pv.functional && k.left === k.right
        P
    else
        _feature_design(L, pv.arg == 1 ? k.right : k.left)
    end
    return pv.arg == 1 ? _feature_matrix(P, k.C, Q) : _feature_matrix(Q, k.C, P)
end

# Match the existing functional-specific Kernel and PV methods on both
# dispatch axes. In particular W * L acts on the small design directly.
for F in (
        EvaluationFunctional, VectorizedLebesgueIntegral{<:Interval},
        AbstractLinFctlLinFuncOpConcat, AbstractSumLinearFunctional,
        ScaledLinearFunctional, LinearMapFunctional, StackedLinearFunctional,
    )
    @eval (L::$F)(k::FeatureKernel; arg::Integer = 2) = _feature_crosscov(L, k, arg)
    @eval (L::$F)(pv::FeaturePVCrosscov) = _feature_covariance(L, pv)
end

kernelmatrix(pv::FeaturePVCrosscov, X::AbstractVector) = EvaluationFunctional(X)(pv)
kernelmatrix(k::FeatureKernel, X::AbstractVector, Y::AbstractVector) =
    EvaluationFunctional(X)(EvaluationFunctional(Y)(k))
kernelmatrix_diag(k::FeatureKernel, X::AbstractVector) = diag(kernelmatrix(k, X))
kernelmatrix_diag(k::FeatureKernel, X::AbstractVector, Y::AbstractVector) = diag(kernelmatrix(k, X, Y))
kernel_evaluate_evaluate(k::FeatureKernel, X) = kernelmatrix(k, X)
kernel_evaluate_evaluate(k::FeatureKernel, X, Y) = kernelmatrix(k, X, Y)
kernel_integrate_evaluate(k::FeatureKernel, domains, X) =
    IntegralFunctional(domains)(EvaluationFunctional(X)(k))
kernel_integrate_integrate(k::FeatureKernel, domains) = kernel_integrate_integrate(k, domains, domains)
kernel_integrate_integrate(k::FeatureKernel, A, B) = IntegralFunctional(A)(IntegralFunctional(B)(k))

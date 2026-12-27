export AbstractBasis, designmatrix, basis_integral

"""
    AbstractBasis

A finite, ordered family of real scalar functions, independent of any GP.
Implement `Base.length(Φ)` (positive column count) and `Φ(x)` (a real vector
of that length). Optionally implement `(D::PartialDerivative{1,M})(Φ::MyBasis)`
returning another basis with the same column order, and
[`basis_integral`](@ref) for analytic integration.
"""
abstract type AbstractBasis end

"""
    basis_integral(Φ::AbstractBasis, domain::Interval)

Return the vector of analytic integrals of the basis functions over `domain`.
Implement this method for a custom basis to enable interval observations.
There is no implicit quadrature fallback.
"""
function basis_integral(Φ::AbstractBasis, ::Interval)
    throw(ArgumentError("No analytic interval integral for $(typeof(Φ))"))
end

"""
    designmatrix(L::AbstractLinearFunctional, Φ::AbstractBasis)
    designmatrix(fg::FunctionalGaussian, Φ::AbstractBasis)
    designmatrix(fg::FunctionalGaussian, Φ::AbstractBasis, name::Symbol)

Return the matrix whose column `j` is the column-major flattening of the
functional applied to basis function `j`. A joint design follows the block
order of `cov(fg)`. Supplying a name computes only that block.

Evaluation, analytic interval integrals, compositions with supported
operators, scales, sums, stacks and linear maps all preserve column order.
`M(Φ)` for a [`MultiplyBy`](@ref) operator weights each column pointwise.
Differentiating a variable coefficient requires its derivative callback.
Use explicit quadrature to integrate spatially weighted columns.
"""
function designmatrix(L::EvaluationFunctional, Φ::AbstractBasis)
    X = L.X isa FactorizedGrid ? _grid_to_colvecs(L.X) : L.X
    return _basis_rows(Φ, X, length(Φ))
end

function designmatrix(L::VectorizedLebesgueIntegral{<:Interval}, Φ::AbstractBasis)
    return _basis_rows(d -> basis_integral(Φ, d), vec(L.domains), length(Φ))
end

function _basis_rows(f, X, r)
    r > 0 || throw(ArgumentError("A basis must have at least one column"))
    if isempty(X)
        T = eltype(Base.promote_op(f, eltype(X)))
        return Matrix{isconcretetype(T) && T <: Real ? T : Float64}(undef, 0, r)
    end
    return stack(X; dims = 1) do x
        row = f(x)
        row isa AbstractVector{<:Real} || throw(ArgumentError("Expected a real basis vector"))
        length(row) == r || throw(DimensionMismatch("Expected $r basis values"))
        return row
    end
end

designmatrix(L::LinearMapFunctional, Φ::AbstractBasis) = L.W * designmatrix(L.linfctl, Φ)
designmatrix(L::ScaledLinearFunctional, Φ::AbstractBasis) = L.scalar * designmatrix(L.linfctl, Φ)
designmatrix(L::AbstractSumLinearFunctional, Φ::AbstractBasis) =
    mapreduce(l -> designmatrix(l, Φ), +, summands(L))
designmatrix(L::StackedLinearFunctional, Φ::AbstractBasis) =
    mapreduce(l -> designmatrix(l, Φ), vcat, L.linfunctionals)

function designmatrix(L::AbstractLinFctlLinFuncOpConcat, Φ::AbstractBasis)
    transformed = foldl((basis, op) -> op(basis), linfuncops(L); init = Φ)
    return designmatrix(linfctl(L), transformed)
end

# Keep the pointwise product intact until evaluation. Outer partials then
# use exactly the same Leibniz expansion as the kernel and mean paths.
struct CoefficientBasis{M <: MultiplyBy, B <: AbstractBasis} <: AbstractBasis
    multiplier::M
    inner::B
end

Base.length(Φ::CoefficientBasis) = length(Φ.inner)
(M::MultiplyBy)(Φ::AbstractBasis) = CoefficientBasis(M, Φ)
(D::PartialDerivative{1})(Φ::CoefficientBasis) = _leibniz(D, Φ.multiplier)(Φ.inner)

function (Φ::CoefficientBasis)(x)
    _coefficient_point_size(x)
    return _coefficient(Φ.multiplier, x) * Φ.inner(x)
end

function designmatrix(L::EvaluationFunctional, Φ::CoefficientBasis)
    return _coefficient_weights(Φ.multiplier, L.X) * designmatrix(L, Φ.inner)
end

function basis_integral(Φ::CoefficientBasis, I::Interval)
    a = Φ.multiplier.a
    a isa Real || _unsupported_coefficient_integral()
    return a * basis_integral(Φ.inner, I)
end

# The product rule produces sums and constant multiples. Add corresponding
# columns so that every term still uses the same coefficient vector.
struct SumBasis{T <: Tuple} <: AbstractBasis
    terms::T
end

Base.length(Φ::SumBasis) = length(first(Φ.terms))
(Φ::SumBasis)(x) = mapreduce(t -> t(x), +, Φ.terms)
(D::PartialDerivative{1})(Φ::SumBasis) = SumBasis(map(D, Φ.terms))
(S::AbstractSumLinearFunctionOperator)(Φ::AbstractBasis) = SumBasis(map(t -> t(Φ), summands(S)))
(S::ConstantScaledLinearFunctionOperator)(Φ::AbstractBasis) = MultiplyBy(scale(S))(linfuncop(S)(Φ))
designmatrix(L::EvaluationFunctional, Φ::SumBasis) =
    mapreduce(t -> designmatrix(L, t), +, Φ.terms)
basis_integral(Φ::SumBasis, I::Interval) =
    mapreduce(t -> basis_integral(t, I), +, Φ.terms)

function designmatrix(fg::FunctionalGaussian, Φ::AbstractBasis)
    return designmatrix(StackedLinearFunctional(values(getfield(fg, :linfuncs))), Φ)
end

function designmatrix(fg::FunctionalGaussian, Φ::AbstractBasis, name::Symbol)
    block_range(fg, name) # validate even when a block shadows a field
    return designmatrix(getfield(fg, :linfuncs)[name], Φ)
end

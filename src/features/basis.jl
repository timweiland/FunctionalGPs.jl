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

# Apply operators in composition order. Distribute sums and constant scales
# here so a basis only needs to implement primitive operators.
designmatrix(L::AbstractLinFctlLinFuncOpConcat, Φ::AbstractBasis) =
    _operator_design(linfctl(L), Φ, linfuncops(L)...)
_operator_design(L, Φ) = designmatrix(L, Φ)
_operator_design(L, Φ, D, rest...) = _operator_design(L, D(Φ), rest...)
_operator_design(L, Φ, D::AbstractSumLinearFunctionOperator, rest...) =
    mapreduce(d -> _operator_design(L, Φ, d, rest...), +, summands(D))
_operator_design(L, Φ, D::ConstantScaledLinearFunctionOperator, rest...) =
    scale(D) * _operator_design(L, Φ, linfuncop(D), rest...)
_operator_design(L, Φ, D::AbstractConcatenatedLinearFunctionOperator, rest...) =
    _operator_design(L, Φ, linfuncops(D)..., rest...)

function designmatrix(fg::FunctionalGaussian, Φ::AbstractBasis)
    return designmatrix(StackedLinearFunctional(values(getfield(fg, :linfuncs))), Φ)
end

function designmatrix(fg::FunctionalGaussian, Φ::AbstractBasis, name::Symbol)
    block_range(fg, name) # validate even when a block shadows a field
    return designmatrix(getfield(fg, :linfuncs)[name], Φ)
end

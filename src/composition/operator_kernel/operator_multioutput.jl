export OperatorKernel

"""
    OperatorKernel(k::Kernel, operators)
    OperatorKernel(kernels, rows)

Covariance of outputs obtained by applying linear operators to independent
scalar latent GPs. For one latent process `f`, output `i` is `operators[i](f)`.
For multiple latents, supply a tuple or vector of kernels and one row per
output (a matrix or a collection of rows). Entry `D[i,l]` acts on latent `l`.
For block `(i,j)`, apply `D[i,l]` to the first argument of kernel `l` and
`D[j,l]` to the second, then sum over the shared latents.

Use `Identity()`, scalar [`PartialDerivative`](@ref)s, [`MultiplyBy`](@ref),
their sums, compositions and constant real multiples. A finite real number
scales the identity. Both `0` and `nothing` omit a coupling. The scalar kernel
must support all derivatives, including those applied after [`Select`](@ref).
Supply coefficient derivatives to `MultiplyBy` when differentiating a product.
The constructor caches scalar block kernels. Rebuild after changing parameters.

# Examples
```julia
using FunctionalGPs

Dx, Dy = PartialDerivative((1, 0)), PartialDerivative((0, 1))
velocity = OperatorKernel(HalfIntegerMaternKernel(2, [1.0, 1.0]), (Dy, -Dx))
u = EvaluationFunctional([[0.0, 0.0]]) ∘ Select(1)

k1, k2 = HalfIntegerMaternKernel(2, 1.0), HalfIntegerMaternKernel(1, 0.3)
fidelities = OperatorKernel((k1, k2), [1 0; 0.8 1])
```
"""
struct OperatorKernel{K <: Kernel} <: MultiOutputKernel
    blocks::Matrix{K}

    function OperatorKernel(
            kernels::Union{Tuple, AbstractVector}, rows::Union{Tuple, AbstractVector},
        )
        isempty(kernels) && throw(ArgumentError("provide at least one latent kernel"))
        isempty(rows) && throw(ArgumentError("provide at least one output"))
        for k in kernels
            if !(k isa Kernel) || k isa Union{
                    MultiOutputKernel, KernelFunctions.MOKernel, TransformedMultiOutputKernel,
                }
                throw(ArgumentError("expected scalar latent kernels"))
            end
        end
        operators = map(rows) do row
            row isa Union{Tuple, AbstractVector} ||
                throw(ArgumentError("expected one row of operators per output"))
            length(row) == length(kernels) ||
                throw(DimensionMismatch("expected one operator per latent kernel"))
            return map(_coupling, row)
        end
        # The first argument's transform is common to every block in its row.
        left = map(operators) do row
            return map((A, k) -> isnothing(A) ? nothing : A(k; arg = 1), row, kernels)
        end
        blocks = [_operator_block(row, col) for row in left, col in operators]
        return new{eltype(blocks)}(blocks)
    end
end

OperatorKernel(k::Kernel, ops::Union{Tuple, AbstractVector}) =
    OperatorKernel((k,), map(tuple, ops))
OperatorKernel(kernels::Union{Tuple, AbstractVector}, D::AbstractMatrix) =
    OperatorKernel(kernels, eachrow(D))

# Normalize zeros before applying either side. Even a nested zero must not
# force a derivative of a latent that lacks the required smoothness.
_coupling(::Nothing) = nothing
_coupling(op::Identity) = op
_coupling(s::Real) = _scaled_coupling(s, Identity())
# Fold constants (especially zero) before differentiating. Keep spatial
# factors in order so the scalar kernel applies the product rule on its side.
_coupling(M::MultiplyBy) = M.a isa Real ? _coupling(M.a) : M
_coupling(op) = throw(ArgumentError("unsupported latent operator of type $(typeof(op))"))

function _coupling(op::PartialDerivative{1})
    all(>=(0), op.multi_idx) || throw(ArgumentError("partial orders must be nonnegative"))
    return iszero(op.order) ? Identity() : op
end

_coupling(op::ConstantScaledLinearFunctionOperator) =
    _scaled_coupling(scale(op), _coupling(linfuncop(op)))

function _scaled_coupling(s, inner)
    s isa Real && isfinite(s) || throw(ArgumentError("expected a finite real coefficient"))
    return iszero(s) || isnothing(inner) ? nothing : s * inner
end

function _coupling(op::Union{SumLinearFunctionOperator, LinearDifferentialOperator})
    terms = filter(!isnothing, map(_coupling, summands(op)))
    return isempty(terms) ? nothing : reduce(+, terms)
end

function _coupling(op::ConcatenatedLinearFunctionOperator)
    factors = map(_coupling, linfuncops(op))
    return any(isnothing, factors) ? nothing : ConcatenatedLinearFunctionOperator(factors)
end

function _operator_block(left, right)
    block = ZeroKernel()
    for (k, B) in zip(left, right)
        (isnothing(k) || isnothing(B)) && continue
        term = B(k; arg = 2)
        block = block isa ZeroKernel ? term : block + term
    end
    return block
end

n_outputs(k::OperatorKernel) = size(k.blocks, 1)
_block(k::OperatorKernel, p::Integer, q::Integer) = k.blocks[p, q]

(k::OperatorKernel)((x, p)::Tuple{Any, Integer}, (y, q)::Tuple{Any, Integer}) =
    _block(k, p, q)(x, y)

function (op::Select)(k::OperatorKernel; arg::Integer = 2)
    checkbounds(k.blocks, op.output, op.output)
    return invoke(op, Tuple{MultiOutputKernel}, k; arg)
end

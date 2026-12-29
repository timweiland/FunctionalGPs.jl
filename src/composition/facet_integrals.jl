using KernelFunctions: RationalQuadraticKernel

# Limit domain dispatch to the kernel families with facet formulas. Kernel
# sums and scalar multiples keep the existing functional composition rules.
const _FacetBase = Union{SqExponentialKernel, RationalQuadraticKernel}
const _FacetKernel = Union{
    HalfIntegerMaternKernel, CompactPolynomialKernel, KernelTensorProduct,
    _FacetBase, TransformedKernel{<:_FacetBase, <:Union{ScaleTransform, ARDTransform}},
}

_facet_point(::SegmentDomain) = segment_point
_facet_point(::TriangleDomain) = triangle_point
_facet_pair(::SegmentDomain) = segment_pair
_facet_pair(::TriangleDomain) = triangle_pair

function (L::IntegralFunctional{<:_Facet})(k::_FacetKernel; arg = 2)
    d = first(L.domains)
    applicable(_facet_point(d), k, d.vertices, d[1]) ||
        throw(ArgumentError("no point integral for $(typeof(d)) and $(typeof(k))"))
    return IntegralPVCrosscov(k, L.domains, arg)
end

const _FacetRow = Union{_Facet, _FluxFace, _WeightedFacet}
const _FacetFunctional = Union{IntegralFunctional{<:_Facet}, TriangleFlux, WeightedIntegral}

function (L::TriangleFlux)(k::HalfIntegerMaternKernel{P, 3}; arg = 2) where {P}
    P in (1, 2) || throw(ArgumentError("fluxes require Matérn 3/2 or 5/2"))
    return IntegralPVCrosscov(k, L.domains, arg)
end

function (L::WeightedIntegral)(k::KernelTensorProduct; arg = 2)
    d = only(L.domains).domain
    applicable(_facet_point(d), k, d.vertices, d[1]) || throw(ArgumentError("no weighted integral for this kernel"))
    return IntegralPVCrosscov(k, L.domains, arg)
end

_point_entry(k, d::_Facet, x) = _facet_point(d)(k, d.vertices, x)
_point_entry(k, r::_FluxFace, x) = triangle_flux_point(k, r.face.vertices, x; normal = r.normal)
function _point_entry(k, r::_WeightedFacet{<:SegmentDomain}, x)
    return segment_point(k, r.domain.vertices, x; weight = r.weight)
end
function _point_entry(k, r::_WeightedFacet{<:TriangleDomain}, x)
    return triangle_point(k, r.domain.vertices, x; weight = r.weight, other_weight = r.other_weight)
end

function _pair_entry(k, a::_FluxFace, b::_FluxFace)
    return (x, y) -> triangle_flux_pair(k, x.face.vertices, y.face.vertices; left_normal = x.normal, right_normal = y.normal)
end

function _pair_entry(k, a::_Facet, b::_Facet)
    f = _facet_pair(a)
    if f !== _facet_pair(b) || !applicable(f, k, a.vertices, b.vertices)
        throw(ArgumentError("no integral for this pair of domains and kernel"))
    end
    return (x, y) -> f(k, x.vertices, y.vertices)
end

_segment_data(d::SegmentDomain) = (d.vertices, (1,))
_segment_data(r::_WeightedFacet{<:SegmentDomain}) = (r.domain.vertices, r.weight)
function _pair_entry(k, a, b)
    if !(k isa KernelTensorProduct && applicable(_segment_data, a) && applicable(_segment_data, b))
        throw(ArgumentError("no integral for this pair of observations"))
    end
    return function (x, y)
        left, w = _segment_data(x)
        right, v = _segment_data(y)
        return segment_pair(k, left, right; weight = w, other_weight = v)
    end
end

function _facet_matrix(entry, A, B)
    Base.require_one_based_indexing(A, B)
    T = Base.promote_op(entry, eltype(A), eltype(B))
    if !isconcretetype(T) || !(T <: Number)
        # A tensor product may store its factors in an abstract vector.
        T = isempty(B) ? Float64 : typeof(entry(first(A), first(B)))
    end
    return PairwiseCovariance{T, typeof(entry), typeof(A), typeof(B)}(entry, A, B)
end

function kernel_integrate_evaluate(k::_FacetKernel, A::AbstractArray{<:_FacetRow}, X; parity = 1)
    points = X isa FactorizedGrid ? _grid_to_colvecs(X) : X
    return _facet_matrix((a, x) -> parity * _point_entry(k, a, x), A, points)
end

function kernel_integrate_integrate(k::_FacetKernel, A::AbstractArray{<:_FacetRow}, B::AbstractArray{<:_FacetRow} = A)
    return _facet_matrix(_pair_entry(k, first(A), first(B)), A, B)
end

function (L::_FacetFunctional)(pv::IntegralPVCrosscov{I, <:_FacetKernel, <:AbstractArray{<:_FacetRow}}) where {I}
    return I == 2 ? kernel_integrate_integrate(pv.k, L.domains, pv.domains) :
        kernel_integrate_integrate(pv.k, pv.domains, L.domains)
end

# Differentiate only the argument that is still a process. The other
# argument retains its domains and polynomial weights.
const _TensorFacetCrosscov = IntegralPVCrosscov{I, <:KernelTensorProduct, <:AbstractArray{<:_FacetRow}} where {I}
function _differentiate_facet(op, pv)
    dk = op(pv.k; arg = randproc_arg(pv))
    return IntegralPVCrosscov(dk, pv.domains, randvar_arg(pv))
end
(op::PartialDerivative{1})(pv::_TensorFacetCrosscov) = _differentiate_facet(op, pv)
# Resolve the intersection with the one-dimensional interval rule.
(op::PartialDerivative{1, 1})(pv::_TensorFacetCrosscov) = _differentiate_facet(op, pv)

# Reversing the lag negates odd derivatives in a tensor Matérn factor.
_facet_parity(k) = 1
_facet_parity(::DerivativeKernel1D{N, M}) where {N, M} = isodd(N + M) ? -1 : 1
function kernelmatrix(pv::IntegralPVCrosscov{2, <:KernelTensorProduct, <:AbstractArray{<:_FacetRow}}, X::AbstractVector)
    parity = prod(_facet_parity, pv.k.kernels)
    return kernel_integrate_evaluate(pv.k, pv.domains, X; parity)'
end

function _functional_mean_fn_fallback(L::IntegralFunctional{<:_Facet}, m::ConstMean)
    value = only(mean_vector(m, [first(L.domains)[1]]))
    return value .* volume.(L.domains)
end

_functional_mean_fn_fallback(L::TriangleFlux, m::ConstMean) = zeros(output_shape(L))
function _functional_mean_fn_fallback(L::WeightedIntegral, m::ConstMean)
    r = only(L.domains)
    d = r.domain
    mass = if d isa SegmentDomain
        sum(w / i for (i, w) in enumerate(r.weight))
    else
        # The average of s^(i-1)t^(j-1) on the reference triangle.
        sum(
            2w * v / ((i + j) * (i + j - 1) * binomial(i + j - 2, i - 1))
                for (i, w) in enumerate(r.weight), (j, v) in enumerate(r.other_weight)
        )
    end
    return mean_vector(m, [d[1]]) .* (volume(d) * mass)
end

module RadialTriangles

    include("triangle_skew.jl")
    include("triangle_parallel.jl")
    using .ParallelRadial: prepare_parallel, parallel_pair, radial_segment_triangle, parallel_normals, setup
    using .SkewRadial: prepare_skew, skew_pair

    function prepare_radial(A, B, ell)
        _, _, N, M = setup(A, B, ell)
        parallel_normals(N, M) && return prepare_parallel(A, B, ell)
        plan = prepare_skew(A, B, ell)
        # Near-parallel planes or edges give large signed contributions.
        # These empirical thresholds trigger guard digits independently of
        # the Gauss error estimate, which assumes exact arithmetic.
        if plan.rankratio < 0.005 || plan.minflux < 1.0e-4
            return prepare_skew(A, B, ell; high_precision = true)
        end
        return plan
    end

    radial_pair(plan::ParallelRadial.ParallelPlan, p; n = 24) = parallel_pair(plan, p; n)
    radial_pair(plan, p; n = 24) = skew_pair(plan, p; n)
    radial_pair(A, B, ell, p; n = 24) = radial_pair(prepare_radial(A, B, ell), p; n)


    include("triangle_control.jl")
    using .Controlled: controlled_pair

end

"""
    FunctionalGPs.triangle_pair(k::HalfIntegerMaternKernel, A, B; atol=1e-10)

Integrate `k(x,y)` over two flat triangles in three dimensions. Each argument
is a tuple of three coordinate vectors. The result uses physical area on
each triangle. Matérn smoothness 1/2, 3/2 and 5/2 are supported.

The four-dimensional integral reduces to scalar edge integrals. The method
treats parallel planes and self-covariances separately. It chooses the Gauss
order and subdivision for an absolute truncation budget `atol`, throwing
if the order or depth limit prevents meeting that budget.

The estimate assumes exact arithmetic and geometry. Inputs and outputs use
Float64 and no AD. Nearly parallel geometry can trigger internal BigFloat
evaluation, but the estimate does not cover rounding or rank decisions.
Check positive definiteness when assembling numerical covariance blocks.

```julia
k = HalfIntegerMaternKernel(1, [0.4,0.6,0.5])
edge = ([0.,0.,0.],[1.,0.,0.])
A = (edge...,[0.,1.,0.])
B = (edge...,[0.,0.,1.])
FunctionalGPs.triangle_pair(k, A, B; atol=1e-9)
```
"""
function triangle_pair(
        k::HalfIntegerMaternKernel{P, D}, A::NTuple{3, Any}, B::NTuple{3, Any};
        atol = 1.0e-10,
    ) where {P, D}
    D == 3 || throw(DimensionMismatch("triangle pairs require 3D coordinates"))
    (a, b, c, d, e, f), ell = RadialFacets.geometry(k, (A..., B...), atol)
    # Use one ordering for all vertex permutations and both argument orders.
    left = Tuple(sort([a, b, c]; by = Tuple))
    right = Tuple(sort([d, e, f]; by = Tuple))
    if isless(map(Tuple, right), map(Tuple, left))
        left, right = right, left
    end
    answer = RadialTriangles.controlled_pair(left, right, ell, P; atol)
    answer.status == :ok || error("triangle quadrature unresolved: $(answer.reason)")
    return Float64(answer.value)
end

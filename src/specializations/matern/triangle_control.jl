module Controlled
import ..SkewRadial, ..ParallelRadial, ..prepare_radial

const S = SkewRadial
const P = ParallelRadial
const R = 3.0
const A = (R + 1 / R) / 2
const ORDERS = (8, 12, 16, 24, 32, 48, 64, 96)

# A complex disc around a subinterval midpoint enclosing its Bernstein ellipse.
# Vertical distance includes both plane and in-plane perpendicular offsets.
function geometry(panel::S.Panel, plan, l, r)
    mid = panel.z + panel.width * ((l + r) / 2)
    radius = A * panel.width * ((r - l) / 2)
    return hypot(mid, hypot(panel.h, panel.off)), radius
end
function geometry(panel::P.Panel, plan, l, r)
    x, y = panel.x + panel.dx * ((l + r) / 2), panel.y + panel.dy * ((l + r) / 2)
    radius = A * hypot(panel.dx, panel.dy) * ((r - l) / 2)
    return hypot(plan.h, hypot(x, y)), radius
end

# The skew radial moments are bounded by M/6 and m²*M/4 on the
# ellipse. The parallel planar moments have bounds M/2 and M/4, or
# M/12 for the self overlap. The caller supplies M (kernel bound).
function weight_bound(e::S.Panel, plan, p, l, r, m)
    return (abs(e.c) / 6 + abs(e.b) * m^2 / 4) * (r - l)
end
function weight_bound(e::P.Panel, plan, p, l, r, m)
    plan.self && return (r - l) / 12
    t = abs((l + r) / 2) + A * (r - l) / 2
    return (evalpoly(t, abs.(e.c)) / 2 + evalpoly(t, abs.(e.q)) / 4) * (r - l)
end
function subpanel(e::S.Panel, l, r)
    return S.Panel(e.h, e.off, e.z + e.width * l, e.width * (r - l), e.c * (r - l), e.b * (r - l))
end
subpanel(e::P.Panel, l, r) = P.Panel(e.x, e.y, e.dx, e.dy, e.c, e.q, l, r)
bounds(e::S.Panel{T}) where {T} = (zero(T), one(T))
bounds(e::P.Panel) = (e.lo, e.hi)
replace_plan(plan::S.SkewPlan, v) = S.SkewPlan(v, plan.factor, plan.rankratio, plan.minflux)
replace_plan(plan::P.ParallelPlan, v) = P.ParallelPlan(v, plan.h, plan.factor, plan.self)

# Keep the quadrature on one common order. The estimate concerns exact arithmetic.
function refine!(v, e, plan, p, l, r, depth, budget)
    m, rad = geometry(e, plan, l, r)
    s = sqrt(2p + 1) * (m + rad)
    poly = p == 0 ? 1.0 : p == 1 ? 1 + s : 1 + s + s^2 / 3
    mass = abs(plan.factor) * poly * weight_bound(e, plan, p, l, r, m + rad)
    isfinite(mass) || throw(ArgumentError("nonfinite panel bound"))
    # The complex lag stays away from the square-root branch cut when
    # the enclosing disc is smaller than the midpoint distance to it.
    if 1.01rad < m
        push!(v, subpanel(e, l, r))
        return mass, zero(mass)
    elseif 2mass <= budget || depth >= 64
        # A tiny interval including a branch point can instead use the real
        # bound |integral - positive quadrature| <= 2 length sup |integrand|.
        push!(v, subpanel(e, l, r))
        return zero(mass), 2mass
    end
    mid = (l + r) / 2
    a, b = refine!(v, e, plan, p, l, mid, depth + 1, budget)
    c, d = refine!(v, e, plan, p, mid, r, depth + 1, budget)
    return a + c, b + d
end

"""Plan Gauss order for an absolute truncation budget. This does not certify
floating-point evaluation, geometry predicates or the conditional posterior."""
function control_plan(plan, p; atol = 1.0e-10)
    p in (0, 1, 2) && isfinite(atol) && atol > 0 || throw(ArgumentError("invalid p or atol"))
    v = similar(plan.panels, 0)
    total = tiny = zero(plan.factor)
    for e in plan.panels
        a, b = refine!(v, e, plan, p, bounds(e)..., 0, atol / (2048length(plan.panels)))
        total += a
        tiny += b
    end
    # Coefficients on the ellipse decay as 2M/R^j. The first omitted
    # Chebyshev mode is 2n. Both integration and positive quadrature have
    # norm one on [0,1], which doubles the geometric tail bound.
    for n in ORDERS
        bound = 4 * total * R^(1 - 2n) / (R - 1) + tiny
        if bound <= atol
            obj = replace_plan(plan, v)
            rule = if obj.factor isa BigFloat
                S._gauss_big(n)
            else
                P.gauss(n)
            end
            return (; status = :ok, plan = obj, p, n, bound, nodes = n * length(v), rule)
        end
    end
    return (; status = :unresolved, reason = "subdivision depth or order limit")
end

function evaluate(ctrl)
    ctrl.status == :ok || throw(ArgumentError(ctrl.reason))
    if ctrl.plan isa S.SkewPlan
        return S.skew_pair(ctrl.plan, ctrl.p, ctrl.rule)
    end
    return P.parallel_pair(ctrl.plan, ctrl.p, ctrl.rule)
end

function controlled_pair(A, B, ell, p; atol = 1.0e-10)
    ctrl = control_plan(prepare_radial(A, B, ell), p; atol)
    ctrl.status == :ok || return ctrl
    val = evaluate(ctrl)
    return (; status = :ok, value = val, order = ctrl.n, nodes = ctrl.nodes, truncation_bound = ctrl.bound)
end

end

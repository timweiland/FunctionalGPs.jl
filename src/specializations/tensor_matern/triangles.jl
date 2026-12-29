const Vec3 = NTuple{3, Float64}
const Vec4 = NTuple{4, Float64}

struct Vertex
    x::Vec3
    lag::Vec3
    weight::Float64
end

struct Piece
    lag::NTuple{3, Vec4}
    weight::Vec4
    jac::Float64
end

struct TrianglePairPlan
    pieces::Vector{Piece}
end

function det3(a, b, c)
    return a[1] * (b[2] * c[3] - b[3] * c[2]) + a[2] * (b[3] * c[1] - b[1] * c[3]) +
        a[3] * (b[1] * c[2] - b[2] * c[1])
end

function jacobian(v)
    x = v[1].x
    return abs(det3(v[2].x .- x, v[3].x .- x, v[4].x .- x))
end

function cut(a, b, j)
    p, q = a.lag[j], b.lag[j]
    iszero(p) && return a
    iszero(q) && return b
    u, v = -q / (p - q), p / (p - q)
    x = u .* a.x .+ v .* b.x
    lag = Base.setindex(u .* a.lag .+ v .* b.lag, 0.0, j)
    return Vertex(x, lag, u * a.weight + v * b.weight)
end

# Clip whole prism cells before tetrahedralizing, to avoid accumulating
# artificial internal cuts from an initial triangulation.
const Face = Vector{Vertex}
const Cell = Vector{Face}

function split_cell!(out, cell, j, drop)
    lo, hi = extrema(v.lag[j] for face in cell for v in face)
    if !(lo < 0 < hi)
        push!(out, cell)
        return nothing
    end
    minus, plus, cap = Cell(), Cell(), Face()
    for face in cell
        neg, pos = Face(), Face()
        a = last(face)
        for b in face
            p, q = a.lag[j], b.lag[j]
            if p < 0 < q || p > 0 > q
                v = cut(a, b, j)
                push!(neg, v)
                push!(pos, v)
                any(w -> w.x == v.x, cap) || push!(cap, v)
            end
            q <= 0 && push!(neg, b)
            q >= 0 && push!(pos, b)
            q == 0 && !any(w -> w.x == b.x, cap) && push!(cap, b)
            a = b
        end
        length(neg) >= 3 && push!(minus, neg)
        length(pos) >= 3 && push!(plus, pos)
    end
    if length(cap) >= 3
        # The largest component of the plane normal is omitted to get a
        # well-conditioned projection for sorting the new polygon around its center.
        i, k = mod1(drop + 1, 3), mod1(drop + 2, 3)
        x = sum(v.x[i] for v in cap) / length(cap)
        y = sum(v.x[k] for v in cap) / length(cap)
        sort!(cap; by = v -> atan(v.x[k] - y, v.x[i] - x))
        push!(minus, cap)
        push!(plus, cap)
    end
    push!(out, minus, plus)
    return nothing
end

function tetrahedralize!(pieces, cell, scale)
    a = first(first(cell))
    for f in cell
        any(x -> x.x == a.x, f) && continue
        for i in 2:(length(f) - 1)
            tet = (a, f[1], f[i], f[i + 1])
            jac = jacobian(tet) * scale
            iszero(jac) && continue
            lag = ntuple(k -> map(v -> v.lag[k], tet), 3)
            weight = map(v -> v.weight, tet)
            push!(pieces, Piece(lag, weight, jac))
        end
    end
    return nothing
end

const PRISM = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0))

function facet!(pieces, offset, L, null, j, side, edge, physical)
    a = side == 1 ? 1 : 3
    flux = edge == 1 ? -null[a] : edge == 2 ? -null[a + 1] : null[a] + null[a + 1]
    # These are fluxes in parameter space. On the diagonal edge the surface
    # Jacobian sqrt(2) cancels the 1/sqrt(2) from the unit normal.
    iszero(flux) && return nothing
    corners = map(PRISM) do v
        x, y, t = v
        s, r = edge == 1 ? (0.0, t) : edge == 2 ? (t, 0.0) : (t, 1 - t)
        coord = side == 1 ? (s, r, x, y) : (x, y, s, r)
        lag = ntuple(i -> offset[i] + sum(L[i, k] * coord[k] for k in 1:4), 3)
        return Vertex(v, lag, coord[j])
    end
    all(v -> iszero(v.weight), corners) && return nothing
    A, B, C, D, E, F = corners
    active = Cell[[[A, B, C], [D, E, F], [A, B, E, D], [B, C, F, E], [C, A, D, F]]]
    tmp = Cell[]
    for k in 1:3
        drop = argmax(
            (
                abs(B.lag[k] - A.lag[k]), abs(C.lag[k] - A.lag[k]),
                abs(D.lag[k] - A.lag[k]),
            )
        )
        empty!(tmp)
        for cell in active
            split_cell!(tmp, cell, k, drop)
        end
        active, tmp = tmp, active
    end
    for cell in active
        tetrahedralize!(pieces, cell, flux * physical)
    end
    return nothing
end

function frame(triangle)
    length(triangle) == 3 || throw(DimensionMismatch("expected three vertices"))
    all(v -> length(v) == 3, triangle) ||
        throw(DimensionMismatch("expected 3D coordinates"))
    a, b, c = map(v -> Float64.(collect(v)), triangle)
    all(isfinite, vcat(a, b, c)) || throw(ArgumentError("nonfinite coordinate"))
    u, v = b - a, c - a
    return a, u, v, norm(cross(u, v))
end

# Write the lag as b + L*t on the product of reference triangles. Normalize
# a null vector n of L by its largest component so n[j] = 1. Then
# div(n * t[j] * k(b + L*t)) = k(b + L*t). Thus the four-dimensional integral
# is a sum of six prism integrals with affine weights, one identically zero.
function prepare(left, right)
    a, u, v, J1 = frame(left)
    b, r, s, J2 = frame(right)
    physical = J1 * J2
    pieces = Piece[]
    iszero(physical) && return TrianglePairPlan(pieces)
    L = hcat(u, v, -r, -s)
    # A null vector exists even when the triangles are parallel. A full SVD
    # gives one without dividing by a near-zero cross-product of normals.
    null = svd(L; full = true).V[:, 4]
    j = argmax(abs.(null))
    null ./= null[j]
    for side in 1:2, edge in 1:3
        facet!(pieces, a - b, L, null, j, side, edge, physical)
    end
    return TrianglePairPlan(pieces)
end


function pair(k, plan::TrianglePairPlan)
    length(k.kernels) == 3 || throw(DimensionMismatch("expected three kernel factors"))
    factors = map(factor, k.kernels)
    T = promote_type(Float64, map(f -> typeof(f.scale), factors)...)
    work = workspace(factors, ((0, 1),), T, Val(3))
    total = err = zero(T)
    # Compensate summation because the divergence identity uses signed fluxes.
    for piece in plan.pieces
        value = piece.jac * simplex(work, factors, j -> piece.lag[j], ((piece.weight, (0, 1)),)) - err
        update = total + value
        err = (update - total) - value
        total = update
    end
    return total
end

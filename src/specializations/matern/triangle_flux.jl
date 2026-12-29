module FluxTriangles

    using LinearAlgebra
    using ..RadialTriangles: radial_pair, radial_segment_triangle, ParallelRadial

    import ..RadialFacets as R

    const Triangle = NTuple{3, Vector{Float64}}

    struct Surface
        vertices::Triangle
        normal::Vector{Float64}                   # normal after whitening
        tangents::Triangle                       # oriented boundary tangents
        conormals::Triangle                      # outward conormals
        ratio::Float64                           # physical / scaled area
        direction::Vector{Float64}               # full scaled direction
        a::Float64                               # scaled normal coefficient
        b::NTuple{3, Float64}                      # tangential co-normal coefficients
    end

    function vector3(v)
        v isa AbstractVector && length(v) == 3 && all(t -> t isa R.Coordinate && isfinite(t), v) ||
            throw(ArgumentError("expected a finite direction vector of length 3"))
        return collect(Float64, v)
    end

    # Use one vertex order for each geometric face. A permutation flips only
    # a default normal, never an explicitly supplied physical direction.
    function canonical(A, normal)
        order = sortperm(collect(A); by = Tuple)
        sign = if isnothing(normal)
            i, j, k = order
            isodd((i > j) + (i > k) + (j > k)) ? -1 : 1
        else
            1
        end
        return ntuple(i -> A[order[i]], 3), sign
    end

    function surface(A, s, override, origin)
        a, b, c = A
        np = cross(b - a, c - a)
        area = norm(np)
        area > 0 || throw(ArgumentError("a zero-area triangle has no oriented normal"))
        vertices = map(x -> s .* (x - origin), (a, b, c))
        x, y, z = vertices
        nz = cross(y - x, z - x)
        J = norm(nz)
        J > 0 || throw(ArgumentError("degenerate scaled triangle"))
        N = nz / J
        ts = map(normalize, (y - x, z - y, x - z))
        hs = map(t -> cross(t, N), ts)
        U = s .* (isnothing(override) ? np / area : vector3(override))
        along = dot(U, N)
        T = U - along * N
        if isnothing(override) && s[1] == s[2] == s[3]
            # With scalar lengthscale, U is exactly normal.
            along = s[1]
            fill!(T, 0.0)
        end
        return Surface(vertices, N, ts, hs, area / J, U, along, map(h -> dot(T, h), hs))
    end

    next(i) = mod1(i + 1, 3)
    edge(A, i) = (A.vertices[i], A.vertices[next(i)])
    unit_ell(p) = sqrt(2p + 1.0)   # whitened k_p(r), all kernels at the same radial scale
    qfactor(p) = p == 1 ? 1.0 : 1 / 3

    tri(A, x, p) = R.radial_triangle(A.vertices..., x, unit_ell(p), p)

    function normal_point(A, x, p)
        h = dot(x - A.vertices[1], A.normal)
        iszero(h) && return 0.0
        return h * qfactor(p) * tri(A, x, p - 1)
    end

    function point(A, x, ell, p, normal)
        s = R._scale(ell, p)
        origin = A[1]
        S = surface(A, s, normal, origin)
        y = s .* (x - origin)
        result = S.a * normal_point(S, y, p)
        for i in 1:3
            iszero(S.b[i]) && continue
            result += S.b[i] * R.radial_point(edge(S, i)..., y, unit_ell(p), p)
        end
        return S.ratio * result
    end

    # Integrated mixed term over edge E_i of A and triangle B:
    # derivative is with respect to the variable in B in direction B.normal.
    function edge_normal(A, B, i, p, n, edge_rows, tri_vals)
        e = edge(A, i)
        t = A.tangents[i]
        cosine = dot(t, B.normal)
        if abs(cosine) <= 64eps(Float64)
            h = dot(e[1] - B.vertices[1], B.normal)
            iszero(h) && return 0.0
            return h * qfactor(p) * radial_segment_triangle(
                e, B.vertices, unit_ell(p - 1), p - 1; n = n
            )
        elseif abs(cosine) < 1.0e-5
            # A near-parallel edge produces subtractive cancellation below.
            # Integrate the exact point derivative along the edge instead.
            a, b = e
            L = norm(b - a)
            return L * R._integrate(v -> normal_point(B, a + v * (b - a), p), 0.0, 1.0, 1.0e-11)
        end
        # B.normal = t/cosine + in-plane vector. Integrate along the edge and
        # on B's boundary respectively, using stationarity for the former.
        return (
            tri_vals[i] - tri_vals[next(i)] -
                sum(dot(t, B.conormals[j]) * edge_rows[i, j] for j in 1:3)
        ) / cosine
    end

    # Coincident triangles have a hexagonal difference body. The overlap on
    # each ray equals the face area times (1-t)^2. Integrate the radial parameter
    # t analytically, leaving three 1D panels (opposite sectors agree).
    function same_face(left, right, p, n)
        a, b, c = left.vertices
        U, V = left.direction, right.direction
        C = dot(U, V)
        g, w = ParallelRadial.gauss(n)
        result = 0.0
        for (x, y) in ((b - a, c - a), (c - a, c - b), (c - b, a - b))
            d = y - x
            for i in eachindex(g)
                z = ntuple(j -> muladd(g[i], d[j], x[j]), 3)
                r = sqrt(sum(abs2, z))
                B = sum(U[j] * z[j] for j in 1:3) * sum(V[j] * z[j] for j in 1:3)
                _, m1, m2, m3, m4, m5 = ParallelRadial.moments(r)
                h1, h2 = m1 - 2m2 + m3, m2 - 2m3 + m4
                integrand = if p == 1
                    C * h1 - (B / r) * h2
                else
                    (C * (h1 + r * h2) - B * (m3 - 2m4 + m5)) / 3
                end
                result += w[i] * integrand
            end
        end
        return left.ratio * right.ratio * sum(abs2, cross(b - a, c - a)) * result
    end

    function pair(A, B, ell, p, n, left_normal, right_normal)
        s = R._scale(ell, p)
        origin = A[1]
        left = surface(A, s, left_normal, origin)
        right = surface(B, s, right_normal, origin)
        if all(x -> x in right.vertices, left.vertices)
            return same_face(left, right, p, n)
        end
        k = [
            R.radial_pair(edge(left, i)..., edge(right, j)..., unit_ell(p), p)
                for i in 1:3, j in 1:3
        ]

        # In scaled coordinates the mixed kernel derivative equals minus its lag
        # Hessian H. For normals N and M and coordinate directions e_i,
        # N' H M = (N⋅M) Δk - Σ_i (e_i × N)' H (e_i × M). Integrating the
        # tangential terms by parts twice leaves a signed sum of edge pairs.
        # At common radial argument, -Δk_1 = 4k_0-k_1 and -Δk_2 = 2k_1-k_2.
        a, b = left.a, right.a
        d = dot(left.normal, right.normal)
        result = 0.0
        if !iszero(a * b * d)
            lower = radial_pair(left.vertices, right.vertices, unit_ell(p - 1), p - 1; n = n)
            base = radial_pair(left.vertices, right.vertices, unit_ell(p), p; n = n)
            result += a * b * d * ((p == 1 ? 4 : 2) * lower - base)
        end
        for i in 1:3, j in 1:3
            rotation = dot(left.tangents[i], right.tangents[j])
            result += (left.b[i] * right.b[j] - a * b * rotation) * k[i, j]
        end

        # Tangential-normal parts. Exactly zero for default isotropic normals.
        if !iszero(b) && any(!iszero, left.b)
            vals = map(x -> tri(right, x, p), left.vertices)
            for i in 1:3
                iszero(left.b[i]) && continue
                result += b * left.b[i] * edge_normal(left, right, i, p, n, k, vals)
            end
        end
        if !iszero(a) && any(!iszero, right.b)
            vals = map(y -> tri(left, y, p), right.vertices)
            for i in 1:3
                iszero(right.b[i]) && continue
                result += a * right.b[i] * edge_normal(right, left, i, p, n, transpose(k), vals)
            end
        end
        return left.ratio * right.ratio * result
    end

end # module FluxTriangles

"""
    FunctionalGPs.triangle_flux_point(k::HalfIntegerMaternKernel, A, x; normal=nothing)

Integrate a directional derivative of `k(y,x)` in its first argument over
a flat 3D triangle `A = (a,b,c)`. The default direction is the oriented unit
normal given by `cross(b-a,c-a)` after normalization. An explicit `normal`
is a constant physical direction and retains its magnitude.

Supports Matérn smoothness 3/2 and 5/2, including distinct lengthscales per
axis. Uses physical area and Float64 coordinates, without AD. A tangential
part reduces to three segment integrals. The normal part uses a scalar
triangle integral with lower Matérn order.

```julia
k = HalfIntegerMaternKernel(1, [0.5, 0.6, 0.7])
A = ([0.,0.,0.], [1.,0.,0.], [0.,1.,0.])
FunctionalGPs.triangle_flux_point(k, A, [0.,0.,1.])
```
"""
function triangle_flux_point(k::HalfIntegerMaternKernel{P, D}, A::NTuple{3, Any}, x; normal = nothing) where {P, D}
    D == 3 || throw(DimensionMismatch("triangle fluxes require 3D coordinates"))
    P in (1, 2) || throw(ArgumentError("triangle fluxes require Matérn 3/2 or 5/2"))
    (a, b, c, y), ell = RadialFacets.geometry(k, (A..., x))
    face, sign = FluxTriangles.canonical((a, b, c), normal)
    return sign * FluxTriangles.point(face, y, ell, P, normal)
end

"""
    FunctionalGPs.triangle_flux_pair(k::HalfIntegerMaternKernel, A, B;
                                      left_normal=nothing, right_normal=nothing, n=24)

Compute the covariance of two integrated directional derivatives over flat
3D triangles, using the orientation and lengthscale conventions of
`triangle_flux_point`. Reversing one triangle flips its default flux.

For isotropic kernels and default normals, the integral reduces to two
scalar triangle pairs and nine segment pairs. A coincident face uses three
one-dimensional panels instead. `n` sets the Gauss order on triangle pairs,
self panels and parallel edge–triangle integrals. The remaining edge
primitives have their own adaptive rules. Check convergence in `n` and
positive definiteness separately. Nearly parallel edges can require extra
precision or nested integration, and tiny cells can suffer cancellation.

```julia
k = HalfIntegerMaternKernel(2, fill(0.5, 3))
edge = ([0.,0.,0.], [1.,0.,0.])
A, B = (edge..., [0.,1.,0.]), (edge..., [0.,0.,1.])
FunctionalGPs.triangle_flux_pair(k, A, B; n=32)
```
"""
function triangle_flux_pair(
        k::HalfIntegerMaternKernel{P, D}, A::NTuple{3, Any}, B::NTuple{3, Any};
        left_normal = nothing, right_normal = nothing, n::Integer = 24,
    ) where {P, D}
    D == 3 || throw(DimensionMismatch("triangle fluxes require 3D coordinates"))
    P in (1, 2) || throw(ArgumentError("triangle fluxes require Matérn 3/2 or 5/2"))
    n > 0 || throw(ArgumentError("positive quadrature order required"))
    (a, b, c, d, e, f), ell = RadialFacets.geometry(k, (A..., B...))
    left, sl = FluxTriangles.canonical((a, b, c), left_normal)
    right, sr = FluxTriangles.canonical((d, e, f), right_normal)
    if isless(map(Tuple, right), map(Tuple, left))
        left, right = right, left
        left_normal, right_normal = right_normal, left_normal
    end
    return sl * sr * Float64(FluxTriangles.pair(left, right, ell, P, n, left_normal, right_normal))
end

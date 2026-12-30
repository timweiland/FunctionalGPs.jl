# Radial Matérn triangle pairs

[All derivations](guide.md) · [Skew planes](https://github.com/timweiland/FunctionalGPs.jl/blob/5e0da98f1e72db0b29301be8b67ccf7b7a63d617/src/specializations/matern/triangle_skew.jl) · [Parallel planes](https://github.com/timweiland/FunctionalGPs.jl/blob/5e0da98f1e72db0b29301be8b67ccf7b7a63d617/src/specializations/matern/triangle_parallel.jl) · [Error control](https://github.com/timweiland/FunctionalGPs.jl/blob/5e0da98f1e72db0b29301be8b67ccf7b7a63d617/src/specializations/matern/triangle_control.jl) · [Tests](https://github.com/timweiland/FunctionalGPs.jl/blob/5e0da98f1e72db0b29301be8b67ccf7b7a63d617/test/crosscov/test_matern_triangle_pairs.jl)

Two surface integrals give four scalar parameters. The lag has only
three coordinates. Removing one redundant parameter leaves prisms.
Radial symmetry then turns their volume integrals into surface integrals
and finally into numerical integrals along straight edges.

Write ``z=(x-y)/\ell`` componentwise and
``k(r)=P_p(\alpha r)e^{-\alpha r}`` with ``\alpha=\sqrt{2p+1}``.
Here the smoothness factor is **inside** the kernel so that geometry
can be reused for several orders. The [line and plane note](radial.md)
absorbs it into the coordinates.

## Nonparallel planes

On ``t\in\Delta\times\Delta`` the lag is ``b+Lt`` with ``L`` of rank
three. Multiply the final parameter integral by ``4|A||B|`` for physical
areas. Let ``n`` be a unit null vector of ``L`` and ``c`` the reference
product centroid. The derivative along ``n`` leaves the kernel unchanged, so

```math
\nabla_t\cdot\left[n\,n^\top(t-c)\,k(\|b+Lt\|)\right]=k(\|b+Lt\|).
```

This identity also follows by integration along null lines when the
radial kernel has a cusp. Each boundary prism lies on a hyperplane
``\omega^\top t=d`` with outward normal ``\omega``. Write
``\phi=\omega^\top n`` and ``\sigma=\sqrt{\det(LL^\top)}``.
A zero ``\phi`` gives zero flux. Otherwise, projection onto ``n^\perp``
scales three-volume by ``|\phi|/\|\omega\|``, and ``L`` on that
subspace scales by ``\sigma``. The signed flux divided by this Jacobian
therefore contributes ``\operatorname{sgn}(\phi)/\sigma`` times an affine
weight. Substituting
``t=L^\top(LL^\top)^{-1}(z-b)+n(n^\top t)`` in the plane equation gives

```math
n^\top(t-c)=a+\beta^\top z,\qquad
\beta=-\frac{(LL^\top)^{-1}L\omega}{\phi},\qquad
a=\frac d\phi-n^\top c-\beta^\top b .
```

### Prism to polygon to edge

Set ``A_j(r)=\int_0^r s^j k(s)\,ds`` and ``r=\|z\|``. The field

```math
V(z)=a z\,\frac{A_2(r)}{r^3}+\beta A_1(r)
```

has divergence ``(a+\beta^\top z)k(r)``. The first term follows by
differentiating ``r^2 V_r`` and the second from ``\nabla A_1=z k(r)``.
On a plane with normal ``m`` the quantity ``m^\top z`` is constant,
so the flux is a linear combination of two radial functions. Combine
contributions on shared faces before integrating. The product has six
vertex–triangle and nine edge–edge faces.

For plane offset ``H`` and in-plane radius ``\rho`` let
``R=\sqrt{H^2+\rho^2}``. The [planar divergence formula](radial.md)
requires ``\rho^{-2}\int_H^R r f(r)\,dr`` for each radial factor ``f``.
Integration by parts gives both primitives explicitly.

```math
\begin{aligned}
\int A_2(r)/r^2\,dr &= A_1(r)-A_2(r)/r,\\
\int r A_1(r)\,dr &= (r^2 A_1(r)-A_3(r))/2.
\end{aligned}
```

All ``A_j`` here are exponential-polynomial moments. Take limits at zero
and use shifted moments for small differences. Only the edge parameter
remains for numerical integration.

## Parallel planes

Here ``\sigma=0``. Work instead in common orthonormal planar coordinates
after dividing by lengthscales. Let ``h`` be the plane separation and
``K(z)=k(\sqrt{h^2+\|z\|^2})``. Convert the two scaled areas back to
physical areas by their respective ratios. With planar centroid ``c_A``,

```math
(\nabla_x+\nabla_y)\cdot[(x-c_A)K(x-y)/2]=K(x-y).
```

The factor two is the dimension of a common translation. Each resulting
prism has an edge ``a+td``, a triangle point ``Y`` and a lag ``z=a+td-Y``
(up to sign). The edge normal annihilates ``d``, so the flux weight
``W(z)`` is affine. Remove one more coordinate using

```math
(\partial_t+d\cdot\nabla_Y)[(t-1/2)W(z)K(z)]=W(z)K(z).
```

The two endpoints each give a triangle weighted by ``W/2``. On an edge
``Y=b+se`` the Jacobian ``|\det(d,e)|`` cancels the magnitude of the
normal flux. Retain its sign and substitute
``t=\det(z-a+b,e)/\det(d,e)``. Parallel edges have zero flux here.
The remaining polygon weights have degree at most two.

To integrate ``P(z)=P_0+l^\top z+P_2(z)`` with homogeneous quadratic
part ``P_2``, define ``J_j=\int_0^1 u^{j+1}K(uz)\,du``. The field

```math
z(P_0J_0+P_2(z)J_2)+l\|z\|^2 J_0
```

has divergence ``P(z)K(z)``. For the quadratic term use
``z\cdot\nabla P_2=2P_2``. For the linear one use
``\nabla(\|z\|^2 J_0)=zK(z)``. Substituting
``r^2=h^2+u^2\|z\|^2`` reduces both moments to the same ``A_j``.
Apply the boundary rule once more.

## Coincident triangles

This special case also supplies an independent normalization check.
The difference set ``A-A`` is a hexagon. For a displacement fraction
``t`` along any ray to its boundary, the overlap is ``|A|(1-t)^2``.
In barycentric coordinates a translation adds lower bounds given by the
positive parts of its three coordinate changes. Their sum grows from
zero to one along the ray. Both free dimensions shrink by ``1-t``.

Take three sectors, one from each opposite pair. Let ``w(s)`` interpolate
linearly between a sector's consecutive boundary vertices in scaled lag
coordinates. In physical coordinates the sector Jacobian is ``2|A|t``.
Including its opposite, the sector contributes

```math
4|A|^2\int_0^1\int_0^1 t(1-t)^2 k(t\|w(s)\|)\,dt\,ds .
```

Integrate ``t`` by exponential moments. For ``k=1`` the three sectors
give ``3\cdot4|A|^2/12=|A|^2`` as required.

## What the tolerance controls

On a straight panel the radius has the form ``\sqrt{h_0^2+z^2}`` with
a real affine coordinate ``z``. The distance from the real midpoint to
the nearest complex square-root zero is its midpoint radius. Fit a
Bernstein ellipse of parameter ``R=3`` inside that disk, bisecting if
necessary. The integral representations above also cover removable
singularities. For example ``A_2(r)/r^3=\int_0^1 u^2 k(ur)\,du``.

Suppose the full panel integrand is bounded by ``B`` on that ellipse.
[Trefethen, Theorem 8.1](https://people.maths.ox.ac.uk/~trefethen/trefethen_sample.pdf)
bounds the Chebyshev coefficients by ``2B R^{-j}``. An order-``n``
Gauss rule is exact through degree ``2n-1``. The integral and positive
rule each have norm equal to the parameter width ``w``. Summing the tail
therefore bounds the absolute error by

```math
4wB\,R^{1-2n}/(R-1).
```

Sum absolute bounds over panels, using twice the real mass bound on tiny
panels touching a branch point. The code reports failure if the budget
cannot be met. This estimates truncation in exact arithmetic. Cancellation,
geometry classification and roundoff still matter, particularly when
planes are nearly parallel. The flux implementation has separate controls.

## Related reductions

[Gumerov, Kaneko and Duraiswami (2023)](https://arxiv.org/abs/2302.03247)
use repeated applications of the divergence theorem for four-dimensional
Laplace layer-potential integrals. The radial primitives above instead
come from exponential polynomials and the last edge variable is integrated
numerically. [Reid, Johnson and White (2015)](https://arxiv.org/abs/1312.1703)
also reduce triangle-product integrals in boundary element computations.
Their generalized Taylor–Duffy approach treats shared geometry differently.
The null-vector and common-translation steps above describe the specific
reductions used here.

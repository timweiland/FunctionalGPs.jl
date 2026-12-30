# Compact polynomial kernels

[All derivations](guide.md) · [Support and edge code](https://github.com/timweiland/FunctionalGPs.jl/blob/c7c15e6b1fb97f24c03dadcdefddc8533136b55e/src/specializations/compact/facets.jl) · [Tests](https://github.com/timweiland/FunctionalGPs.jl/blob/c7c15e6b1fb97f24c03dadcdefddc8533136b55e/test/kernels/test_compact_facets.jl)

Scale distances so the support radius is one. Let
``k(r)=P(r)\mathbf{1}_{r\le1}`` with ``P(r)=\sum_j c_j r^j``.
[Wendland (1995)](https://doi.org/10.1007/BF02123482) constructs
positive definite examples. The integration algebra alone cannot guarantee
positive definiteness for arbitrary coefficients. For earlier work on
compact line observations see [Longi et al., supplement](https://proceedings.mlr.press/v124/longi20a/longi20a-supp.pdf).

## Clip the line first

At perpendicular distance ``a<1`` only
``|z|\le\sqrt{1-a^2}`` contributes. At ``a\ge1`` the integral is zero.
Write ``r=\sqrt{a^2+z^2}`` and ``I_j(z,a)=\int_0^z(a^2+t^2)^{j/2}dt``.
Differentiating ``zr^j`` and using ``z^2=r^2-a^2`` yields

```math
I_0=z,\quad I_1=\tfrac12[zr+a^2\operatorname{asinh}(z/a)],\quad
I_j=\frac{zr^j+ja^2I_{j-2}}{j+1}\quad(j\ge2).
```

At ``a=0`` use ``I_j=z|z|^j/(j+1)``. The weighted sum of the ``I_j``
with the argument clipped to the support interval is a first primitive
``G(z)``. A second is
``zG(z)-\int_a^{\min(1,r)}tP(t)\,dt``, since differentiation cancels
``zG'(z)`` inside and outside support. Use the
[four endpoint differences](smooth.md) for a parallel pair.

## A polygon can enclose the entire support

For the [planar radial field](radial.md) let ``h<1`` be the distance
to the lag plane and ``M(r)=\int_h^{\min(1,r)} tP(t)\,dt``. On an edge
write ``b`` for its signed outward offset, ``z`` for distance along it
from the closest point, ``a^2=h^2+b^2`` and ``r^2=a^2+z^2``. The flux
density is ``bM(r)/(b^2+z^2)``. An edge through the projected origin
contributes zero. For ``b\ne0`` inside support the primitive is

```math
b\sum_j\frac{c_j}{j+2}T_{j+2}(z),\qquad
T_m(z)=\int_0^z\frac{(a^2+t^2)^{m/2}-h^m}{b^2+t^2}\,dt.
```

Subtract and add ``h^2 r^{m-2}`` in the numerator. The resulting
recurrence is ``T_m=I_{m-2}+h^2T_{m-2}``, with ``T_0=0``. For ``T_1``
rationalize the integrand to ``1/(r+h)``, set ``t=a\sinh u`` and
integrate the remaining rational function of ``\tanh(u/2)`` to get

```math
T_1=\operatorname{asinh}(z/a)
-\frac{2h}{|b|}\arctan\frac{|b|z}{(a+h)(r+a)}.
```

Outside support ``M(r)=M(1)``, so use
``\operatorname{sgn}(b) M(1)\arctan(z/|b|)`` and match constants at each
crossing. **An exterior edge can carry flux.** Dropping it would give
zero when the polygon surrounds the support disk and every edge is outside.
In that case the signed angle increments sum to ``2\pi``, giving precisely
``2\pi M(1)`` before the area conversion. Near tangencies and very thin
polygons, differences of primitives can still lose precision.

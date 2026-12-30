# Radial Matérn on lines and planes

[All derivations](guide.md) · [Line and polygon code](https://github.com/timweiland/FunctionalGPs.jl/blob/f8e09c2800585f71c5b4c5cf9fe84760e5a24394/src/specializations/matern/facets.jl) · [Tests](https://github.com/timweiland/FunctionalGPs.jl/blob/f8e09c2800585f71c5b4c5cf9fe84760e5a24394/test/crosscov/test_matern_facets.jl)

Scale each lag coordinate by ``\sqrt{2p+1}/\ell_j``. With ``\nu=p+1/2``
the three unit-variance kernels used here are ``k_p(r)=e^{-r}P_p(r)``,
where ``P_0=1``, ``P_1=1+r`` and ``P_2=1+r+r^2/3``.
See [Rasmussen and Williams, section 4.2](https://gaussianprocess.org/gpml/chapters/RW4.pdf).
The physical length and area factors stay outside.

## Projection onto a line

Let ``W+tU`` be the scaled lag from a point to a segment. Project onto
``e=U/\|U\|``. Write ``z=e^\top W``, ``H=\|W-ze\|`` and ``m=\|U\|``.
The parameter integral is

```math
\frac1m\int_z^{z+m} k_p\big(\sqrt{H^2+y^2}\big)\,dy .
```

At ``H=0`` split at zero and use [exponential-polynomial primitives](boxes.md).
Otherwise one scalar integral remains. The code splits near the minimum
radius and compares 8- and 16-point Gauss rules. The value at an endpoint projection
requires no singular correction.

### Parallel segments

Reverse the second parameter if necessary and shift the starting lag.
The longitudinal displacement then adds two independent uniforms of
widths ``0<m\le n``. At sum ``s``, admissible first coordinates lie in
``[0,m]\cap[s-n,s]``. Its length divided by ``mn`` is the density

```math
w(s)=\frac{1}{mn}
\begin{cases}
s & 0\le s<m,\\
m & m\le s<n,\\
m+n-s & n\le s\le m+n,\\
0 & \text{otherwise}.
\end{cases}
```

Integrate ``w(s) k_p(\sqrt{H^2+(z+s)^2})``. At zero offset, multiplying
by either ramp only raises the polynomial degree by one. The middle
interval disappears for equal lengths. Integrating the density gives one.

## Turning an area into edge integrals

The lag ``W+sU+tV`` sweeps a parallelogram for a segment pair and a triangle
for a triangle against a point. Assume the columns are independent. In
orthonormal coordinates on their plane let ``y`` denote displacement from
the closest point to the origin and ``H`` the perpendicular distance. Put
``\rho=\|y\|``, ``R=\sqrt{H^2+\rho^2}``. Seek a radial field ``yF(\rho)``
with divergence ``k_p(R)``. Since its divergence is
``(\rho^2 F)'/\rho``, integration from zero gives

```math
F(\rho)=\frac{1}{\rho^2}\int_H^R r k_p(r)\,dr
       =\int_0^1 u\,k_p\big(\sqrt{H^2+u^2\rho^2}\big)\,du.
```

Thus ``F(0)=k_p(H)/2``. The first expression has an elementary primitive.
For small ``\rho``, use ``R-H=\rho^2/(R+H)`` when the denominator is
positive and integrate the shifted polynomial using the moments

```math
Q_j(d)=\int_0^1 t^j e^{-dt}\,dt
=\sum_{n=0}^\infty \frac{(-d)^n}{n!(j+n+1)} .
```

Away from zero, integration by parts gives
``dQ_j=jQ_{j-1}-e^{-d}`` for ``j>0``, with ``dQ_0=1-e^{-d}``.

On a counterclockwise edge ``y=a+td``, the outward flux factor is
``\det(a,d)``, constant along the edge. By the planar divergence theorem
the original parameter integral equals

```math
\frac{\displaystyle\sum_{\rm edges}\det(a,d)
  \int_0^1 F(\|a+td\|)\,dt}
 {\sqrt{\|U\|^2\|V\|^2-(U^\top V)^2}}.
```

The denominator converts scaled plane area back to parameter area.
For a constant kernel, ``F=1/2``, so the numerator is exactly the
shoelace area. This is a useful check on the orientation and factor two.

The construction uses the boundary reduction idea of
[Gao (2002)](https://www.sciencedirect.com/science/article/abs/pii/S0955799702000395).
The Matérn edge integrals still need numerical evaluation. On thin or
distant polygons the signed terms can nearly cancel. The implementation
then integrates point–segment values along the other parameter, which
can require **nested quadrature**. The adaptive comparison is distinct
from the truncation estimate for [triangle pairs](triangles.md).
[Compact polynomials](compact.md) admit a further analytic step.

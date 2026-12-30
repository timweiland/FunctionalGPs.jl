# Gaussian and rational quadratic integrals

[All derivations](guide.md) · [Formulas](https://github.com/timweiland/FunctionalGPs.jl/blob/580348ff21905bcbcfb51d6190d2aad0e0e32cf8/src/specializations/squared_exponential/facets.jl) · [Tests](https://github.com/timweiland/FunctionalGPs.jl/blob/580348ff21905bcbcfb51d6190d2aad0e0e32cf8/test/crosscov/test_smooth_facets.jl)

Take the scaled lag ``z+su+tv``. For a segment pair the columns are the
first direction and the negative second direction, and the domain is the
unit square. For a triangle against a point use the two edges from the
first vertex and the unit simplex. Restore the [physical Jacobians](guide.md)
at the end. Assume a Euclidean metric after scaling.

## A common shortcut for parallel segments

Let ``m=\|u\|>0``, ``e=u/m``, ``x=e^\top z``, ``w=z-xe``.
On a line let ``g(y)=k(w+ye)`` and ``F''=g``. A single segment against
a point gives ``[F'(x+m)-F'(x)]/m``. If ``v=l e`` with signed
``l\ne0``, integrating twice gives

```math
\frac{F(x+m+l)-F(x+m)-F(x+l)+F(x)}{ml}.
```

Reversing one segment changes the origin and the signed step together.
The integral is invariant. A zero-length physical segment contributes zero.

## Squared exponential

For ``k(z)=e^{-\|z\|^2/2}`` let
``E(y)=\sqrt{\pi/2}\operatorname{erf}(y/\sqrt2)``. Then

```math
F(y)=e^{-\|w\|^2/2}\big[y E(y)+e^{-y^2/2}\big].
```

Indeed ``E'(y)=e^{-y^2/2}``, so two terms in the first derivative
cancel. For independent columns write ``v=l e+h`` with ``h\perp e``.
At fixed ``t`` the available width in ``s`` is ``b(t)=1`` on the
square and ``b(t)=1-t`` on the triangle. The same first primitive yields

```math
\int_0^1 e^{-\|w+th\|^2/2}
 \frac{E(x+lt+mb(t))-E(x+lt)}{m}\,dt .
```

Only ``t`` needs quadrature. This follows the conditional integration
strategy of [Hendriks et al. (2018)](https://arxiv.org/abs/1812.07319)
for lines. The varying width extends it to a triangle. Splitting near
the projected endpoints and closest approach helps resolve narrow peaks.
Comparing two Gauss rules is a convergence check, with no rigorous tail
error bound. In the far Gaussian tail subtract complementary error
functions to avoid subtracting two values close to one.

## Rational quadratic with shape two

Here ``k(z)=(1+\|z\|^2/4)^{-2}``. With ``p=1+\|w\|^2/4``,
differentiate twice to check that

```math
F(y)=\frac{y}{p^{3/2}}\arctan\frac{y}{2\sqrt p},
\qquad F''(y)=(p+y^2/4)^{-2}.
```

For independent columns one can also remove the last numerical integral.
Let ``q=(s,t)``, ``D(q)=1+\|z+su+tv\|^2/4``, and let ``q_0`` be its
unconstrained minimizer with ``D_0=D(q_0)``. Completing the square gives
``(q-q_0)\cdot\nabla D=2(D-D_0)``. Consequently

```math
\nabla\cdot\frac{q-q_0}{2D_0 D(q)}
=\frac{2D-2(D-D_0)}{2D_0 D^2}=D^{-2}.
```

On each edge the outward normal component of ``q-q_0`` is constant.
Parameterize the edge on ``[0,1]``, retaining its length in the normal
factor. Write the denominator there as ``A+B(t-C)^2`` with ``A,B>0``.
The remaining primitive is
``\arctan((t-C)\sqrt{B/A})/\sqrt{AB}``.
Sum the three or four **signed** boundary terms. Near parallelism the
minimizer can be far outside the polygon, so large terms may cancel.

[Longi et al. (2020), supplement, section 2](https://proceedings.mlr.press/v124/longi20a/longi20a-supp.pdf)
give earlier analytic line-pair expressions. The divergence calculation
here explains the polygon implementation. It uses the exponent two at
the cancellation step and does not apply unchanged to arbitrary shape.

# Interval and box integrals

[All derivations](guide.md) · [Matérn mixture](https://github.com/timweiland/FunctionalGPs.jl/blob/5658e358e347cd59e1dda0536ee26800168a5d64/src/specializations/matern/box_mixture.jl) · [Tests](https://github.com/timweiland/FunctionalGPs.jl/blob/5658e358e347cd59e1dda0536ee26800168a5d64/test/functionals/test_matern_box_mixture.jl)

Two uses of separability lead to very different answers. A product kernel
on a Cartesian box factors exactly. An isotropic Matérn in several
dimensions becomes separable **conditional on one shared scale**.

## Two integrations by endpoints

Write ``k(x,y)=g(x-y)``, ``G'=g``, ``H'=G``. On intervals
``A=[a,b]`` and ``B=[c,d]``, integrate first in ``x``, then in ``y``.

```math
\begin{aligned}
K_{A,y}&=G(b-y)-G(a-y),\\
K_{A,B}&=H(b-c)-H(a-c)-H(b-d)+H(a-d).
\end{aligned}
```

The minus signs come from the second argument. Adding an affine function
to ``H`` leaves the pair unchanged. With ``g=1``, take ``H(z)=z^2/2``
and recover ``(b-a)(d-c)``.

For a half-integer Matérn take ``g(z)=e^{-r}P(r)``,
``r=\lambda|z|`` and ``\lambda=\sqrt{2\nu}/\ell``. Set
``Q=\sum_{j=0}^p P^{(j)}`` and ``R=\sum_{j=0}^p(j+1)P^{(j)}`` for a
degree-``p`` polynomial. Since ``Q-Q'=P`` and ``R-R'=Q``, primitives
continuous through the origin are

```math
G(z)=\frac{\operatorname{sgn}z}{\lambda}
       [Q(0)-e^{-r}Q(r)],\qquad
H(z)=\frac{e^{-r}R(r)-R(0)+rQ(0)}{\lambda^2}.
```

For example the exponential kernel on an interval of length ``L`` gives
``2(\lambda L-1+e^{-\lambda L})/\lambda^2`` for its self integral. The
leading small-interval term is ``L^2``. For a tensor product multiply the
one-dimensional answers by Fubini, one factor per coordinate.

## A radial Matérn as one scale integral

Set ``r^2=2\nu\sum_i((x_i-y_i)/\ell_i)^2``. The
[modified Bessel integral, DLMF 10.32.10](https://dlmf.nist.gov/10.32#E10)
with order ``-\nu`` and ``K_{-\nu}=K_\nu`` gives

```math
\frac{2^{1-\nu}}{\Gamma(\nu)}r^\nu K_\nu(r)
=\frac{1}{\Gamma(\nu)}\int_0^\infty
 t^{\nu-1}e^{-t}\exp[-r^2/(4t)]\,dt.
```

The value at zero is one by continuity. This is the scale-mixture
construction of [Tronarp, Karvonen and Särkkä (2018), section II](https://users.aalto.fi/~ssarkka/pub/matern-ssm.pdf)
written using a gamma variable. For fixed ``t`` the exponential is a product
of Gaussians ``g_i(z)=\exp(-q_i^2 z^2)`` with
``q_i=\sqrt{2\nu}/(2\ell_i\sqrt t)``. The endpoint formulas apply using

```math
G_i(z)=\frac{\sqrt{\pi}}{2q_i}\operatorname{erf}(q_i z),\qquad
H_i(z)=zG_i(z)+\frac{e^{-q_i^2z^2}}{2q_i^2}.
```

For each scale, multiply the axis integrals **before** summing over
scales. Independent scales per axis would give a product of Matérns.
The code evaluates equivalent Gaussian moments using the [trapezoidal lag density](radial.md)
and tail or short-interval formulas to reduce cancellation.

## Where the approximation enters

With ``t=e^z`` the weight becomes proportional to ``e^{\nu z-e^z}``.
`MaternBoxMixture` uses a uniform trapezoidal rule on ``[-28,4]``,
halves the endpoint weights and normalizes their sum to one. The work per
entry is proportional to the number of terms times the dimension.

The finite mixture defines a smooth positive semidefinite kernel. Reuse
its nodes and weights for point–point, point–box and box–box blocks. It
has different small-scale regularity from the original Matérn. Increasing
the number of terms refines the grid while the two discarded tails remain.
Unit variance checks normalization alone.

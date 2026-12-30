# Choosing a discrete triangle rule

[All derivations](guide.md) · [Rules](https://github.com/timweiland/FunctionalGPs.jl/blob/314b8dd31cea856cdaf85b44599316ec4189d77b/src/functionals/triangle_rules.jl) · [Rule tests](https://github.com/timweiland/FunctionalGPs.jl/blob/314b8dd31cea856cdaf85b44599316ec4189d77b/test/functionals/test_triangle.jl) · [Selector](https://github.com/timweiland/FunctionalGPs.jl/blob/7e94c2e9fcd7a638ead88841ae3a84a7ed5edb69/src/functionals/matern_triangle.jl) · [Moment checks](https://github.com/timweiland/FunctionalGPs.jl/blob/7e94c2e9fcd7a638ead88841ae3a84a7ed5edb69/test/functionals/test_matern_triangle.jl)

A continuous covariance entry can be evaluated by numerical integration.
A different option is to define the observation itself as a weighted sum.
This note explains the prior error budget used to select that sum for
a radial Matérn with ``\nu=3/2`` or ``5/2``.

## Keep the observation fixed

For a face average ``L`` choose ``Qf=\sum_i w_i f(x_i)`` with positive
weights summing to one. Use the same rule for its mean, every point
cross-covariance and every face pair, including the diagonal.
Then the ideal covariance matrix is positive semidefinite because
``c^\top K c=\operatorname{Var}(\sum_i c_i Q_i f)\ge0``.
Different observations may use different rules.

For a counterexample, take a unit-variance Matérn and a point at the
centroid. Using the centroid rule for the cross-covariance gives one.
Using the continuous average for the face variance gives ``v<1`` since
the kernel is strictly below one away from the diagonal. The resulting
two-by-two determinant is ``v-1<0``.

## The reference error

On the side-one equilateral triangle let ``\mu`` be uniform probability
measure minus the discrete rule. For a centered, unit-variance process
the RMS error of the average on a transformed face is

```math
e(A)^2=\iint k(A(x-y))\,d\mu(x)\,d\mu(y)
=\int |\widehat\mu(\omega)|^2
       \frac{S(A^{-\top}\omega)}{J}\,d\omega .
```

Here ``A`` maps the reference triangle into an orthonormal frame of
the face after scaling coordinates by inverse lengthscale, and
``J=|\det A|``. Translation cancels. The second equality follows by
inserting the stationary spectral representation and changing variables.
See [Rasmussen and Williams, equation 4.15](https://gaussianprocess.org/gpml/chapters/RW4.pdf)
for the Matérn spectrum and [Kanagawa et al. (2018)](https://arxiv.org/abs/1807.02582)
for the connection to kernel quadrature.

Let ``s`` be the largest singular value of ``A``. In angular frequencies
the two-dimensional density is
``S(\omega)=C_\nu(2\nu+\|\omega\|^2)^{-\nu-1}``. Since
``\|A^{-\top}\omega\|\ge\|\omega\|/s``, monotonicity gives

```math
e(A)^2\le\frac{s^2}{J}e(sI)^2 .
```

This explains the shape penalty. For physical vertices ``a,b,c`` the
columns before choosing a planar frame are ``(b-a)/\ell`` and
``(2c-b-a)/(\sqrt3\,\ell)``. Their Gram matrix gives both ``s`` and ``J``.

## Why one constant per rule suffices

After rescaling frequency, the density in ``e(sI)^2/s^{2\nu}`` is
``C_\nu(2\nu s^2+\|\omega\|^2)^{-\nu-1}``. It increases as ``s``
decreases to zero. Thus its limiting integral bounds every scale.
The limit is finite if the rule matches all polynomial moments through
degree ``p=\nu-1/2``. Then ``\widehat\mu(\omega)=O(\|\omega\|^{p+1})``
near zero, making the limiting density times the squared transform
integrable in two dimensions. This excludes the centroid for ``5/2``.

Compute the same limit in position space. Expand the radial Matérn at
zero. Even powers through ``2p`` integrate to zero because in every
monomial at least one argument has degree at most ``p``. The next term
is ``c_m r^m`` for ``m=2\nu``, with
``c_3=\sqrt3`` and ``c_5=-5^{5/2}/45``. The reference domain is bounded,
so the expansion remainder after division by ``s^m`` vanishes uniformly.
This gives the implemented bound

```math
C_Q^2=c_m\iint \|x-y\|^m\,d\mu(x)d\mu(y),\qquad
e(A)\le\frac{s}{\sqrt J}\,s^\nu C_Q .
```

To reproduce the table expand the double moment as ``II-2IQ+QQ``.
The discrete term is a double sum. For the continuous term use the
[six overlap sectors](triangles.md). If ``E(x;a,b)`` denotes the
unit-parameter edge integral of ``\|(1-t)a+tb-x\|^m``, then

```math
II=\frac{24 E(a;b,c)}{(m+2)(m+3)(m+4)} .
```

Indeed each sector supplies a factor two after area normalization and
the radial integral is ``\int_0^1 t^{m+1}(1-t)^2dt``. For ``IQ`` split
the triangle at each node ``x_i`` into three wedges. The wedge opposite
vertex ``j`` has area fraction equal to barycentric coordinate
``\lambda_{ij}``. If its outer edge is ``[a_j,b_j]``, sum
``2w_i\lambda_{ij}E(x_i;a_j,b_j)/(m+2)`` over nodes and edges.
The tests reconstruct these constants numerically. The rounded table
is not an interval-arithmetic certificate.

## Applying the budget

The [Xiao–Gimbutas rules](https://doi.org/10.1016/j.camwa.2009.10.027)
use [data from Gridap](https://github.com/timweiland/FunctionalGPs.jl/blob/314b8dd31cea856cdaf85b44599316ec4189d77b/THIRD_PARTY.md). Check candidates in order
and take the first passing the requested tolerance. If none pass, split
into four similar triangles. Halving the size preserves ``s/\sqrt J``
and multiplies the bound by ``2^{-\nu}``. The RMS of the equal-weight
average of child errors is at most their largest RMS by the triangle
inequality, even if they are correlated. Exhausting the depth limit
raises an error.

**Example.** For a Matérn 5/2 and an equilateral triangle of side one
in lengthscale units, the shape penalty is one. At tolerance ``10^{-3}``
the degree-eight constant ``0.001175`` misses the target and degree ten
passes with ``0.000567``. At half the side length even degree four passes,
since ``0.005298/2^{5/2}\approx0.000937``. This comparison uses the table
for the same rule family at both scales.

Multiply by physical area for an integral and by the prior standard
deviation for a non-unit kernel. Rebuild the rule if the kernel changes.
The budget controls the **prior RMS error of a field average**.
A differentiated observation, an ill-conditioned conditioning problem
or a PDE discretization needs a separate analysis.

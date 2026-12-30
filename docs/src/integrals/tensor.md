# Tensor Matérn on oblique facets

[All derivations](guide.md) · [Simplex moments](https://github.com/timweiland/FunctionalGPs.jl/blob/96846b3d08da1025a33efe6fb5db151893518bcf/src/specializations/tensor_matern/simplex.jl) · [Prism construction](https://github.com/timweiland/FunctionalGPs.jl/blob/542b145c58f25cb74805148093e8cb28d8f2227c/src/specializations/tensor_matern/triangles.jl) · [Line tests](https://github.com/timweiland/FunctionalGPs.jl/blob/96846b3d08da1025a33efe6fb5db151893518bcf/test/kernels/test_tensor_matern_facets.jl) · [Triangle tests](https://github.com/timweiland/FunctionalGPs.jl/blob/542b145c58f25cb74805148093e8cb28d8f2227c/test/kernels/test_tensor_matern_triangles.jl)

A product of scalar Matérns stays tractable even when the observation is
oblique. The useful property is that **each coordinate lag is affine in
the integration parameters**. The domain need not be a Cartesian product.

## Partition at sign changes

Write the unscaled lag as ``b+Lt`` and define
``q_j=\sqrt{2p_j+1}\,|(b+Lt)_j|/\ell_j``. The kernel equals

```math
\exp\left(-\sum_j q_j\right)\prod_j P_{p_j}(q_j).
```

Here ``P_p`` is the half-integer Matérn polynomial
([Rasmussen and Williams, chapter 4](https://gaussianprocess.org/gpml/chapters/RW4.pdf)).
Cut each parameter cell where a lag changes sign. Within each piece
all ``q_j`` are affine. The integrand is now a polynomial times an
exponential of an affine form. Polynomial observation weights multiply
the polynomial. A supported derivative changes the scalar polynomial
and can introduce a sign. Reversing the lag negates an odd derivative.

A segment gives subintervals. A pair of segments or a triangle against
a point gives convex polygons, which can be triangulated. For instance,
a diagonal segment from ``(0,0)`` to ``(1,1)`` against ``(1/4,3/4)``
needs just the cuts ``1/4`` and ``3/4``. In each piece keep the
affine Jacobian and the original [physical measure](guide.md).

## The simplex moment

Let ``\lambda_0,\ldots,\lambda_d`` be barycentric coordinates on the
reference simplex of volume ``1/d!``. Write the affine exponent as
``\sum_i z_i\lambda_i`` using its vertex values. Expand the polynomial
in the Bernstein basis ``B_\alpha=N!\lambda^\alpha/\alpha!`` with
``|\alpha|=N``. Multiplying a degree-``n`` expansion by an affine form
with vertex values ``q_i`` gives the new coefficients

```math
b'_\alpha=\sum_{i:\alpha_i>0}\frac{\alpha_i}{n+1}
                   q_i b_{\alpha-e_i}.
```

This follows by multiplying each basis monomial by ``\lambda_i``.
Taking all ``q_i=1`` raises the degree without changing the polynomial.

For ``r_i=\alpha_i+1`` and ``R=\sum r_i=N+d+1`` define
``M(r)=(R-1)!\exp[z_0^{(r_0)},\ldots,z_d^{(r_d)}]``.
Brackets denote a divided difference with **repeated nodes**, as in
[de Boor (2005), Genocchi–Hermite formula](https://arxiv.org/abs/math/0502036).
The moment used for every piece is

```math
\int_{\Delta_d} B_\alpha(\lambda)e^{\sum_i z_i\lambda_i}\,d\lambda
=\frac{N!}{(N+d)!} M(r).
```

To see the multiplicity factor, the divided difference of the exponential
is its simplex integral in dimension ``R-1``. Group the ``r_i`` barycentric
coordinates attached to node ``z_i``. At group sum ``\lambda_i`` their
volume factor is ``\lambda_i^{r_i-1}/(r_i-1)!``. Multiplying by ``N!``
gives exactly the integrand above. At equal exponents ``M=e^{z_0}``,
which recovers the ordinary Bernstein integral.

### Stable evaluation

For extreme active nodes ``l,h``, the divided difference recurrence gives

```math
M(r)=(R-1)\frac{M(r-e_l)-M(r-e_h)}{z_h-z_l}.
```

For clustered exponents, shift by ``z_l``, expand the exponential and
integrate monomials via ``\int_{\Delta_d}\lambda^\beta=\beta!/(|\beta|+d)!``.
Collecting by total degree yields

```math
M(r)=e^{z_l}\sum_{j\ge0}\frac{h_j}{(R)_j},\qquad
\sum_{j\ge0} h_j u^j=\prod_i(1-(z_i-z_l)u)^{-r_i},
```

where ``(R)_j`` is a rising factorial. The series has nonnegative terms.
The implementation switches to it for spread at most ``R``. This is
numerical evaluation of a closed form with no spatial quadrature.

## Two triangles in three dimensions

The product of two reference triangles has four coordinates, but ``L``
has only three rows. Choose a null vector ``n`` and scale its largest
component in magnitude to ``n_j=1``. For ``g(t)=k(b+Lt)``,

```math
\nabla_t\cdot(n\,t_j\,g)=n_j g+t_j\,\partial_n g=g .
```

The lag is constant in direction ``n``. One can equivalently integrate
along each such line, even at a kernel kink. The boundary consists of six
edge–triangle prisms. The face ``t_j=0`` carries no flux. For every other
face keep the signed normal factor and the affine weight ``t_j``.
On a diagonal reference edge its length ``\sqrt2`` cancels the normal's
``1/\sqrt2``. Split the prisms at the three coordinate sign planes and
tetrahedralize each cell. The same moment now applies with ``d=3``.

This argument also works for parallel triangles. The partition depends on
geometry alone, so a prepared pair can be reused across lengthscales and
supported derivatives. Very thin cells and cancellation of opposite
prism contributions remain floating-point hazards. A [radial Matérn](triangles.md)
uses the same dimension count but a different integration step.

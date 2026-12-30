# Integrated directional derivatives

[All derivations](guide.md) · [Flux formulas](https://github.com/timweiland/FunctionalGPs.jl/blob/6a292faf38ee55049a40c490767d14ce156356f9/src/specializations/matern/triangle_flux.jl) · [Tests](https://github.com/timweiland/FunctionalGPs.jl/blob/6a292faf38ee55049a40c490767d14ce156356f9/test/crosscov/test_matern_triangle_flux.jl)

For a flat triangle ``A`` and constant physical vector ``u`` define
``F_A f=\int_A u^\top\nabla f\,dS``. A unit normal gives normal flux.
A conductivity or a sign can be included in the direction. The default
normal follows the vertex order. Swapping two vertices reverses it.
An explicit direction stays fixed.

Here ``p=1,2`` give Matérn smoothness ``3/2,5/2``, so the first
mean-square derivative exists. Use scaled coordinates
``X=Sx`` with ``S=\operatorname{diag}(\sqrt{2p+1}/\ell_j)``.
The direction becomes ``U=Su`` by the chain rule. Multiply each
integrated side by its physical area divided by its scaled area.
All formulas below use scaled coordinates and a **common radius**
``r=\|X-Y\|``, even when changing the polynomial order.

## One derivative against a point

Write ``U=aN+T`` with ``N`` the scaled face normal and ``T`` tangential.
Anisotropic scaling can give a nonzero ``T`` even for a physical normal.
For the [radial polynomials](radial.md), direct differentiation gives
``k'_p(r)/r=-q_p k_{p-1}(r)`` with ``q_1=1`` and ``q_2=1/3``.
The signed height is constant over a face. With ``X_0\in A`` and
``I_{AY}(k)=\int_A k(\|X-Y\|)\,dS_X`` the normal contribution is

```math
a q_p\,N^\top(Y-X_0)\,I_{AY}(k_{p-1}).
```

Integrate the tangential derivative by parts to get
``\sum_e (T\cdot h_e) I_{eY}(k_p)``, where ``h_e=t_e\times N``
is the outward conormal for oriented unit edge tangent ``t_e``.
For an isotropic normal flux the point covariance vanishes in the plane.

## Two normal derivatives

Let ``H`` be the lag Hessian. The mixed derivative matrix is ``-H``
because the second argument enters with a minus sign. Expanding the cross
products in an orthonormal basis gives

```math
N^\top H M=(N\cdot M)\Delta k_p-
\sum_{j=1}^3(e_j\times N)^\top H(e_j\times M).
```

Both cross products are tangent to their faces. Integrate each by parts.
The identity ``(e_j\times N)\cdot h_e=-e_j\cdot t_e`` on both sides
turns the contracted boundary factors into ``t_e\cdot t_f``. Writing
``I_{AB}`` for the double integral, the scaled unit-normal result is

```math
(N\cdot M)I_{AB}(-\Delta k_p)
-\sum_{e\subset\partial A,\,f\subset\partial B}
 (t_e\cdot t_f)I_{ef}(k_p).
```

Use ``\Delta k=k''+2k'/r`` in three dimensions. Substitution yields
``-\Delta k_1=4k_0-k_1`` and ``-\Delta k_2=2k_1-k_2``. Thus two
[triangle pairs](triangles.md) and nine [segment pairs](radial.md)
suffice for the normal term. Multiply by the normal coefficients from
both directions. The normal term can be nonzero even on perpendicular
faces because the edge sum remains.

## Mixed directions and self terms

Two tangent components contribute edge pairs weighted by the two conormal
projections. For a tangent–normal term, first reduce the tangent side to
an edge with unit tangent ``t``. If ``t\cdot M=0`` the height over the
other plane stays constant and one uses an edge–triangle value integral.
Otherwise write ``M=t/(M\cdot t)+V`` with ``V`` tangent to the second
face. Stationarity gives ``\partial_{Y,t}k=-\partial_{X,t}k``. Integration
along the first edge therefore gives the start value minus the end value
divided by ``M\cdot t``. The remaining tangent term reduces to edges.
For small nonzero denominators the code can integrate along the edge directly.

For coincident triangles reuse the [overlap sectors](triangles.md).
Let the lag be ``t w`` and put ``r=\|w\|``, ``C=U^\top V`` and
``B=(U^\top w)(V^\top w)`` for the two scaled directions. Differentiating
the radial gradient gives the two mixed kernels along that ray,

```math
e^{-tr}(C-tB/r),\qquad
e^{-tr}\big[C(1+tr)-t^2B\big]/3 .
```

Multiply by ``t(1-t)^2`` and integrate in ``t`` using exponential
moments. This avoids subtracting two large boundary sums. The flux code
uses a chosen Gauss order on the remaining panels. Check convergence
separately from the scalar triangle-pair tolerance.

The tangential integration by parts is related to the surface-curl
regularization in [Betcke, Scroggs and Śmigaj, p. 14](https://www.mscroggs.co.uk/papers/2020-productalgebras.pdf#page=14).
The Matérn identities and the edge terms for open faces are derived here.

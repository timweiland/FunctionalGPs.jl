# Kernel integrals

**What is still being integrated numerically?** Start with the two observations,
then check the kernel. A segment against another segment has two scalar
parameters. For a tensor Matérn both disappear. For a radial Matérn the
same geometry usually leaves a handful of one-dimensional integrals.

## Find a derivation

| Observation or method | What remains to evaluate | Review |
|:--|:--|:--|
| [Intervals and separable boxes](boxes.md) | Endpoint differences and products | [Interval code](https://github.com/timweiland/FunctionalGPs.jl/blob/904cce68b7af0807a9646334f6508c52db8e3caa/src/specializations/matern/integration.jl) |
| [Radial Matérn boxes](boxes.md) | A positive finite sum approximates one continuous scale integral | [#66](https://github.com/timweiland/FunctionalGPs.jl/pull/66) |
| [Gaussian and rational quadratic](smooth.md) | Error functions and arctangents. General Gaussian pairs and triangles retain one numerical variable | [#62](https://github.com/timweiland/FunctionalGPs.jl/pull/62) |
| [Compact polynomial kernels](compact.md) | Piecewise elementary primitives, including support crossings | [#64](https://github.com/timweiland/FunctionalGPs.jl/pull/64) |
| [Tensor Matérn on oblique facets](tensor.md) | Exponential divided differences on simplices, including 3D triangle pairs | [#59](https://github.com/timweiland/FunctionalGPs.jl/pull/59), [#63](https://github.com/timweiland/FunctionalGPs.jl/pull/63) |
| [Radial Matérn on lines and planes](radial.md) | Collinear moments or one-dimensional rules, with a nested fallback | [#57](https://github.com/timweiland/FunctionalGPs.jl/pull/57) |
| [Radial Matérn triangle pairs](triangles.md) | One-dimensional edge or sector rules with a truncation budget | [#60](https://github.com/timweiland/FunctionalGPs.jl/pull/60) |
| [Integrated directional derivatives](flux.md) | Weighted combinations of value integrals and special self terms | [#65](https://github.com/timweiland/FunctionalGPs.jl/pull/65) |
| [Choosing a discrete triangle rule](rules.md) | A fixed weighted sum per observation | [#58](https://github.com/timweiland/FunctionalGPs.jl/pull/58), [#61](https://github.com/timweiland/FunctionalGPs.jl/pull/61) |

The review links identify the implementations discussed here. Availability
depends on the package revision. The [functional interface](../api/functionals.md)
and [facet composition tests](https://github.com/timweiland/FunctionalGPs.jl/blob/3e375420b6bcf6107723a896468c060c0d3928c2/test/functionals/test_facet_integrals.jl)
show how the pieces fit together ([#67](https://github.com/timweiland/FunctionalGPs.jl/pull/67)).

## From observations to covariance

For a mean-square continuous field on compact sets let
``L_A f=\int_A w_A(x)f(x)\,d\sigma_A(x)``, with bounded real weights.
Linearity and Fubini give

```math
\operatorname{Cov}(L_A f,L_B f)=
\int_A\int_B w_A(x)w_B(y) k(x,y)\,d\sigma_B(y)\,d\sigma_A(x).
```

A point replaces one measure by a unit mass. A derivative acts on
the corresponding kernel argument when that mean-square derivative exists.
In `P(L(k))` the rows belong to `P`, the columns to `L`. To condition on
`L` one also needs `L(L(k))`. A point formula by itself is insufficient.

### Physical measure

Parameterize a segment by ``a+t(b-a)`` on the unit interval. Its Jacobian
is the physical length. For a triangle set ``U=[b-a,c-a]`` and use
``a+U(s,t)^\top`` on ``\Delta=\{s,t\ge0,\ s+t\le1\}``. Its Jacobian is
``\sqrt{\det(U^\top U)}=2|A|`` because the reference triangle has area
one half. Multiply the Jacobians for a pair. For averages divide by the
physical measures. Scaling a lag by lengthscales changes the kernel argument
and leaves these physical factors alone.

**Quick check.** With a constant unit kernel, a segment of length 3
against a triangle of area 2 gives 6. Two averages give 1. This catches
missing Jacobians before comparing special functions.

### Three different accuracy questions

1. A **closed form** eliminates spatial quadrature. Its numerical evaluation
   can still lose digits, especially when subtracting close endpoints.
2. An **exact reduction** can leave a continuous integral. Error in the
   final rule affects the computed covariance entry.
3. A **discrete observation** or a **finite kernel mixture** changes a
   mathematical object. Reuse it across all blocks for a consistent joint GP.
   [The error note](rules.md) gives a two-variable counterexample.

## Citing a calculation

Cite the note and section you used alongside the primary sources linked
at the relevant step. For example, cite “Radial Matérn triangle pairs,
Coincident triangles” for the overlap formula. This BibTeX entry points
to the [first edition of these notes](https://github.com/timweiland/FunctionalGPs.jl/tree/c451cae4e99c5b209a03a3d610285577c79e159d/docs/src/integrals).

```bibtex
@misc{functionalgps_integrals_2026,
  author = {{FunctionalGPs.jl contributors}},
  title  = {Kernel integrals in {FunctionalGPs.jl}},
  year   = {2026},
  note   = {Mathematical notes, revision c451cae},
  url    = {https://github.com/timweiland/FunctionalGPs.jl/tree/c451cae4e99c5b209a03a3d610285577c79e159d/docs/src/integrals}
}
```

For later revisions, use the corresponding commit and year. On GitHub,
press `y` on a source page to pin its URL. The code and test links above
also point to specific revisions.

For general GP background see [Rasmussen and Williams, chapter 4](https://gaussianprocess.org/gpml/chapters/RW4.pdf).
[Longi et al. (2020)](https://proceedings.mlr.press/v124/longi20a.html)
discuss line observations in spatial GPs. Each note links to the relevant
prior work and derives the formulas in the implementation’s conventions.

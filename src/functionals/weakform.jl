export weakform

"""
    weakform(a, l, V) -> L, b

Use a Gridap test space `V` to build one linear observation per free test
function `vᵢ`, in Gridap's assembly order. The equation for row `i` is
`a(u, vᵢ) = l(vᵢ)`. Return the functional `L` on the continuous scalar
field `u` and the load vector `b`, leaving conditioning to the caller.
Load Gridap to activate this method.

Use Gridap's integral notation in the bilinear form `a(u, v)` and the
linear load `l(v)`. The trial field supports values and physical first
derivatives with fixed real coefficients. Volume, boundary and interior
facet terms use the quadrature rules in the form. Both traces of the GP
refer to the same field. Discontinuous test functions are supported.

The sparse maps in `L` describe fixed quadrature sums with `Float64`
points and weights. Constructing them does not evaluate a kernel.
For standard nodal spaces, `get_coordinates(L)` returns physical
locations of the free test degrees of freedom.

The test space must have free degrees of freedom and the assembled form
must have a nonzero trial contribution. Dirichlet tags on `V` constrain
the tests only. Apply boundary observations to the GP separately or
include boundary terms in the form.
"""
function weakform end

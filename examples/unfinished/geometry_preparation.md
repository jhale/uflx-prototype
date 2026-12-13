# Differentiating on fixed domains

**Which data are held fixed?** The expression answers the question for form
arguments. The finite element space answers it for coefficient data. A map
answers it for the evaluation point.

The implementation follows [Ham, Mitchell, Paganini and Wechsung,
equation (6)](https://doi.org/10.1007/s00158-019-02281-z). Pull the
integrand and its measure back to a fixed reference domain. Then take
the ordinary Gâteaux derivative with respect to the coordinate field.

During geometry preparation (D22), every varying quantity must become
an operand or have an explicit rule exposing its variation. The remaining
domains and coefficient spaces must be fixed, possibly through a declared
reference identification. D23 rejects unresolved dependencies.

## Scope comes first

Consider the surface Dirichlet form
$R_x(v)=\int_{M_x}\nabla_M u\cdot\nabla_M v\,dS$.
Write $A_x$ for surface area and fix the reference coefficients of $u,p$.
Under uniform dilation of a two-dimensional surface, the two inverse length
factors from the gradients cancel the area scaling. Consequently

$$
(D_xR_x[x])(A_xp)=0,\qquad
D_x\big(R_x(A_xp)\big)[x]=2 A_x R_x(p).
$$

These are different expressions even on one smooth cell. The first
application supplies a value outside the derivative. The second application
is part of its body.

The standard lowering recipe resolves applications and derivatives
together, from the inside out. This places applications in the derivative
body before differentiation and applications of the result afterwards.
The standalone application pass can still use ST17 when the argument
spaces are independent of the derivative variables. Otherwise it keeps
the application intact. Renaming a coordinate variable could change the
test space and invalidate the supplied argument.

## A product of charts is a chart

For each ordered tuple of cell maps $C_i$, use the reference product
with projections $\pi_i$. The coordinates and density are

$$
C=(C_1\circ\pi_1,\ldots,C_n\circ\pi_n),\qquad
\rho=\prod_i (\rho_{C_i}\circ\pi_i).
$$

The density follows from the block diagonal metric. Apply the usual
change of variables to each term and sum. Each **occurrence** has a
projection, even when two factors are the same mesh. Ordinary product
and chain rules now see every variation of the kernel and the measure.
There is no derivative rule specific to a double integral.

The existing integral expansion takes the varying coordinates into
account during D22. It expands a full product integral only when the
product depends on one of those coordinates. Ordinary fixed products
retain their original representation. Nested groups keep their structure,
and a fixed coordinate factor contributes its own reference coordinates
with unit weight.

This rule currently covers pointwise coordinate kernels. A general
finite element field on the product needs an explicit rule identifying
its reference coefficients on each ordered tuple of cells. Partial
integration would also need to preserve the unintegrated evaluation sites.

## Evaluation has two operands

For a fixed source and target and a moving map with position $a$, use

$$
D[f(a)] = (Df)(a) + (\nabla f)(a)\,Da .
$$

The contraction uses the last axis of the gradient. Both terms use the
same evaluation point. The first varies the field at fixed target
coordinates. The second moves the read. A transported finite element
field already expressed on its reference cell is read at a fixed
reference point. Adding another physical transport term there would
double-count motion.

## What should be an operand?

The same pull-back participates in several operations. Each one needs
a precise account of which inputs it reads.

| Operation on `pull_back(u, domain_map(P, a, Q))` | What it sees |
| --- | --- |
| Construction and capture checks | The field, the whole map, and their spaces and domains |
| Ordinary value substitution (SB22) | The field |
| Substitution at a differentiation point | The field and the position, with source and target fixed |
| Directional derivative | The field contribution and the position contribution, each when active |

The differential needs every operand read at the point, even when its
tangent is never requested. For example, a conditional reads the predicate
at the point and differentiates the branches. A discrete selector can
change the chosen component without having a derivative. Only the local
rule decides which tangents it needs.

For most nodes the only declaration is `value_fields`. Occurrence and
substitution both ask for `operand_fields(fixed_geometry=...)`, which
defaults to those fields. Four nodes extend the default.

* `Indexed` exposes selectors for substitution and `Zero` exposes the
  indices of a zero family. They do so even with fixed geometry.
* `PullBack` exposes its map when the map targets the whole field domain
  and geometry may vary. `DomainMap` then exposes its parameterisation.

The initial D22 check uses the fixed-geometry boundary so it can find
hidden geometry. Dependency checks, point substitution and the final D23
check use the wider boundary. A factorwise map still needs a rule lifting
its velocity to the full product.

The `commuting` tuple records a separate mathematical fact. Consider
`conditional(p, F, F / c)` for a form `F`. Application supplies arguments
to both copies of `F` and leaves `p` and `c` alone. Differentiation evaluates
`p` at the supplied point and may require the derivative of `c`. Neither
operation follows every input in the same way. Nodes opt into the shared
commuting rule only where it applies.

### Comparison with UFL

UFL already has an operand graph and operator-specific differentiation.
For example, the [UFL conditional rule](https://github.com/FEniCS/ufl/blob/2026.3.0/ufl/algorithms/apply_derivatives.py#L692-L704)
requests only the branch derivatives. UFL also
[prepares geometry before applying coordinate derivatives](https://github.com/FEniCS/ufl/blob/2026.3.0/ufl/algorithms/compute_form_data.py#L164-L220).
The additional requirement here is to expose the position in an explicit
map without changing the general substitution contract. A UFL operator
with field and position as ordinary operands could use the same chain rule.

## Reproduce

Run from the repository root with the project environment active.

```sh
python examples/unfinished/language_probes.py
python -m pytest -n0 test/uflx/test_differential_operands.py examples/unfinished/test_geometry_preparation.py
```

The surface adjoint, pair interaction and moving observation all use
ordinary `lower`. The independent mixed Newton probe still fails during
construction of `linearize` with a tuple of variables. The tests use the
interpreter only to evaluate the resulting expressions. The finite difference
compares derivatives of the same quadrature sum, so it tests the symbolic
transformation independently of quadrature accuracy. The sensor stays
inside one cell. Changes in cell membership and topology are outside the
experiment.

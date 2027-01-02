Python API
==========

Core language
-------------

``uflx.analysis``
~~~~~~~~~~~~~~~~~

.. automodule:: uflx.analysis
   :members:

``uflx.arithmetic``
~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx.arithmetic
   :members:
   :undoc-members:

``uflx.calculus``
~~~~~~~~~~~~~~~~~

.. automodule:: uflx.calculus
   :members:
   :undoc-members:

``uflx.domains``
~~~~~~~~~~~~~~~~

A named domain has an intrinsic dimension and an ambient space. For example,
a surface in three dimensions has two independent directions at each point.
Its boundary is a curve in the same ambient space.

.. code-block:: python

   from uflx import domains, forms, spaces

   R3 = spaces.euclidean_space(3)
   surface = domains.domain("Ω", 2, R3)
   boundary = domains.facet("Γ", surface)

   assert boundary.dimension == 1
   assert boundary.ambient is R3

   V = spaces.function_space("V", surface, spaces.euclidean_space())
   W = spaces.tensor_product_space(V, R3)
   w = forms.variable("w", W)

   assert w.domain is surface
   assert w.value_shape == (3,)

The ambient space must be a real vector space of fixed dimension. Here
the same space also supplies the three components of the field ``w``.

.. automodule:: uflx.domains
   :members:
   :undoc-members:

``uflx.spaces``
~~~~~~~~~~~~~~~

Pass one extent per axis to ``euclidean_space``. With no arguments you get
the scalar space. A single zero gives the zero-dimensional space, whose
only point can serve as the source of an explicit sampling map.

.. code-block:: python

   from uflx import spaces

   R = spaces.euclidean_space()
   R3 = spaces.euclidean_space(3)
   M = spaces.euclidean_space(3, 3)
   C3 = spaces.euclidean_space(3, scalar_type="complex")
   point = spaces.euclidean_space(0)

   shape = (3, 3)
   assert spaces.euclidean_space(*shape) is M

Real spaces of fixed shape can serve as coordinate domains. Complex
spaces and spaces with runtime extents can supply parameters and field values.

Use ``linear_map_space(V, W)`` to declare a linear map from V to W before
choosing its formula. For example, a map from three inputs to two outputs
can later be realised by multiplication with a matrix.

.. code-block:: python

   from uflx import forms, geometry, optimisation, passes, spaces, tensors

   V = spaces.euclidean_space(3)
   W = spaces.euclidean_space(2)
   T = forms.variable("T", spaces.linear_map_space(V, W))
   x = forms.variable("x", V)
   evaluate = forms.operator(forms.apply(T, x), T)

   A = forms.variable("A", spaces.euclidean_space(2, 3))
   multiply = forms.as_operator(A, V)
   assert passes.expand_applications(forms.apply(evaluate, multiply)) is A @ x
   assert optimisation.lower_optimised(tensors.tensor(multiply)) is A

The source and target share a scalar type. A tuple source describes one
mixed argument. For a map-valued target its arguments come first, just as
for nested explicit operators. UFLx checks linearity in every open slot
when supplying an explicit operator. A fixed parameter can enter nonlinearly.

The input space determines which trailing axes to contract. For example,
a fourth-order tensor can act on a second-order tensor by summing over
its last two axes. The first two axes give the shape of the result.

.. code-block:: python

   from uflx import forms, optimisation, spaces, tensors

   X = spaces.euclidean_space(3, 3)
   C = forms.variable("C", spaces.euclidean_space(3, 3, 3, 3))
   A = forms.as_operator(C, X)
   assert optimisation.lower_optimised(tensors.tensor(A)) is C

In small-strain elasticity the strain and stress are symmetric. A stiffness
tensor with the usual minor symmetries annihilates skew tensors, so its
action on all nine components is singular. In three dimensions choose six
orthonormal basis tensors for the symmetric subspace. Normalising the shear
tensors gives Mandel coordinates, in which the Frobenius inner product
is the ordinary dot product.

.. code-block:: python

   import numpy as np
   from uflx import forms, spaces, tensors
   from uflx_extensions import literals, symmetry

   B = symmetry.symmetry_basis((3, 3), [((1, 0), 1)])
   B = B / np.linalg.norm(B, axis=(1, 2), keepdims=True)

   X = spaces.euclidean_space(6)
   expand = forms.as_operator(literals.array(B.transpose(1, 2, 0)), X)
   S = spaces.image(expand)
   elasticity = forms.variable("C", spaces.linear_map_space(S, S))
   compliance = forms.inverse(elasticity)

   strain = forms.variable("strain", S)
   stress = forms.apply(elasticity, strain)
   assert strain.value_shape == stress.value_shape == (3, 3)
   assert tensors.tensor(compliance).value_shape == (6, 6)

The space remembers the expansion from six coordinates to a symmetric
tensor. To recover coordinates UFLx uses the left inverse of the expansion,
so an unnormalised real basis also works. Its columns must be independent.
An explicit operator returns the components of its expression. To work
in independent coordinates, compose it with the expansion on the input
and the coordinate map on the output. The result must lie in the image
of the expansion.

.. code-block:: python

   A = forms.operator(strain + strain, strain)
   C = spaces.coordinates(S)
   A_hat = forms.compose(C, forms.compose(A, expand))

   assert tensors.tensor(A).value_shape == (3, 3, 6)
   assert tensors.tensor(A_hat).value_shape == (6, 6)
   assert forms.inverse(A_hat).argument_spaces == (X,)

For a multilinear operator, ``tensors.tensor`` applies the operator to the
basis of each fixed-size argument. The output coordinate axes
come first, followed by the input axes in slot order. For mixed arguments,
use ``analysis.extract_blocks``, which places slot axes first in each block.

An inverse exchanges the two groups of axes. The source and target must
have the same number of scalar components. Invertibility is assumed.
The inverse is an ordinary operator that can be composed or applied
before a concrete tensor is supplied.

.. code-block:: python

   from uflx import binding, forms, optimisation, spaces, tensors

   X = spaces.euclidean_space(2)
   T = forms.variable("T", spaces.linear_map_space(X, X))
   b = forms.variable("b", X)

   solution = forms.apply(forms.inverse(T), b)

   M = forms.variable("M", spaces.euclidean_space(2, 2))
   u = binding.replace(solution, {T: forms.as_operator(M, X)})
   assert optimisation.lower_optimised(u) == optimisation.lower_optimised(tensors.inverse(M) @ b)

Both ``forms.inverse`` and ``tensors.inverse`` construct the same ``Inverse``
node. For a map from X to Y, its inverse takes an argument in Y and returns
a value in X. Substitution can therefore replace T before choosing coordinates.
An inverse between function spaces stays symbolic and does not run a solver.

When expanding an application of a finite-dimensional inverse, UFLx uses
row-major coordinates. For example, the
symmetric elasticity operator above requires a 6 by 6 inverse. UFLx can
represent this symbolically. FFCx currently expands explicit inverses
only up to 3 by 3.

For a matrix field ``J``, use ``tensors.inverse(J)`` for pointwise inversion.
A tall real matrix gives the left pseudoinverse under the full-column-rank
assumption.

For a real field space V, ``dual_space(V)`` is
``linear_map_space(V, euclidean_space())``. Over complex scalars UFLx uses the
antidual, so the source is the conjugate space. UFLx identifies the
double dual with the original space.

A function space specifies a domain and the space of values at each
point. Its values can themselves be the image of an expansion. For example,
a symmetric tensor field has three independent components at each point
in two dimensions. Declaring the field leaves its spatial basis open.

.. code-block:: python

   from uflx import domains, forms, spaces, tensors

   D = domains.domain("D", 2, spaces.euclidean_space(2))
   c = forms.variable("c", spaces.euclidean_space(3))
   row0 = tensors.tensor((c[0], c[1]))
   row1 = tensors.tensor((c[1], c[2]))
   E = forms.operator(tensors.tensor((row0, row1)), c)

   S = spaces.image(E)
   V = spaces.function_space("stress", D, S)
   assert V.values is S
   assert V.value_shape == (2, 2)

   # Six spatial basis functions with three coefficients each.
   W = spaces.function_space("basis", D, spaces.euclidean_space(6))
   phi = forms.variable("phi", W)
   d = forms.variable("d", spaces.euclidean_space(6, 3))
   i = tensors.index("i")

   field = tensors.index_sum(phi[i] * forms.apply(E, d[i]), i)
   B = forms.operator(field, d)
   Vh = spaces.image(B)
   assert Vh.domain is D
   assert spaces.expansion(Vh).argument_spaces == (d.space,)

The image of B is a space of fields with eighteen independent degrees of
freedom. Its domain comes from the expansion. A constant field is a function
whose point argument is unused. Restrict it to the domain before binding
its scalar coefficient. A scalar on its own cannot fill a field slot.

.. code-block:: python

   from uflx import calculus, domains, forms, spaces

   D = domains.domain("interval", 1, spaces.euclidean_space(1))
   R = spaces.euclidean_space()
   V = spaces.function_space("V", D, R)
   c = forms.variable("c", R)
   x = forms.variable("x", D.ambient)
   constant = calculus.restrict(forms.operator(c, x), D)
   P0 = spaces.image(forms.operator(constant, c))

   assert P0.domain is D
   assert spaces.expansion(V).argument_spaces == (V,)
   assert spaces.expansion(P0).argument_spaces == (R,)

An expansion acts once. Its argument may itself be a field. Use
``forms.compose(a, E, E)`` to apply the same expansion to two independent
slots. A tuple of operators supplies the members of one mixed slot.

.. automodule:: uflx.spaces
   :members:
   :undoc-members:

``uflx.forms``
~~~~~~~~~~~~~~

A variable names a member of a space. An operator binds variables in an
expression. Use ``apply`` to supply some or all arguments. For example,
fix the first argument of a product and then supply the second.

.. code-block:: python

   from uflx import forms, nodes, passes, spaces

   R = spaces.euclidean_space()
   x = forms.variable("x", R)
   y = forms.variable("y", R)
   product = forms.operator(x * y, x, y)

   times_x = forms.apply(product, x)
   result = forms.apply(times_x, x)
   assert isinstance(result, nodes.Application)
   assert result.operator is product
   assert result.arguments == (x, x)
   assert passes.expand_applications(result) is x * x

When a field has no open operator arguments, ``forms.apply(u, p)`` evaluates
it at a point. The result is an ``Application`` with the field's value shape
and no spatial domain. On a surface, supply the ambient coordinates of the
point. Evaluation distributes through pointwise algebra during expansion.

.. code-block:: python

   from uflx import calculus, domains, forms, nodes, passes, spaces

   plane = spaces.euclidean_space(2)
   D = domains.domain("D", 2, plane)
   V = spaces.function_space("V", D, spaces.euclidean_space())
   u = forms.variable("u", V)
   p = forms.variable("p", plane)

   value = forms.apply(u, p)
   assert isinstance(value, nodes.Application)
   assert value.domain is None
   assert passes.expand_applications(forms.apply(u * u, p)) is value * value

   A = forms.variable("A", spaces.linear_map_space(V, V))
   field = forms.apply(A, u)
   assert forms.apply(field, p).operator is field

Evaluation is linear in the field at a fixed point. If both vary, the
variation of :math:`u(p)` is :math:`(\delta u)(p) + Du(p)\,\delta p`.
To fix the first coordinate of a field ``f`` on a product of two lines,
compose with the map that leaves the second coordinate free.

.. code-block:: python

   from uflx import calculus, tensors

   line = spaces.euclidean_space(1)
   W = spaces.function_space("W", (line, line), spaces.euclidean_space())
   f = forms.variable("f", W)
   a = forms.variable("a", spaces.euclidean_space())
   t = calculus.coordinate(line)[0]
   section = forms.compose(f, tensors.tensor((a, t)))
   assert section.domain == line

For a field :math:`u` on :math:`D` and coordinates :math:`F: K \to D`,
``forms.compose(u, F)`` represents :math:`u \circ F` on :math:`K`.
The spatial argument stays implicit, so composition adds no operator slots.
Evaluation at a point gives :math:`u(F(p))`.

.. code-block:: python

   from uflx import optimisation

   K = domains.domain("K", 2, plane)
   F = forms.variable("F", spaces.function_space("X", K, plane))

   field = forms.compose(u, F)
   assert field.domain is K
   assert field.argument_spaces == ()
   value = forms.apply(field, p)
   assert passes.expand_applications(value) is forms.apply(u, forms.apply(F, p))

   parent_gradient = forms.compose(calculus.gradient(u), F)
   chain = parent_gradient @ calculus.gradient(F)
   assert optimisation.lower_optimised(calculus.gradient(field)) is optimisation.lower_optimised(chain)

An ordinary function of ambient coordinates can also be composed with a
field. The result lives on the inner field's domain. Composing with its
coordinate map is equivalent to restricting the function to that domain.

.. code-block:: python

   x = forms.variable("x", plane)
   product = forms.operator(x[0] * x[1], x)
   h = forms.compose(product, F)
   assert h.domain == K
   assert h.argument_spaces == ()
   assert forms.compose(product, calculus.coordinate(K)) == calculus.restrict(product, K)

For a curve in the plane, the parent gradient has two components.
The derivative along the curve has one component, obtained by contracting
the parent gradient with the tangent. Composition itself leaves the field's
components unchanged.

For an operator ``a``, ``a.opened.arguments`` retains the full argument tree.
``a.opened.slots`` lists the underlying variables within each explicit slot.
For example, the declarations ``((v, q), r), u`` give two groups
``((v, q, r), (u,))`` in the opened operator. ``a.bound()`` combines the groups
into one tuple in declaration order.

.. automodule:: uflx.forms
   :members:
   :undoc-members:

``uflx.geometry``
~~~~~~~~~~~~~~~~~

.. automodule:: uflx.geometry
   :members:
   :undoc-members:

Physical fields from reference fields
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Let :math:`F:K\to D` parametrise a surface and let :math:`G:D\to K`
give its inverse coordinates. For a scalar field, the physical value at
:math:`x` is :math:`\hat u(G(x))`.

.. code-block:: python

   from uflx import calculus, domains, forms, geometry, spaces

   plane = spaces.euclidean_space(2)
   K = domains.domain("K", 2, plane)
   D = domains.domain("surface", 2, spaces.euclidean_space(3))
   F = forms.variable("F", spaces.function_space("X", K, D.ambient))
   G = forms.variable("G", spaces.function_space("Y", D, plane))

   V = spaces.function_space("V", K, spaces.euclidean_space())
   u_hat = forms.variable("u_hat", V)
   u = forms.compose(u_hat, G)
   assert u.domain == D

For a flux, the contravariant Piola transformation gives three physical
components at each reference point. A local integral on ``K`` can use
these components directly. Only the expression on ``D`` needs ``G``.

.. code-block:: python

   W = spaces.function_space("W", K, plane)
   q_hat = forms.variable("q_hat", W)
   J = calculus.gradient(F)
   local = geometry.transform_components(q_hat, geometry.contravariant_piola, J)
   assert local.domain == K
   assert local.value_shape == (3,)

   q = forms.compose(local, G)
   E = forms.operator(q, q_hat)
   flux_space = spaces.image(E)
   assert flux_space.domain == D
   assert spaces.expansion(flux_space) is E

The caller supplies the inverse relationship between ``F`` and ``G``.
UFLx treats them as independent fields. Differentiating with respect to
``F`` holds ``G`` fixed unless its dependence is expressed explicitly.
The component formula gives a tangential flux. UFLx checks argument
shapes and domains but does not prove that arbitrary inputs are tangent.

Two local fields on an interior facet
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a physical field on a region ``D``, the facet ``domains.facet("F", D, D)``
has two incident sides. The local problem uses one independent field per
side. Group them into a single operator argument. The two entries may share
the same reference space and still vary independently.

.. code-block:: python

   from uflx import analysis, calculus, domains, forms, geometry, spaces, tensors
   from uflx.arithmetic import num

   plane = spaces.euclidean_space(2)
   K = domains.domain("K", 2, plane)
   E = domains.domain("E", 1, spaces.euclidean_space(1))

   V = spaces.function_space("V", K, spaces.euclidean_space())
   X = spaces.function_space("X", K, plane)
   u = forms.variable("u", (V, V))
   v = forms.variable("v", (V, V))
   F = forms.variable("F", (X, X))

The common parameter runs along the two reference edges in opposite
directions. Each coordinate field maps its edge to the same physical
point. The caller supplies this geometric correspondence.

.. code-block:: python

   t = calculus.coordinate(E)[0]
   plus = tensors.tensor((t, num(0)))
   minus = tensors.tensor((num(1) - t, num(0)))

   jump_u = forms.compose(u[0], plus) - forms.compose(u[1], minus)
   jump_v = forms.compose(v[0], plus) - forms.compose(v[1], minus)

   edge = forms.compose(F[0], plus)
   ds = geometry.density(edge)
   penalty = calculus.integral(jump_u * jump_v * ds, E)
   a = forms.operator(penalty, v, u)

   assert a.argument_spaces == ((V, V), (V, V))
   analysis.check_multilinear(a)

The first side supplies the length measure once. For a flux term, use
``geometry.conormal(F[1], minus, n)`` with the outward reference normal
``n`` of the second side. The result is a field on ``E``. The number of
cells in the global mesh does not enter the local signature.

``uflx.tensors``
~~~~~~~~~~~~~~~~

.. automodule:: uflx.tensors
   :members:
   :undoc-members:

``uflx.types``
~~~~~~~~~~~~~~

.. automodule:: uflx.types

``uflx.protocols``
~~~~~~~~~~~~~~~~~~

.. automodule:: uflx.protocols
   :members:
   :show-inheritance:

``uflx.utilities``
~~~~~~~~~~~~~~~~~~

.. automodule:: uflx.utilities
   :members: tree, labels, space_label

Rewriting and lowering
----------------------

Choosing an operation
~~~~~~~~~~~~~~~~~~~~~

Every function in ``uflx.algorithms``, ``uflx.analysis``, ``uflx.binding`` and
``uflx.optimisation`` has two self-contained examples. The examples use
``==`` to check the structure of a symbolic result.

* **Inspect an expression.** Use :func:`~uflx.algorithms.walk` to visit
  distinct nodes or :func:`~uflx.algorithms.analyse` to compute a result
  for each node from its operands.
* **Apply a rule.** Use :func:`~uflx.algorithms.top_down` to skip selected
  subtrees. Return ``None`` to descend or an expression to stop at that node.
  Use :func:`~uflx.algorithms.bottom_up` to transform operands first or
  :func:`~uflx.algorithms.rewrite` to check and visit replacements too.
  All three follow value operands, including form bodies but excluding
  argument declarations.
* **Work with bound names.** Use ``is`` to compare expressions up to renaming of
  bound variables. Use :func:`~uflx.binding.occurs`
  and :func:`~uflx.binding.replace` to include spaces and domains, or
  :func:`~uflx.binding.free_variables` and :func:`~uflx.binding.value_substitution`
  to keep them fixed. Build ``at = value_substitution(points)`` once and use
  ``at(e)`` for each expression to share the work on common operands.
* **Reduce arithmetic.** Start with :func:`~uflx.optimisation.reduce_tensors`
  to keep scalar arithmetic intact. Use :func:`~uflx.optimisation.simplify`
  for identities or :func:`~uflx.optimisation.optimise` when rounding may change.
* **Analyse an operator.** Use :func:`~uflx.analysis.check_multilinear` to
  check its argument slots and :func:`~uflx.analysis.extract_blocks` to
  obtain array blocks for each combination of mixed components.
* **Group finite sums.** Use :func:`~uflx.analysis.group_reductions` to
  combine sums with the same bounds in a linear combination.
* **Estimate polynomial degree.** Use :func:`~uflx.analysis.degree` for
  total and directional bounds on a Cartesian integrand.
* **Lower a form.** Choose :func:`~uflx.passes.lower` to preserve explicit
  arithmetic or :func:`~uflx.optimisation.lower_optimised` to optimise as well.

``uflx.algorithms``
~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx.algorithms
   :members:
   :undoc-members:

``uflx.binding``
~~~~~~~~~~~~~~~~

.. automodule:: uflx.binding
   :members:
   :undoc-members:

``uflx.passes``
~~~~~~~~~~~~~~~

.. automodule:: uflx.passes
   :members:
   :undoc-members:

``uflx.optimisation``
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx.optimisation
   :members:
   :undoc-members:

Basix integration
-----------------

``uflx_basix.cells``
~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_basix.cells
   :members:
   :undoc-members:

``uflx_basix.spaces``
~~~~~~~~~~~~~~~~~~~~~

The examples use ``from uflx_basix import spaces as basix_spaces`` alongside
``from uflx import spaces``. On one reference cell,
``basix_spaces.function_space`` defines a UFLx function
space by its expansion. The basis field in that form carries the native
element descriptor. Use ``spaces.expansion(V)`` to obtain the form.

.. automodule:: uflx_basix.spaces
   :members:
   :undoc-members:

``uflx_basix.facets``
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_basix.facets
   :members:
   :undoc-members:

``uflx_basix.evaluation``
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_basix.evaluation
   :members:
   :undoc-members:

``uflx_basix.interpolation``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For an integral containing a symbolic interpolation operator ``I``,
change variables and supply its reference target ``Sh`` before choosing
the spaces of the test and trial fields. See :doc:`/examples/duran_liberman`.

.. code-block:: python

   changed = geometry.change_variables(a, x)
   reduced = discretisation.interpolate(changed, {I: Sh})
   reference = discretisation.reference_fields(reduced, {W: Wh, R: Rh})

The target element supplies its own interpolation points and functionals.
For instance, the lowest-order Nédélec element on a triangle uses the
three edge midpoints, even if an integral uses a single quadrature point.

.. automodule:: uflx_basix.interpolation
   :members:
   :undoc-members:

.. _poisson-tabulation:

``uflx_basix.discretisation``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Continue from :doc:`/examples/poisson`. The coordinate field ``x`` maps
the reference triangle ``K`` to the physical cell. The bilinear form ``a``
takes two scalar fields on the physical domain.

First change variables in the integral. The arguments still belong to
the physical space ``V``. Then ``reference_fields`` expresses both fields
in the P2 space ``V_hat`` on ``K``. The element determines how the field
components transform. Use ``lower_optimised`` to expand the physical
derivatives or ``passes.lower`` to skip algebraic optimisation.

On the reference triangle, ``discretise`` composes the fields with their
basis expansions. Its arguments are local DOF arrays.

.. code-block:: python

   from uflx import forms, geometry, optimisation, passes, spaces
   from uflx.binding import value_substitution
   from uflx.forms import operator
   from uflx_basix.bindings import bind_kernel
   from uflx_basix import sampling
   from uflx_basix.discretisation import discretise, dofs, reference_fields
   from uflx_extensions.quadrature import apply_quadrature, discrete_integral

   changed = geometry.change_variables(a, x)
   reference = reference_fields(changed, {V: V_hat})
   a_ref = optimisation.lower_optimised(reference)
   local = discretise(a_ref)
   optimised = optimisation.optimise(local)

The last step is optional. It can combine repeated terms such as
:math:`u + u` into :math:`2u` after basis expansion. To inspect or sample the
original arithmetic, use ``local`` directly. Both forms retain the exact
integral until the quadrature functional ``Q`` is applied.

.. code-block:: python

   W = spaces.function_space("W", K, spaces.euclidean_space())
   rule = basix.make_quadrature(triangle, degree=2)
   Q = discrete_integral(spaces.dual_space(W), rule)
   sampled = apply_quadrature(optimised, Q)
   grouped, tables = sampling.sample(sampled)

The table mapping provides a literal for each array. Its ``sources`` mapping
identifies the weight expression or the ``BasisTable`` with the element,
sample points and derivative order. Substitute the literals to embed them.

.. code-block:: python

   fixed = value_substitution(tables)(grouped)
   kernel = operator(fixed, dofs(x))

Use ``bind_kernel`` to record input sources and reference argument groups.
It finds the free variables in the lowered body and takes the output groups
from the form with finite element spaces. Here the only input is the
coordinate array.

.. code-block:: python

   bindings = bind_kernel(a_ref, fixed)
   assert bindings.kernel is kernel
   assert bindings.inputs[0].source is x
   print(bindings)

Explicit inputs come first in the order supplied, even if unused. Any
remaining inputs follow in order of first occurrence in the body. Rewriting
the expression can change that order. To keep a fixed calling convention,
list all inputs explicitly.

To pass all tables at runtime, use ``tables.inputs``. Each input carries
the array, its source and its tabulated value. The coordinate array now
follows the tables. To keep just one table open, substitute the others
and pass ``tables.input(key)`` in the desired argument position.

.. code-block:: python

   bindings = bind_kernel(a_ref, grouped, *tables.inputs)
   assert bindings.inputs[-1].source is x
   kernel = bindings.kernel

For a custom array ``data`` supplied to represent a coefficient ``k``, use
``KernelInput(data, k)`` in the input list. The array enters the kernel,
and the binding identifies ``k`` as its physical source. Ordinary DOF
arrays already identify their source.

In :doc:`/examples/mixed_poisson`, one change of variables serves both
flux elements. Supply one entry per physical space to ``reference_fields``.
The same mapping applies to free coefficients in those spaces. The
resulting reference variables retain distinct labels even if they share
a reference space. To record a physical coefficient as the source of an
array, supply an explicit ``KernelInput``.

On a local topology with several cells, ``basix_spaces.cell_fields(k)`` gives
the coefficient fields in cell order. Each has its own DOF array. The
binding of a traced coefficient records the cell as ``input.side``. Use
``KernelInput(data, k, side=1)`` for a custom array on the second side.

For mixed slots ``(v, q)`` and ``(u, p)``, ``bindings.outputs``
gives ``((v, u), (v, p), (q, u), (q, p))``, including zero blocks.
Before flattening the slots, ``bind_kernel`` checks the grouping and the
DOF array spaces against the supplied finite element form. For example, a P2/P1 pair
on a triangle requires arrays of lengths six and three in that order.
The check cannot distinguish fields with identical array spaces.

With FFCx, pair input sources with buffer layouts by position.

.. code-block:: python

   import ffcx

   signature = ffcx.prepare(kernel).signature
   for buffer, binding in zip(signature.inputs, bindings.inputs, strict=True):
       print(buffer.name, buffer.shape, binding.source)
   for buffer, fields in zip(signature.outputs, bindings.outputs, strict=True):
       print(buffer.name, buffer.shape, tuple(f.space for f in fields))

Sampling preserves the argument groups and returns shared basis and weight
tables. To obtain a tensor for each choice of one function per argument slot,
apply ``analysis.extract_blocks`` to the returned form.

For a Poisson matrix the only key is ``grouped.bound()``. For a functional
with no arguments the only key is ``()``.

.. code-block:: python

   from uflx import analysis

   blocks = analysis.extract_blocks(grouped)
   matrix = blocks[grouped.bound()]
   fixed = operator(value_substitution(tables)(matrix), dofs(x))
   runtime = operator(matrix, dofs(x), *tables)

Here ``x`` is the only free field. For runtime tables, supply
``table.values`` for each literal in ``tables.values()`` in order.
These NumPy arrays are read-only.

A mixed form with two test and two trial fields gives four blocks in
test-by-trial order. A missing coupling is a ``Zero`` with the full shape
of its row and column spaces.

.. code-block:: python

   evaluated, tables = sampling.sample(sampled_mixed)
   blocks = analysis.extract_blocks(evaluated)
   (v, q), (u, p) = evaluated.opened.slots
   assert list(blocks) == [(v, u), (v, p), (q, u), (q, p)]
   fix = value_substitution(tables)
   velocity_pressure = fix(blocks[v, p])

You can also apply quadrature to a reference form before discretising.
In that case ``sampling.sample`` expands the fields on each grid. Block keys
refer to the arguments of the returned array form.

.. code-block:: python

   sampled = apply_quadrature(a_ref, Q)
   evaluated, tables = sampling.sample(sampled)
   blocks = analysis.extract_blocks(evaluated)
   matrix = blocks[evaluated.bound()]

For a regular cell with a square Jacobian, its determinant has constant
sign. A reference form alone cannot distinguish the coordinate field
from an arbitrary vector field. To precompute the divergence blocks of
mixed Poisson, supply the discretised sign in ``cellwise`` when sampling.
For example, on a single triangle with coordinate field ``x`` use

.. code-block:: python

   from uflx import calculus, tensors

   det = tensors.determinant(calculus.gradient(x, x.domain))
   sign = discretise(forms.operator(abs(det) / det)).opened.body
   evaluated, tables = sampling.sample(sampled, cellwise=(sign,))

Choosing a basis explicitly
^^^^^^^^^^^^^^^^^^^^^^^^^^^

On the Poisson triangle, the basis is a linear operator :math:`B` taking six
coefficients to a reference P2 field. Applying it to both arguments
gives two independent arrays.

.. code-block:: python

   from uflx import forms
   from uflx_basix import spaces as basix_spaces

   B = basix_spaces.basis(V_hat)
   a_h = forms.compose(a_ref, B, B)
   p, q = a_h.bound()
   assert p.value_shape == q.value_shape == (6,)

Each argument can use a different basis. For a mixed slot, pass a
tuple of bases in the same order as the fields.

If a space is defined by a linear operator :math:`E` on another field
space with basis :math:`B`, its basis is :math:`E \circ B`. The two
spaces share the same coefficient array. This works through any number
of such definitions.

On the reference cell, ``discretise(a_ref)`` selects the local bases automatically.
It temporarily binds free fields to compose them just like the arguments.
It supplies their coefficient arrays and leaves the original arguments open.
Each reference basis is an ordinary field with a leading DOF axis. These
fields remain free until ``sampling.sample`` supplies their values and derivatives.

On a planar cubic Hermite triangle, each vertex gradient is a physical
DOF. Its reference components depend on the Jacobian at that vertex,
independently of the quadrature points. The conversion from physical
gradients to reference components uses :math:`J^T` at each vertex.

Spatial products keep one coefficient axis per factor in declaration order.
For example, a product of P1 and P2 intervals takes a ``(2, 3)`` array.
Use ``factorise=True`` to expose the axes of a native tensor-product element
with Basix tensor-product DOF ordering on a single cell.

.. automodule:: uflx_basix.discretisation
   :members: reference_fields, on_facet, interpolate, discretise, dofs

``uflx_basix.sampling``
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_basix.sampling
   :members: sample

.. automodule:: uflx_basix.bindings
   :members: bind_kernel, KernelBindings, KernelInput, Tables

``uflx_basix.tabulation``
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_basix.tabulation
   :members: basis_table_requests, tabulate_grid

Extensions
----------

``uflx_extensions.quadrature``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Integration can be an argument of a form. For example, write the Poisson
integrand once and leave the choice of integration open.

.. code-block:: python

   from uflx import calculus, domains, forms, geometry, passes, spaces, tensors
   from uflx_extensions import literals, quadrature

   D = domains.domain("Ω", 2, spaces.euclidean_space(2))
   V = spaces.function_space("V", D, spaces.euclidean_space())
   v = forms.variable("v", V)
   u = forms.variable("u", V)

   W = spaces.function_space("W", D, spaces.euclidean_space())
   W_star = spaces.dual_space(W)
   dx = forms.variable("dx", W_star)
   f = calculus.gradient(v) @ calculus.gradient(u)
   a = forms.operator(forms.apply(dx, f), dx, v, u)

The space ``W`` contains real scalar integrands on ``D``. Both exact
integration and quadrature belong to its dual ``W_star``. Either can fill
the slot declared by ``dx``. The midpoint rule on the unit square needs
one point of weight one.

.. code-block:: python

   rows = literals.table([[0.5, 0.5]])
   weights = literals.table([1.0])
   Q = quadrature.discrete_integral(W_star, (rows, weights))

   g = forms.variable("g", W)
   I = forms.operator(calculus.integral(g, D), g)

   exact = passes.expand_applications(forms.apply(a, I))
   sampled = passes.expand_applications(forms.apply(a, Q))

The first application gives the usual integral. The second gives a finite
sum of weighted point evaluations. Both leave ``v`` and ``u`` open. Two
integration slots can take different functionals on the same domain.

The rule is an ordinary UFLx operator. The free index selects a row of
coordinates. Use ``forms.apply(g, rows[q])`` to evaluate the field at that point.

Composing a field with coordinates ``x`` defined on a reference cell gives a
field on that cell. This evaluates the field without scaling it. To transform
a whole integral, ``geometry.change_variables(calculus.integral(g, D), x)``
also multiplies by the geometric density and changes the integration domain.

.. code-block:: python

   q = tensors.index("q")
   samples = forms.apply(g, rows[q])
   assert Q == forms.operator(tensors.index_sum(weights[q] * samples, q), g)

For an existing form of integrals, apply the same rule to the whole form.

.. code-block:: python

   assert quadrature.apply_quadrature(exact, Q) == sampled

Each integral must have the rule's domain, even for constant integrands.
Point evaluations are left intact. For a tensor field ``F``, the same
scalar functional acts on each component ``F[i, j]``.
When ``W`` is defined on a product cell, use
``quadrature.discrete_integral(W_star, rule_x, rule_y)`` to keep one summation
index per factor. Each factor supplies a pair of points and weights.

Nonlinear dependence on an integration argument
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An integration functional is linear in its integrand. A form that takes
the functional as an argument can depend on it nonlinearly. For example,
divide a mass integral by the measure of the domain. This is the same
normalisation that occurs in a DG penalty when the facet length is itself
an integral.

.. code-block:: python

   from uflx import analysis, arithmetic

   x = forms.variable("x", D.ambient)
   one = calculus.restrict(forms.operator(arithmetic.num(1), x), D)
   volume = forms.apply(dx, one)
   body = forms.apply(dx, v * u / volume)
   A = forms.operator(body, dx, v, u)

   sampled = forms.apply(A, Q)
   analysis.check_multilinear(sampled)
   expanded = passes.expand_applications(sampled)

Here ``Q`` is the form on ``W`` defined above. ``sampled`` is a symbolic
application with two open slots. ``expanded`` is an explicit two-argument
form. The check succeeds because only the dependence on ``v`` and ``u``
remains to be checked. Checking ``A`` itself raises a ``ValueError``.

For an existing form of integrals, ``quadrature.apply_quadrature(exact, dx)``
leaves ``dx`` free. Its space can be used directly in
``quadrature.discrete_integral(dx.space, (rows, weights))``.
On a reference cell, ``sampling.sample`` accepts the partially applied form directly.

.. automodule:: uflx_extensions.quadrature
   :members: discrete_integral, apply_quadrature, evaluate_at_points

``uflx_extensions.literals``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_extensions.literals
   :members: ArrayLiteral, array, as_real_array, literal_values, table

``uflx_extensions.symmetry``
----------------------------

.. automodule:: uflx_extensions.symmetry
   :members: symmetry_basis

Bind the independent vector in a form and use the expanded tensor in its
body. For a symmetric matrix, swapping the two axes preserves the sign.

.. code-block:: python

   from uflx.forms import operator, variable
   from uflx.spaces import euclidean_space
   from uflx.tensors import index, index_sum
   from uflx_extensions.literals import table
   from uflx_extensions.symmetry import symmetry_basis

   B = table(symmetry_basis((3, 3), [((1, 0), 1)]))
   c = variable("c", euclidean_space(6))
   a = index("a")
   A = index_sum(c[a] * B[a], a)
   f = operator(A[0, 1], c)

Use ``table`` for small integer bases so the optimiser can contract their
entries exactly. For larger bases, ``array`` stores the data in one node.

``uflx_extensions.precision``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_extensions.precision
   :members: convert_format, Convert

``uflx_extensions.complex_differentiation``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_extensions.complex_differentiation
   :members: complex_derivative_parts
   :undoc-members:

``uflx_extensions.external_operators``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_extensions.external_operators
   :members: external_operator, apply_external_derivatives, jvp, vjp
   :undoc-members:

``uflx_extensions.runtime_arrays``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_extensions.runtime_arrays
   :members: runtime_array, runtime_extent

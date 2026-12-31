Python API
==========

Core language
-------------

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

``uflx.forms``
~~~~~~~~~~~~~~

For a form ``a``, ``a.opened.arguments`` retains the full argument tree.
``a.opened.slots`` lists the underlying functions within each explicit slot.
For example, the declarations ``((v, q), r), u`` give two groups
``((v, q, r), (u,))`` in the opened form. ``a.bound()`` combines the groups
into one tuple in declaration order.

.. automodule:: uflx.forms
   :members:
   :undoc-members:

``uflx.geometry``
~~~~~~~~~~~~~~~~~

.. automodule:: uflx.geometry
   :members:
   :undoc-members:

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

Every function in ``uflx.algorithms``, ``uflx.binding`` and ``uflx.optimisation``
has two self-contained examples. The examples use ``==`` to check the
structure of a symbolic result.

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
  :func:`~uflx.binding.occurs_in_values` and :func:`~uflx.binding.value_substitution`
  to keep them fixed. Build ``at = value_substitution(points)`` once and use
  ``at(e)`` for each expression to share the work on common operands.
* **Reduce arithmetic.** Start with :func:`~uflx.optimisation.reduce_tensors`
  to keep scalar arithmetic intact. Use :func:`~uflx.optimisation.simplify`
  for identities or :func:`~uflx.optimisation.optimise` when rounding may change.
* **Check linearity.** Use :func:`~uflx.optimisation.check_multilinear` to
  check the argument slots of a lowered form. Use
  :func:`~uflx.optimisation.group_reductions` to combine finite sums with
  the same bounds in a linear combination.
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

.. automodule:: uflx_basix.interpolation
   :members:
   :undoc-members:

``uflx_basix.discretisation``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a physical Poisson form ``a`` and a coordinate field ``x``, construct
the quadrature functional on the reference cell where ``x`` is defined.

.. code-block:: python

   from uflx import forms
   from uflx.binding import value_substitution
   from uflx.forms import form
   from uflx_basix.bindings import bind_kernel
   from uflx_basix.discretisation import discretise, dofs, tabulate_form
   from uflx_basix.reconstruction import pull_back
   from uflx_extensions.quadrature import apply_quadrature, discrete_integral

   reference = pull_back(a, x)
   local = discretise(reference)
   W = forms.function_space("W", x.domain, ())
   Q = discrete_integral(forms.dual_space(W), (points, weights))
   sampled = apply_quadrature(local, Q)
   grouped, tables = tabulate_form(sampled)

The table mapping provides a literal for each array. Its ``sources`` mapping
identifies the weight expression or the ``BasisTable`` with the element,
sample points and derivative order. Substitute the literals to embed them.

.. code-block:: python

   fixed = value_substitution(tables)(grouped)
   kernel = form(fixed, dofs(x))

To keep the physical origins of the inputs and outputs, use ``bind_kernel``.
It finds the free functions in the lowered body and takes the output groups
from the original form. Here the only input is the coordinate array.

.. code-block:: python

   bindings = bind_kernel(a, fixed)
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

   bindings = bind_kernel(a, grouped, *tables.inputs)
   assert bindings.inputs[-1].source is x
   kernel = bindings.kernel

For a custom array ``data`` supplied to represent a coefficient ``k``, use
``KernelInput(data, k)`` in the input list. The array enters the kernel,
and the binding identifies ``k`` as its physical source. Ordinary DOF
arrays already identify their source.

On a facet, the DOFs of a traced field also identify the parent cell.
The binding records its position in the tuple of sides as ``input.side``.
Use ``KernelInput(data, k, side=1)`` for a custom array on the second side.

For mixed slots ``(v, q)`` and ``(u, p)``, ``bindings.outputs``
gives ``((v, u), (v, p), (q, u), (q, p))``, including zero blocks.
Before flattening the slots, ``bind_kernel`` checks the grouping and the
DOF array spaces against the physical form. For example, a P2/P1 pair
on a triangle requires arrays of lengths six and three in that order.
The check cannot distinguish fields with identical array spaces.

With FFCx, pair physical sources with buffer layouts by position.

.. code-block:: python

   import ffcx

   signature = ffcx.prepare(kernel).signature
   for buffer, binding in zip(signature.inputs, bindings.inputs, strict=True):
       print(buffer.name, buffer.shape, binding.source)
   for buffer, fields in zip(signature.outputs, bindings.outputs, strict=True):
       print(buffer.name, buffer.shape, tuple(f.space for f in fields))

For a sampled reference form, ``tabulate`` returns two mappings.
The first contains a tensor for every choice of one function per argument
slot. The second maps shared basis and weight inputs to UFLx array literals.

For a Poisson matrix the only key is ``sampled.bound()``. For a functional
with no arguments the only key is ``()``.

.. code-block:: python

   from uflx import forms
   from uflx.binding import value_substitution
   from uflx.forms import form
   from uflx_basix.discretisation import dofs, tabulate
   from uflx_extensions.quadrature import apply_quadrature, discrete_integral

   W = forms.function_space("W", x.domain, ())
   Q = discrete_integral(forms.dual_space(W), (points, weights))
   sampled = apply_quadrature(a, Q)
   blocks, tables = tabulate(sampled)
   matrix = blocks[sampled.bound()]
   fixed = form(value_substitution(tables)(matrix), dofs(x))
   runtime = form(matrix, dofs(x), *tables)

Here ``x`` is the only free field. For runtime tables, supply
``table.values`` for each literal in ``tables.values()`` in order.
These NumPy arrays are read-only.

A mixed form with two test and two trial fields gives four blocks in
test-by-trial order. A missing coupling is a ``Zero`` with the full shape
of its row and column spaces.

.. code-block:: python

   blocks, tables = tabulate(sampled_mixed)
   (v, q), (u, p) = sampled_mixed.opened.slots
   assert list(blocks) == [(v, u), (v, p), (q, u), (q, p)]
   fix = value_substitution(tables)
   velocity_pressure = fix(blocks[v, p])

Tabulating a sampled field form selects basis columns directly. To inspect
the DOF expansion first, discretise the reference form before applying
quadrature. The block keys always come from the form passed to ``tabulate``.

.. code-block:: python

   from uflx_basix.discretisation import discretise

   local = discretise(a)
   sampled = apply_quadrature(local, Q)
   blocks, tables = tabulate(sampled)
   matrix = blocks[sampled.bound()]

.. automodule:: uflx_basix.discretisation
   :members: discretise, dofs, tabulate, tabulate_form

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

   from uflx import calculus, forms, geometry, passes, tensors
   from uflx_extensions import literals, quadrature

   D = geometry.domain("Ω", 2, 2)
   V = forms.function_space("V", D, ())
   v = forms.function(V, "v")
   u = forms.function(V, "u")

   W = forms.function_space("W", D, ())
   W_star = forms.dual_space(W)
   dx = forms.function(W_star, "dx")
   f = calculus.gradient(v) @ calculus.gradient(u)
   a = forms.form(forms.partial(dx, f), dx, v, u)

The space ``W`` contains real scalar integrands on ``D``. Both exact
integration and quadrature belong to its dual ``W_star``. Either can fill
the slot declared by ``dx``. The midpoint rule on the unit square needs
one point of weight one.

.. code-block:: python

   rows = literals.table([[0.5, 0.5]])
   weights = literals.table([1.0])
   Q = quadrature.discrete_integral(W_star, (rows, weights))

   g = forms.function(W, "g")
   I = forms.form(calculus.integral(g, D), g)

   exact = passes.expand_applications(forms.partial(a, I))
   sampled = passes.expand_applications(forms.partial(a, Q))

The first application gives the usual integral. The second gives a finite
sum of weighted point evaluations. Both leave ``v`` and ``u`` open. Two
integration slots can take different functionals on the same domain.

The rule is an ordinary UFLx form. Its point map has a zero-dimensional
source and target ``D``. Its free index selects a row.

.. code-block:: python

   q = tensors.index("q")
   points = geometry.domain_map(forms.value_space((0,)), rows[q], D)
   samples = calculus.evaluate_at(g, points)
   assert Q == forms.form(tensors.index_sum(weights[q] * samples, q), g)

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

   from uflx import arithmetic, optimisation

   volume = forms.partial(dx, arithmetic.num(1))
   body = forms.partial(dx, v * u / volume)
   A = forms.form(body, dx, v, u)

   sampled = forms.partial(A, Q)
   optimisation.check_multilinear(sampled)
   expanded = passes.expand_applications(sampled)

Here ``Q`` is the form on ``W`` defined above. ``sampled`` is a symbolic
application with two open slots. ``expanded`` is an explicit two-argument
form. The check succeeds because only the dependence on ``v`` and ``u``
remains to be checked. Checking ``A`` itself raises a ``ValueError``.

For an existing form of integrals, ``quadrature.apply_quadrature(exact, dx)``
leaves ``dx`` free. Its space can be used directly in
``quadrature.discrete_integral(dx.space, (rows, weights))``.
On a reference cell, ``tabulate`` accepts the partially applied form directly.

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

   from uflx.forms import form, function, value_space
   from uflx.tensors import index, index_sum
   from uflx_extensions.literals import table
   from uflx_extensions.symmetry import symmetry_basis

   B = table(symmetry_basis((3, 3), [((1, 0), 1)]))
   c = function(value_space((6,)), "c")
   a = index("a")
   A = index_sum(c[a] * B[a], a)
   f = form(A[0, 1], c)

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

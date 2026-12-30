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

For a mixed form ``a`` with two test fields and one trial field, use the
arguments of the sampled form to look up its nonzero blocks.

.. code-block:: python

   from uflx_basix.discretisation import discretise, tabulate_blocks
   from uflx_extensions.quadrature import apply_quadrature

   sampled = apply_quadrature(discretise(a), (points, weights))
   blocks, tables = tabulate_blocks(sampled)
   (v, q), u = sampled.opened.arguments
   velocity_block = blocks[v, u]

Each block is an expression. The ``tables`` dictionary pairs its shared
basis and weight inputs with NumPy arrays. Use ``tabulate(sampled)`` for a
single dense block when every argument is a single field.

For fixed tables, apply the rule to the lowered reference form and call
``discretise_blocks``. The keys now refer to the original argument fields.
For example, if the only free fields are ``k`` and ``x``, bind their arrays
in the desired order.

.. code-block:: python

   from uflx.forms import form
   from uflx_basix.discretisation import discretise_blocks, dofs

   sampled = apply_quadrature(a, (points, weights))
   (v, q), u = sampled.opened.arguments
   blocks = discretise_blocks(sampled)
   velocity = form(blocks[v, u], dofs(k), dofs(x))

.. automodule:: uflx_basix.discretisation
   :members: discretise, discretise_blocks, dofs, tabulate, tabulate_blocks

``uflx_basix.tabulation``
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_basix.tabulation
   :members: basis_table_requests, tabulate_grid

Extensions
----------

``uflx_extensions.quadrature``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_extensions.quadrature
   :members: apply_quadrature, evaluate_at_points, weighted_sum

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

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

Traversing an expression
~~~~~~~~~~~~~~~~~~~~~~~~

Use ``walk`` to inspect nodes in preorder and ``analyse`` to compute a result
for every node from the results of its operands. Both follow value operands
in declaration order. A shared node is visited once, even when it appears
in several operand positions.

>>> from uflx.algorithms import analyse, bottom_up, rewrite, walk
>>> from uflx.arithmetic import num
>>> from uflx.tensors import tensor
>>> a, b, c = map(num, (1, 2, 3))
>>> row = tensor((a, a))
>>> list(walk(row)) == [row, a]
True
>>> def count_leaves(node, children):
...     return sum(children) if children else 1
>>> counts = analyse(row, count_leaves)
>>> counts[a], counts[row]
(1, 2)

The two transformations visit operands before their parent. Choose
``bottom_up`` when each replacement should stand as supplied. Choose
``rewrite`` when a replacement can expose further work for the same rule.

>>> def step(node):
...     return {a: b, b: c}.get(node, node)
>>> bottom_up(row, step) == tensor((b, b))
True
>>> rewrite(row, step) == tensor((c, c))
True

``rewrite`` checks replacement compatibility and restores missing free
indices. Return the input node when the rule has finished. Cyclic requests
raise ``ValueError``. The rule must also avoid generating an unbounded
sequence of distinct expressions.

All four operations follow the expression's value fields. For example, a
form's body is visited and its argument declarations are skipped. Use
:func:`uflx.binding.substitute_values` for substitution that respects bound names.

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

``uflx.extension``
~~~~~~~~~~~~~~~~~~

Use this module to implement new operations. The separate
``uflx_extensions`` package contains implementations such as quadrature
and external operators.

.. automodule:: uflx.extension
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

JAX compiler
------------

``uflx_jax_compiler.interpreter``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_jax_compiler.interpreter
   :members: trace, basis_table_requests
   :imported-members:

``uflx_jax_compiler.passes``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_jax_compiler.passes
   :members: lower, extract_geometry
   :imported-members:

``uflx_jax_compiler.mlir``
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_jax_compiler.mlir
   :members: lowering_stages

``uflx_jax_compiler.emitc``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_jax_compiler.emitc
   :members: generate_c, lowering_stages

``uflx_jax_compiler.ufcx``
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_jax_compiler.ufcx
   :members: compile_ufcx_cell, emit_ufcx_tabulate_tensor, with_ufcx_cell_inputs

Extensions
----------

``uflx_extensions.quadrature``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_extensions.quadrature
   :members: apply_quadrature, evaluate_at_points, weighted_sum

``uflx_extensions.literals``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_extensions.literals
   :members: as_real_array, table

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
   :members: external_operator, apply_external_derivatives
   :undoc-members:

``uflx_extensions.runtime_arrays``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_extensions.runtime_arrays
   :members: runtime_array, runtime_extent

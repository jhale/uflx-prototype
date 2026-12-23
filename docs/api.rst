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
* **Apply a rule.** Use :func:`~uflx.algorithms.bottom_up` for one pass or
  :func:`~uflx.algorithms.rewrite` to check and visit replacements too.
  Both follow value operands. A form's body is visited and its argument
  declarations are skipped.
* **Work with bound names.** Use ``is`` to compare expressions up to renaming of
  bound variables. Use :func:`~uflx.binding.occurs`
  and :func:`~uflx.binding.replace` to include spaces and domains, or
  :func:`~uflx.binding.occurs_in_values` and :func:`~uflx.binding.substitute_values`
  to keep them fixed.
* **Reduce arithmetic.** Start with :func:`~uflx.optimisation.reduce_tensors`
  to keep scalar arithmetic intact. Use :func:`~uflx.optimisation.simplify`
  for identities or :func:`~uflx.optimisation.optimise` when rounding may change.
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

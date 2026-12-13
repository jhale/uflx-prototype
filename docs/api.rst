Python API
==========

The core builds and rewrites symbolic expressions. The Basix package supplies
finite elements and quadrature, and the JAX compiler turns expressions into
callable kernels. See the :doc:`internal node reference <nodes>` for the
classes used to represent expressions.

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

The prototype accepts one ellipsis in ``[]`` or ``component()``. It keeps
all value axes between the entries on either side, in order. With no
ellipsis the remaining axes come last, so ``A[i]`` and ``A[i, ...]`` agree.
For ``A`` of shape ``(2, 3, 4)``, ``A[..., j]`` has shape ``(2, 3)`` and
``A[i, ..., j]`` has shape ``(3,)``. Full indexing with ``indexed()``
still takes one entry per axis.

``index_sum`` removes the named free indices and preserves the value shape.
For a tensor field ``u`` and a direction ``v`` on ``P``, the contraction
below has the same value shape as ``u`` at any rank.

.. code-block:: python

   j = index("j")
   G = gradient(u, P)
   motion = index_sum(G[..., j] * v[j], (j,))

.. automodule:: uflx.tensors
   :members:
   :undoc-members:

``uflx.typing``
~~~~~~~~~~~~~~~

.. automodule:: uflx.typing

Rewriting and lowering
----------------------

``uflx.algorithms``
~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx.algorithms
   :members:
   :undoc-members:

``uflx.passes``
~~~~~~~~~~~~~~~

.. automodule:: uflx.passes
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

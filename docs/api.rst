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

``uflx_basix.quadrature``
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_basix.quadrature
   :members:
   :undoc-members:

JAX compiler
------------

``uflx_jax_compiler``
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_jax_compiler
   :members:
   :undoc-members:

Extensions
----------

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

Declare buffer types with NumPy scalar types or an existing array's dtype.
The kernel checks each buffer's dtype and shape. An integer entry can also
select a component of another expression.

.. code-block:: python

   import numpy as np
   from uflx_extensions.runtime_arrays import runtime_array

   facet = runtime_array("facet", (1,), dtype=np.int32)
   weights = runtime_array("weights", (3,), dtype=np.float64)
   weight = weights[facet[0]]

Here ``weight.dtype`` is ``np.dtype(np.float64)``. Arithmetic operands with
declared dtypes must agree. To compute in a different precision, convert the
input buffer before calling the kernel. A 64-bit integer or double-precision
floating type requires JAX x64 support.

.. automodule:: uflx_extensions.runtime_arrays
   :members: runtime_array, runtime_extent

``uflx_extensions.spaces``
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: uflx_extensions.spaces
   :members: real_scalar_space

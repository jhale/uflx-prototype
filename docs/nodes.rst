Internal node reference
=======================

The interpreter represents expressions as graphs of immutable nodes. The
public :doc:`Python API <api>` builds those graphs. Use this reference when
inspecting an expression, writing a rewrite rule or implementing a language
extension. For example, :func:`uflx.forms.form` creates a
:class:`~uflx.nodes.Form` node whose fields hold the expression and its
argument bindings. Concrete node signatures list the construction fields in
positional order.

A concrete node declares its own ``identifier`` and five ordered tuples of
construction field names: ``value_fields``, ``index_fields``, ``labels``,
``binding_fields`` and ``scope``. Use ``()`` for an empty tuple. A binder
lists the declarations in ``binding_fields`` and every field where they are
in scope in ``scope``.

Concrete expressions also declare the tuple ``commuting`` and three Boolean
flags. ``is_terminal`` identifies a leaf of the value traversal.
``is_pointwise`` allows a pull-back to act on the operands at the same
spatial point. ``requires_matching_domains`` checks that the value operands
with a domain share one. Each concrete subclass supplies these declarations
in its own class body. Python raises an error at class definition if one is
missing.

Core nodes
----------

.. automodule:: uflx.nodes
   :members:
   :undoc-members:
   :exclude-members: ExpressionScalarType, ScalarType

.. autoclass:: uflx._src.nodes.expressions.BindingExpression
   :members:

Basix nodes
-----------

.. autoclass:: uflx_basix.cells.BasixCell
   :members:

.. autoclass:: uflx_basix.cells.BasixTopology
   :members:

.. autoclass:: uflx_basix.spaces.BasixSpace
   :members:

.. autoclass:: uflx_basix.basis.BasixBasis
   :members:

.. autoclass:: uflx_basix._elements.BuiltinElement

.. autoclass:: uflx_basix._elements.CustomElement

Extension nodes
---------------

.. autoclass:: uflx_extensions.spaces.RealScalarSpace
   :members:

.. autoclass:: uflx_extensions.external_operators.AbstractOperation
   :members:

.. autoclass:: uflx_extensions.external_operators.ExternalOperator
   :members:

.. autoclass:: uflx_extensions.index_tables.IndexArray
   :members:

.. autoclass:: uflx_extensions.index_tables.IndexTable
   :members:

.. autoclass:: uflx_extensions.runtime_arrays.RuntimeArray
   :members:

.. autoclass:: uflx_extensions.runtime_arrays.RuntimeExtent
   :members:

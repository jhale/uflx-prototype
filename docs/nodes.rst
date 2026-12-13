Internal node reference
=======================

The interpreter represents expressions as graphs of immutable nodes. The
public :doc:`Python API <api>` builds those graphs. Use this reference when
inspecting an expression, writing a rewrite rule or implementing a language
extension. For example, :func:`uflx.forms.form` creates a
:class:`~uflx.nodes.Form` node whose fields hold the expression and its
argument bindings. Concrete node signatures list the construction fields in
positional order.

A concrete node declares its own ``identifier`` and four tuples of construction
field names. Use ``()`` for an empty tuple. The ``value_fields`` tuple lists
the expression inputs visited by ordinary rewrites. The ``labels`` tuple
identifies fields that name the node. A binder lists its declarations in
``binding_fields`` and every field where they are in scope in ``scope``.

Occurrence and substitution both use ``operand_fields(fixed_geometry=...)``.
The default returns ``value_fields``. Override this method when evaluating a
node reads additional inputs. For example, ``Indexed`` also reads selectors
and ``Zero`` exposes its free indices. With fixed geometry, a ``PullBack``
exposes just the field. At a differentiation point a full-domain pull-back
also exposes its map, whose input is its parameterisation. Each local
derivative rule chooses which operand derivatives to request.

Concrete expressions declare three Boolean flags. ``is_terminal`` identifies
a leaf of the value traversal. ``is_pointwise`` allows a pull-back to act on
the operands at the same spatial point. ``requires_matching_domains`` checks
that the value operands with a domain share one.

An expression may opt into the shared application and derivative rules
by declaring ``commuting``, a subset of ``value_fields``. For example, a sum
declares ``value_fields = commuting = ("first", "second")``. Division accepts
form arguments through the numerator only and supplies its own quotient
rule for differentiation. A concrete class that omits ``commuting`` gets
no implicit rule, even when its parent opts in.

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

The Python API documents :class:`~uflx_basix.cells.BasixCell`,
:class:`~uflx_basix.cells.BasixTopology`, and
:class:`~uflx_basix.spaces.BasixSpace`.

.. autoclass:: uflx_basix.basis.BasixBasis
   :members:

.. autoclass:: uflx_basix._elements.BuiltinElement

.. autoclass:: uflx_basix._elements.CustomElement

Extension nodes
---------------

.. autoclass:: uflx_extensions.external_operators.AbstractOperation
   :members:

.. autoclass:: uflx_extensions.external_operators.ExternalOperator
   :members:

.. autoclass:: uflx_extensions.runtime_arrays.RuntimeArray
   :members:

.. autoclass:: uflx_extensions.runtime_arrays.RuntimeExtent
   :members:

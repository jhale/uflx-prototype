Internal node reference
=======================

The interpreter represents expressions as graphs of immutable nodes. The
public :doc:`Python API <api>` builds those graphs. Use this reference when
inspecting an expression, writing a rewrite rule or implementing a language
extension. For example, :func:`uflx.forms.form` creates a
:class:`~uflx.nodes.Form` node whose fields hold the expression and its
argument bindings. Concrete node signatures list the construction fields in
positional order.

A concrete node declares its own ``identifier``, ``operand_fields`` and
``labels``. The last two are tuples of construction field names. Use ``()``
for an empty tuple. Labels identify the node. Operands are the mathematical
inputs shared by value occurrence, substitution and differentiation (SB22).
They exclude labels and binding declarations.

The traversal helpers in ``uflx.algorithms`` give three views of a node.

* ``dependencies(e)`` includes every immediate construction dependency in
  field order. Use ``dependencies_without_labels(e)`` to skip labels.
* ``operands(e)`` follows ``operand_fields``.
* ``expression_operands(e)`` visits the inputs of ordinary expression
  rewrites. On expressions, ``value_fields`` defaults to ``operand_fields``.
  Override it only when these rewrites visit a smaller set of fields.

``BindingExpression`` supplies the ``expression`` body. Each binder declares
its names in ``binding_fields``. The derived ``scope`` covers the body and
the declarations themselves. A directional derivative therefore binds its
variable in the body while leaving the point and direction free.

For example, ``PullBack`` declares ``("expression", "map")`` and ``DomainMap``
declares ``("parameterisation",)``. Substitution can therefore change the
position while preserving the map's source and target. Expression rewrites
still visit only the field (SH09–SH12). Similarly, ``Indexed`` includes
selectors and ``Zero`` includes its free indices in ``operand_fields``.
Each local derivative rule chooses which tangents it needs.

Concrete expressions declare three Boolean flags. ``is_terminal`` identifies
a leaf of the value traversal. ``is_pointwise`` allows a pull-back to act on
the operands at the same spatial point. ``requires_matching_domains`` checks
that the value operands with a domain share one.

By default, ``AbstractExpression`` collects the free indices of its value
operands in order of first occurrence and checks that their extents agree.
Index binders override ``free_indices`` to remove the indices they bind.

Argument bindings
-----------------

A form can take arguments even when it has no single list of bound names.
If ``F`` has one slot, ``F + F`` supplies a single argument to both occurrences
of ``F``. In ``F * F`` the occurrences take independent arguments. Both
expressions can share the same node for ``F``.

By default, ``argument_blocks()`` shares one argument list across all
value fields. The operands must accept the same argument spaces, including
tuple grouping. To share arguments across selected fields, pass their
names to ``arguments_from`` together. For example, ``Conditional`` supplies
the same arguments to both branches and leaves its predicate fixed.

.. code-block:: python

   def argument_blocks(self):
       return self.arguments_from("true_value", "false_value")

To give fields independent arguments, concatenate the tuples of blocks.
In ``Product``, the first operand takes the leading slots and the second
takes the remaining slots.

.. code-block:: python

   def argument_blocks(self):
       return self.arguments_from("first") + self.arguments_from("second")

An extension can choose the blocks using the node's construction data.
The interpreter checks field selections when constructing the expression.
Structural application freshens bound names and supplies all selected fields
in one rebuild. Omitted fields stay fixed, including the point and direction
of a derivative.

An explicit ``Form`` extends the same bindings with a block for its named
arguments. In ``form(F * G, (w,))``, where ``F`` and ``G`` each take one
argument, the ``expression`` field receives the first two positions and
``arguments`` receives the third. The same positions select spaces during
validation and values during application. The resulting name-to-space
mapping also checks the selectors and values supplied to ``partial``.

To apply this form to ``(a, b, c)``, first substitute ``c`` for the bound
``w`` in the body. Then supply ``(a, b)`` to that body. A free occurrence
of ``w`` inside ``a`` or ``b`` therefore stays free.

Conjugation also defines its own ``expand_application`` to transform
the supplied values. Structural application requires a signature derived
from the blocks. An extension that overrides ``argument_spaces`` must
provide its own rule to expand applications.

Differentiating by argument block
---------------------------------

For an operation jointly real-linear in all its value operands, use
``linear_derivative`` from ``uflx.nodes`` as in ``Sum``.

.. code-block:: python

   operand_fields = ("first", "second")
   forward_derivative = linear_derivative

This rebuilds the node with all value operands differentiated together.
If the operation is jointly real-linear within each block when the other
blocks are fixed, it can reuse the argument blocks for differentiation.
For example, ``Product`` uses the following rule.

.. code-block:: python

   forward_derivative = multilinear_derivative

   def argument_blocks(self):
       return self.arguments_from("first") + self.arguments_from("second")

The rule varies one block at a time and adds the results. At the point
:math:`(a,b)` in direction :math:`(h,k)`, the two blocks give
:math:`hb + ak`. This works even if both operands are the same expression,
or if one of them takes no form arguments. Named declarations introduce
argument positions but contribute no variation.

Fields outside the blocks are evaluated at the point. Use this rule only
when those fields contribute no derivative term. In ``Conditional`` both
branches vary together and the predicate selects the branch at the point.
In ``Division`` the denominator takes no form arguments but its variation
contributes to the quotient rule, so the node supplies its own derivative.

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

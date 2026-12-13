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

The default puts all value fields in one group. Every operand in the group
must accept the same argument spaces, including tuple grouping. Each
additional group introduces independent slots in declaration order.
For example, the following declarations give the rules for ``Product`` and
``Conditional`` respectively.

.. code-block:: python

   argument_groups = (("first",), ("second",))
   argument_groups = (("true_value", "false_value"),)

Each group contributes one copy of its signature. The interpreter records
which consecutive slots supply each field. Application freshens bound names
and supplies all fields in one rebuild. Omitted fields stay fixed, including
the predicate of a conditional and the point and direction of a derivative.

An explicit ``Form`` appends its named arguments after the slots of its
body. Application substitutes those names before supplying the inherited
slots. Conjugation also defines its own ``expand_application`` to transform
the supplied values. An extension that defines its own ``argument_spaces``
must give an application rule or explicitly declare matching groups to
use structural application.

Differentiation is independent. For a jointly real-linear operation on
the value operands, use the shared method from ``uflx.nodes`` as in ``Sum``.

.. code-block:: python

   operand_fields = ("first", "second")
   forward_derivative = linear_derivative

This rebuilds the node with each value operand differentiated. A node
such as ``Division`` can use ordinary application and supply its own
derivative rule.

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

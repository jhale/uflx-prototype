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

Multilinearity and form arguments
---------------------------------

Suppose ``F`` takes a single argument. In ``F + F`` the two occurrences
share that argument. In ``F * F`` they take independent arguments. Both
expressions can share the same node for ``F``.

The distinction follows from the linearity of the operations. A block
lists value fields in which an operation is jointly real-linear when
the other fields are fixed. Addition has a single block.

.. code-block:: python

   # Sum
   operand_fields = ("first", "second")
   linear_blocks = (operand_fields,)

Multiplication is linear in each operand separately.

.. code-block:: python

   # Product
   operand_fields = ("first", "second")
   linear_blocks = (("first",), ("second",))

Each block contributes one copy of its operands' argument spaces. Within
a block these spaces must agree, including tuple grouping. Application
supplies successive arguments to the blocks in order. For example, if
``F`` takes a velocity-pressure pair, ``F + F`` takes one pair and
``F * F`` takes two pairs.

The derivative varies one block at a time and adds the results. At
:math:`(a,b)` in direction :math:`(h,k)`, the one block of ``Sum`` gives
:math:`h+k`. The two blocks of ``Product`` give :math:`hb+ak`. A coefficient
with no form arguments still varies. For example, in :math:`xF` the
coefficient :math:`x` contributes no argument slots but contributes
:math:`(Dx)F` to the derivative.

An extension may compute ``linear_blocks`` as a property of its construction
data. Each block must be nonempty and each value field can appear at most
once. Fields outside the blocks receive no arguments. The derivative
evaluates them at the point without taking their tangents. For example,
``Conditional`` selects between the two varied branches using the predicate
evaluated at the point.

.. code-block:: python

   # Conditional
   operand_fields = ("predicate", "true_value", "false_value")
   linear_blocks = (("true_value", "false_value"),)

If other fields also contribute to the derivative, supply an explicit
forward rule. It takes precedence over the block rule. For example,
``Division`` is linear in its numerator for fixed denominator, yet the
quotient rule must also account for a varying denominator.

Binding and application rules
-----------------------------

With no declared linear blocks, the default ``argument_blocks()`` shares
one argument list across all value fields and supplies no derivative rule.
An extension can override ``argument_blocks()`` to specify application
independently. For instance, ``DirectionalDerivative`` supplies only its
body with arguments, keeping the point and direction fixed.

.. code-block:: python

   def argument_blocks(self):
       return self.arguments_from("expression")

Structural application freshens bound names and supplies all selected fields
in one rebuild.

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

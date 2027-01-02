Node reference
==============

The interpreter represents expressions as graphs of immutable nodes. The
public :doc:`Python API <api>` builds those graphs. Use this reference when
inspecting an expression, writing a rewrite rule or implementing a language
extension. For example, :func:`uflx.forms.operator` creates a
:class:`~uflx.nodes.Operator` node whose fields hold the expression, its
argument bindings and its declared target when present. Concrete node signatures list the construction fields in
positional order.

Use the functions in :doc:`the Python API <api>` to build expressions.
Use :mod:`uflx.nodes` for annotations, ``isinstance`` checks and pattern
matching. Calling concrete classes directly bypasses the construction API.
Generic rewrites can rebuild unchanged kinds of nodes from their fields,
including classes supplied by extensions.

Binders give bound variables positions within their scope, so a
consistent renaming produces the same live object. This also applies to
expressions stored in labels. Binding leaves the contents of labels alone.

Use ``node.opened`` for inspection. It shares names with
:func:`uflx.algorithms.walk` and returns the same immutable record on every
read. For an independent transformation, :func:`uflx.binding.open_scope`
gives each call fresh names. Keep the body and declarations from the same
opening together.

.. list-table::
   :header-rows: 1

   * - Node
     - Opening
     - Fields
   * - Operator
     - :class:`uflx.types.OpenOperator`
     - ``body, arguments``
   * - IndexSum
     - :class:`uflx.types.OpenAxes`
     - ``body, axes``
   * - ComponentTensor
     - :class:`uflx.types.OpenAxes`
     - ``body, axes``
   * - DirectionalDerivative
     - :class:`uflx.types.OpenDerivative`
     - ``body, variable``

Pass the fields back to the constructor to close the scope. A derivative's
point and direction stay on the original node because its variable binds only
in the body.

Component tensors and index sums use the same axis declarations. Each
``Index`` binds a free index of the body. An integer or abstract extent
repeats the body without binding a name. The node's ``extents`` follow
``opened.axes`` in order. Only named axes appear in ``opened.indices``
and take arguments during instantiation.

The ``component_tensor`` function appends new axes after any existing
value axes. For a matrix ``A`` of shape ``(m, n)``, ``component_tensor(A[i], i)``
has shape ``(n, m)`` and entry ``[j, i]`` equal to ``A[i, j]``. The function
indexes the body with fresh indices for the existing axes, so the underlying
``ComponentTensor`` node still binds a scalar. With no new axes the function
returns its argument unchanged.

For a vector ``v``, ``component_tensor(v[i], 3, i)`` stacks three copies
of the vector. ``index_sum(v[i], 3, i)`` adds all entries of those three
copies. An empty sum is zero even when its summand is undefined.

A rewrite can remove the last occurrence of a bound index. An index sum
still sums over its original range. A component tensor repeats the new
body along that axis. For example, replacing every entry of a vector of
length three by a constant gives a tensor with one repetition axis of
length three. The checked ``rewrite`` algorithm restores any missing free
indices on the final result.

.. code-block:: python

   from uflx.binding import open_scope
   from uflx.calculus import directional_derivative
   from uflx.forms import operator, variable
   from uflx.spaces import euclidean_space
   from uflx.tensors import component_tensor, index, index_sum, tensor

   x, y = (variable(name, euclidean_space()) for name in "xy")
   f = operator(x * x, x)
   assert f is operator(y * y, y)
   assert operator(x * y, x) is not operator(x * y, y)
   assert type(f)(*f.construction_arguments) is f

   view = open_scope(f)
   (v,) = view.arguments
   assert view.body is v * v
   assert operator(view.body, *view.arguments) is f

   a, i = tensor((x, y)), index("i")
   s = index_sum(a[i], i, 3)
   view = open_scope(s)
   assert index_sum(view.body, *view.axes) is s
   t = component_tensor(a[i], i, 3)
   view = open_scope(t)
   assert component_tensor(view.body, *view.axes) is t

   d = directional_derivative(x * x, x, y, at=x)
   assert directional_derivative(*open_scope(d), d.direction, at=d.point) is d

A ``nodes.FunctionSpace`` records a field domain and a pointwise value
space. A ``nodes.Image`` records a linear expansion. Its values may be
domain-independent tensors or fields. For example, with inverse coordinates
``G`` on the physical domain, ``forms.operator(forms.compose(w, G), w)``
maps a reference field to a physical field. Use ``spaces.image(E)`` for
the resulting space and ``spaces.expansion(V)`` to recover its defining operator.

* ``uflx.nodes`` contains the symbolic class hierarchy. A concrete
  ``nodes.FunctionSpace`` inherits from ``nodes.AbstractSpace``.
* ``uflx.protocols`` describes optional operations. For example,
  ``protocols.SupportsGradientExpansion`` expresses a differential operator in terms of gradients.
  ``apply_gradients`` leaves directional derivatives introduced by extensions
  available for inspection. During ``lower``, spatial lowering follows each
  replacement and evaluates these derivatives before returning to its parent.
  Rewriting rejects cycles. To guard against rules that keep generating
  distinct nodes, each spatial traversal allows as many extension expansions
  as there are distinct input value nodes, plus 1,024. Built-in differential
  operators do not consume this allowance.
* ``uflx.types`` names annotations and supporting values. For example,
  ``types.Extent`` is an integer or a symbolic ``nodes.AbstractExtent``.

Every real Euclidean space of fixed shape supplies coordinates. A scalar has one
coordinate and no axes. A matrix retains both axes. Complex values and
runtime extents are valid parameters but cannot supply coordinates.

.. code-block:: python

   from uflx.calculus import coordinate, gradient
   from uflx.forms import variable
   from uflx.spaces import euclidean_space
   from uflx.geometry import coordinate_shape

   R3 = euclidean_space(3)
   x = coordinate(R3)
   u = variable("u", R3)
   assert x.domain is u.space
   assert u.domain is None
   assert coordinate_shape(R3) == (3,)
   M = euclidean_space(3, 3)
   F = coordinate(M)
   assert gradient(F, M).value_shape == (3, 3, 3, 3)

A concrete node declares its own ``identifier``. Its ``construction_fields``
are the objects returned by ``dataclasses.fields``, in constructor order.
``operand_fields`` and ``labels`` select subsets of these objects. Labels
identify the node.
Operands are the mathematical inputs shared by value occurrence, substitution
and differentiation (SB22). They exclude labels and binding declarations.

Use :func:`uflx.algorithms.walk` to visit each distinct expression in
the graph. Use :func:`uflx.algorithms.analyse` when you need the results
of the immediate value operands in declaration order. Repeated operands
contribute a result at each position.

The field helpers in ``uflx.extension`` mark required constructor arguments.
For example, ``Operator`` declares its body and its bound names together.

.. code-block:: python

   from uflx.extension import AbstractExpression, binding, bound_body

   _body: AbstractExpression = bound_body()
   _arguments: tuple[types.Argument[Variable | Conjugate], ...] = binding()
   linear_in = ((_body,),)

``operand()``, ``value()`` and ``bound_body()`` add a field to ``operand_fields``.
Ordinary value rewrites visit the ``value_fields`` declared with ``value()``
or ``bound_body()``.
``binding()`` introduces bound names and ``label()`` marks a label.
An unmarked field still participates in construction and identity.
The interpreter derives the field lists from these markers, including
those on inherited fields. Omit empty declarations such as
``operand_fields = labels = ()``. An extension that previously listed names
in ``operand_fields`` can mark each ordinary expression operand with
``value()`` and each other mathematical input with ``operand()``.

Use ``argument_names`` to inspect the public constructor names. A field's
``.name`` can differ from its public name when a property exposes private
storage. For example, ``Zero.field_named("free_indices").name`` is
``"_free_indices"``.

A named domain ``D`` identifies a region independently of its coordinates.
For two local fields on the same reference domain, use a structured
argument ``u = forms.variable("u", (V, V))``. Its entries have distinct
labels even when their spaces coincide. In contrast, a field on the
product domain ``(K, K)`` depends on two independent spatial points.

A coordinate field is an ordinary expression. If ``F`` maps a reference
cell into physical space and ``A`` maps an edge into that cell, the
physical edge coordinates are ``forms.compose(F, A)``. This uses the same
``Application`` node as evaluation at a single point.

A component transformation builds tensor algebra on the parameter domain.
Composition with an inverse coordinate field changes the domain of evaluation.
For explicit component values on the parameter domain use
``geometry.transform_components``. For example, a covariant vector on a
triangle in three dimensions has two reference and three physical components.

.. code-block:: python

   J = geometry.jacobian(F)
   law = geometry.covariant_piola
   physical = geometry.transform_components(v_hat, law, J)
   reference = geometry.transform_components(physical, law, J, inverse_map=True)
   assert physical.value_shape == (3,)
   assert reference.value_shape == (2,)

On a surface this inverse acts as the transpose of the Jacobian.
Converting a physical vector to reference components and back projects
it onto the tangent plane. For a scalar Lagrange field with fixed
reference coefficients, moving the coordinates leaves the reference
field unchanged. Its physical gradient still depends on the Jacobian.

Each binder declares exactly one ``bound_body()`` field and
at least one ``binding()`` field. The derived ``scope`` covers the body and
the declarations themselves. A directional derivative therefore binds its
variable in the body while leaving the point and direction free.

Each binder defines ``bound()`` to return its names in declaration order.
Operators and directional derivatives flatten grouped arguments into variables.
Index sums and component tensors return indices, excluding any explicit
repetition extents.

For example, substitution follows both the field and the point in
``forms.apply(u, p)``. Similarly, it follows ``Indexed.indices`` to reach a component
selector. Each local derivative rule chooses which tangents it needs.

UFLx derives ``is_terminal`` when it creates a concrete expression class.
An expression is terminal exactly when its class has no declared or inherited
value fields. A variadic operation with an empty operand tuple still has a
value field. A terminal may have structural dependencies such as a function
space. Extensions must omit ``is_terminal`` from their declarations.

Every concrete expression must declare or inherit the Boolean flag
``is_pointwise``. When it is true, evaluation can act on the operands at
the same spatial point. Declare the domain rule separately.

For example, ``Sum`` and ``IndexSum`` both use these declarations.

.. code-block:: python

   from uflx.extension import common_operand_domain

   is_pointwise = True
   domain = property(common_operand_domain)

Construction evaluates the expression's ``domain`` property.
``common_operand_domain`` checks that all value operands with a domain share
one and returns that domain. It returns ``None`` if all are domain-free.
Integration and field evaluation supply their own domain rules.

If the result has a different domain but the inputs must still agree, check
them explicitly.

.. code-block:: python

   from uflx.extension import common_operand_domain

   # Inside an expression class with a domain-independent result
   domain = None

   def _validate(self):
       _ = common_operand_domain(self)

The static properties ``value_shape``, ``scalar_type`` and ``domain`` remain
abstract on ``AbstractExpression``. A class can implement them with a
constant, a computed property or an implementation inherited from its base.

By default, ``AbstractExpression`` collects the free indices of its value
operands in order of first occurrence and checks that their extents agree.
Index binders override ``free_indices`` to remove the indices they bind.

Multilinearity and operator arguments
-------------------------------------

Suppose ``F`` takes a single argument. In ``F + F`` the two occurrences
share that argument. In ``F * F`` they take independent arguments. Both
expressions can share the same node for ``F``.

The distinction follows from the linearity of the operations. A block
lists value fields in which an operation is jointly real-linear when
the other fields are fixed. Addition has a single block.

.. code-block:: python

   # Sum
   first: AbstractExpression = value()
   second: AbstractExpression = value()
   linear_in = ((first, second),)

Multiplication is linear in each operand separately.

.. code-block:: python

   # Product
   first: AbstractExpression = value()
   second: AbstractExpression = value()
   linear_in = ((first,), (second,))

Each inner tuple holds the fields in which the operation is jointly linear.
The two positions in ``Product(a, a)`` remain distinct even though both
contain ``a``.

.. code-block:: python

   first, second = Product.value_fields
   assert Product.linear_in == ((first,), (second,))
   assert Product(a, a).linear_in is Product.linear_in

The declaration describes the operation on its immediate fields.
Linearity in a bound argument also depends on how that argument occurs
in the body. For example, ``operator(u * v, u, v)`` is linear in each of
its two arguments. In ``operator(u * v, (u, v))`` the pair is a single
argument. Doubling the pair multiplies the product by four.

Each block contributes one copy of its operands' argument spaces. Within
a block these spaces must agree, including tuple grouping. Application
supplies successive arguments to the blocks in order. For example, if
``F`` takes a velocity-pressure pair, ``F + F`` takes one pair and
``F * F`` takes two pairs.

The derivative varies one block at a time and adds the results. An
independent block contributes zero and can be skipped. Dependence is
tested on the original operands before substituting the point. At
:math:`(a,b)` in direction :math:`(h,k)`, the one block of ``Sum`` gives
:math:`h+k`. The two blocks of ``Product`` give :math:`hb+ak`. A coefficient
with no argument slots still varies. For example, in :math:`xF` the
coefficient :math:`x` contributes no argument slots but contributes
:math:`(Dx)F` to the derivative.

The interpreter checks a static ``linear_in`` tuple at class definition.
Each block must be nonempty and each value field can appear at most once.
When the grouping depends on construction data, an extension can use
``functools.cached_property``. The interpreter checks the result on the
instance.

.. code-block:: python

   @cached_property
   def linear_in(self) -> tuple[tuple[object, ...], ...]:
       first, second = self.value_fields
       if self.joint:
           return ((first, second),)
       return ((first,), (second,))

Fields outside the blocks receive no arguments. The derivative evaluates
them at the point without taking their tangents. For example,
``Conditional`` selects between the two varied branches using the predicate
evaluated at the point.

.. code-block:: python

   # Conditional
   predicate: AbstractExpression = value()
   true_value: AbstractExpression = value()
   false_value: AbstractExpression = value()
   linear_in = ((true_value, false_value),)

If other fields also contribute to the derivative, supply an explicit
forward rule. It takes precedence over the block rule. For example,
``Division`` is linear in its numerator for fixed denominator, yet the
quotient rule must also account for a varying denominator.

Local derivative rules
----------------------

Implement ``forward_derivative(self, at, d, depends)`` for a local
forward rule. Call the three functions on the original operands. For
example, the quotient rule can skip the denominator's tangent when it is
independent of the variable.

.. code-block:: python

   def forward_derivative(self, at, d, depends):
       a, b = self.numerator, self.denominator
       c = at(b)
       if not depends(b):
           return d(a) / c
       return (d(a) - at(a) / c * d(b)) / c

For a directional derivative, ``at(e)`` substitutes the point,
``d(e)`` computes the variation along the supplied direction, and
``depends(e)`` checks for free dependence before that substitution. For
spatial partials of pointwise nodes, ``at(e)`` returns ``e`` and
``depends(e)`` checks whether it has a domain.

The forward rule receives the callbacks positionally. A rule can leave a
callback unused, for example ``forward_derivative(self, at, d, _depends)``.

Binding and application rules
-----------------------------

By default each group in ``linear_in`` receives one argument list. Without
declared groups, all value fields share a single argument list. Sharing
arguments alone supplies no derivative rule. Structural application
freshens bound names and supplies all selected fields in one rebuild.

Some nodes have their own signatures. A ``Restriction`` has no open
arguments. A ``DirectionalDerivative`` evaluates the body's argument spaces
at the differentiation point. Applying it supplies values to the body
alone, keeping the point and direction fixed.

An explicit ``Operator`` appends its declared argument spaces to those of
its body. In ``operator(F * G, w)``, where ``F`` and ``G`` each take one
argument, the body receives the first two positions and the declaration of
``w`` receives the third. The same positions select spaces during
validation and values during application. Use ``apply(f, _, _, c)`` with
``from functools import Placeholder as _`` to supply only the outer slot.

To apply this operator to ``(a, b, c)``, first substitute ``c`` for the bound
``w`` in the body. Then supply ``(a, b)`` to that body. A free occurrence
of ``w`` inside ``a`` or ``b`` therefore stays free.

Conjugation also defines its own ``expand_application`` to transform
the supplied values. Structural application requires a signature derived
from the blocks. An extension that overrides ``argument_spaces`` must
provide its own rule to expand applications.

Defining extensions
-------------------

.. automodule:: uflx.extension
   :members: binding, label, operand, value, dtype_kind, unconjugated_space
   :undoc-members:

Core nodes
----------

.. automodule:: uflx.nodes
   :members:
   :undoc-members:

Basix nodes
-----------

The Python API documents :class:`~uflx_basix.cells.BasixCell` and
:func:`~uflx_basix.spaces.function_space`.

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

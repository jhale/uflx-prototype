# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Public JAX tracing for UFLx expressions and forms."""

from functools import partial

from uflx.algorithms import expression_operands, is_statically_empty_sum
from uflx.nodes import Absolute, AbstractExpression, Determinant, Division, Gradient, Inverse

from ._evaluation.external import Pointwise
from ._evaluation.finite_elements.tables import basis_tables
from ._evaluation.kernel import build_kernel, check_inputs
from ._specializations.reference_tensor import reference_tensor_kernel

__all__ = ["Pointwise", "basis_tables", "trace"]


def _shared_jacobians(expression):
    # Find the pair before reference-tensor specialization separates the cell factors.
    densities, inverse_factors = set(), set()
    pending, seen = [expression], set()
    while pending:
        node = pending.pop()
        if node in seen or is_statically_empty_sum(node):
            continue
        seen.add(node)
        pending.extend(expression_operands(node))
        match node:
            case Absolute(Determinant(Gradient() as J)) if (
                J.value_shape in ((2, 2), (3, 3)) and J.scalar_type == "real"
            ):
                densities.add(J)
            case Inverse(J) | Division(_, Determinant(J)):
                inverse_factors.add(J)
    return frozenset(densities & inverse_factors)


def trace(expression: AbstractExpression, *inputs):
    """Return a JAX-traceable function for an expression or form.

    Each Basix form slot contributes a leading tensor axis in declaration order.
    The axis follows the space's packed local DOF order, including all cell slots.
    A product of Basix spaces concatenates its members' DOFs on one axis.
    Use uflx.forms.apply or partial to take an action on a specific field.

    Call the kernel with one value per declared input, followed by one value for
    each form slot without a Basix basis. A field input takes its coefficients,
    a domain input takes an evaluation point, and a free index takes its component.
    A runtime array input takes a buffer with the declared shape and exact dtype.
    Arithmetic between buffers and numerical literals uses JAX type promotion.

    With apply_quadrature, declare the runtime point and weight arrays as inputs.
    Their shapes determine any shared symbolic extent. An explicitly supplied
    extent must be a static integer that agrees with the inferred size.
    An unexpanded reference integral can also take its (points, weights) pair as an input.
    For a mesh with different cell types, declare (integral, reference_cell)
    inputs for the respective rules. A point integral is evaluated exactly.

    A sampled expression can read an ordinary runtime_array of basis values or
    gradients. Declare that operand as an input and supply its array to the kernel.
    For expressions that retain finite-element fields, basis_tables(expression)
    discovers optional inputs accepting request.element.tabulate(request.order, points).
    Close over a fixed rule or precomputed table in a Python function before JIT.
    The compiler tabulates the basis at fixed sampling points during kernel construction.
    Lower symbolic derivatives and physical integrals before tracing. The returned
    kernel supports JAX differentiation of its numerical inputs.

    For separable real forms, fixed quadrature sums over reference basis functions
    are precomputed and contracted with the cell data at evaluation.

    A blocked Basix field accepts flat DOFs or one block per scalar basis DOF.
    Unselected free indices become leading array axes in free-index order.
    An external operation takes a JAX-traceable implementation. Field operands
    are callable. Wrap the implementation in Pointwise to receive their values
    at the current point. Bind fixed inputs with functools.partial. To sample a
    particular cell, pull the expression back to its reference cell before tracing.
    """
    check_inputs(expression, inputs)
    ordinary = partial(build_kernel, shared_jacobians=_shared_jacobians(expression))
    kernel = reference_tensor_kernel(expression, inputs, ordinary) or ordinary(expression, inputs)
    kernel.inputs = inputs
    return kernel

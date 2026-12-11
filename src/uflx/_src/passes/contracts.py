# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Optional structural checks at existing lowering boundaries.

These checks assume valid input nodes. They neither run transformations nor
check mathematical declarations or downstream compiler capabilities. A contract
is simply a function returning violations; an empty tuple means it is satisfied.
Stored geometry, spaces and labels are outside the expression traversal and must
be checked separately when exposed. Each shared expression is reported once.
"""

from __future__ import annotations

from collections.abc import Callable

from ..algorithms.traversal import everywhere, preorder
from ..nodes import (
    Absolute,
    AbstractExpression,
    Apply,
    Boolean,
    BroadcastTo,
    Complex,
    ComponentTensor,
    Conditional,
    Conjugate,
    Conormal,
    Coordinate,
    Curl,
    Determinant,
    DirectionalDerivative,
    Divergence,
    Division,
    Float,
    Form,
    Function,
    Gradient,
    ImaginaryPart,
    Indexed,
    IndexSum,
    Integer,
    Integral,
    Inverse,
    LessThan,
    Logarithm,
    Mesh,
    Power,
    Product,
    PullBack,
    PushForward,
    RealPart,
    ReferenceValue,
    SquareRoot,
    Sum,
    Tensor,
    Zero,
)
from ..nodes.static import field_terminal
from ..rules.coordinates import piola_law
from ..rules.gradients import gradient_remains
from ..rules.pullbacks import pullback_remains
from ..rules.structural import application_retained
from ..typing.nodes import ContractViolation


def _violations(
    expression: AbstractExpression, rule: Callable[[AbstractExpression], str | None]
) -> tuple[ContractViolation, ...]:
    return tuple(
        (node, reason) for node in preorder(expression) if (reason := rule(node)) is not None
    )


def _derivative(node: AbstractExpression) -> str | None:
    return "directional derivative remains" if isinstance(node, DirectionalDerivative) else None


def _reference_integral(node: AbstractExpression) -> str | None:
    if (reason := _derivative(node)) is not None:
        return reason
    if (
        isinstance(node, Integral)
        and isinstance(node.integration_domain, Mesh)
        and node.domain is None
    ):
        return "mesh integral remains"
    return None


def derivatives_expanded(expression: AbstractExpression) -> tuple[ContractViolation, ...]:
    """Check that no directional derivatives remain in expression operands.

    Actions, spatial operators and mesh integrals are permitted. This does not
    certify preservation of an input's original spatial notation or domains.
    """
    return _violations(expression, _derivative)


def reference_integration(expression: AbstractExpression) -> tuple[ContractViolation, ...]:
    """Check the derivative-free boundary after mesh integral expansion.

    Full mesh integrals and directional derivatives must be expanded. Partial
    integrals over mesh factors, actions, gradients and pull-backs are permitted. No quadrature rule
    or basis tabulation capability is required. This is a cumulative recipe
    boundary, not the postcondition of integral expansion on arbitrary input.
    """
    return _violations(expression, _reference_integral)


def core_normal_form(expression: AbstractExpression) -> tuple[ContractViolation, ...]:
    """Diagnose violations of the interpreter's existing core normal form.

    Delegate allowed-node patterns to the existing predicate. Accepted terminal
    operations may need later compiler/library processing; that is not checked.
    """
    return _violations(
        expression,
        lambda node: (
            None
            if _allowed_in_core_normal_form(node)
            else f"{type(node).__name__} is outside core normal form"
        ),
    )


def _allowed_in_core_normal_form(e: AbstractExpression) -> bool:
    # The core normal form of the Evaluation chapter.
    match e:
        case (
            Boolean()
            | LessThan()
            | Conditional()
            | Integer()
            | Float()
            | Complex()
            | Zero()
            | Power()
            | Absolute()
            | Conjugate()
            | RealPart()
            | ImaginaryPart()
            | SquareRoot()
            | Logarithm()
            | BroadcastTo()
            | Tensor()
            | Indexed()
            | ComponentTensor()
            | IndexSum()
            | Inverse()
            | Determinant()
            | Coordinate()
            | Conormal()
            | Function()
            | Form()
            | ReferenceValue()
            | PushForward()
        ):
            return True
        case Sum() | Product() | Division():
            return e.value_shape == ()
        case _ if field_terminal(e):
            return True
        case Divergence() | Curl():
            return piola_law(e) is not None
        case Gradient(f, p):
            return gradient_remains(f, p)
        case Integral(_, p):
            return e.domain is not None or not isinstance(p, Mesh)
        case PullBack():
            return pullback_remains(e)
        case Apply(form, _):
            return application_retained(form)
        case _:
            return False


def in_core_normal_form(e: AbstractExpression) -> bool:
    return everywhere(e, _allowed_in_core_normal_form)

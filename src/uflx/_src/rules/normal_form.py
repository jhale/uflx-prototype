# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Recognise the core normal form without importing the lowering passes."""

from __future__ import annotations

from typing import TypeGuard

from .. import nodes
from ..algorithms.traversal import canonical_values
from ..binding.occurrence import occurs
from ..nodes.domains import ambient_dimension
from ..nodes.static import field_terminal
from .applications import requires_application
from .coordinates import piola_law
from .gradients import gradient_remains
from .pullbacks import pullback_remains


def requires_reference_integration(
    e: nodes.AbstractExpression, *, varying: tuple[nodes.Variable, ...] = ()
) -> TypeGuard[nodes.Integral]:
    """Expand complete mesh integrals and products whose geometry varies."""
    if not isinstance(e, nodes.Integral) or e.domain is not None:
        return False

    match e.integration_domain:
        case nodes.Domain() as D if nodes.is_parametrised(D):
            return True
        case tuple() as factors:
            return any(occurs(v, factors) for v in varying)
        case _:
            return False


def allowed_in_core_normal_form(e: nodes.AbstractExpression) -> bool:
    # The core normal form of the Evaluation chapter.
    match e:
        case (
            nodes.Boolean()
            | nodes.LessThan()
            | nodes.Conditional()
            | nodes.Integer()
            | nodes.Float()
            | nodes.Complex()
            | nodes.Zero()
            | nodes.Power()
            | nodes.Absolute()
            | nodes.Conjugate()
            | nodes.RealPart()
            | nodes.ImaginaryPart()
            | nodes.SquareRoot()
            | nodes.Logarithm()
            | nodes.Tensor()
            | nodes.Indexed()
            | nodes.ComponentTensor()
            | nodes.IndexSum()
            | nodes.Inverse()
            | nodes.Determinant()
            | nodes.Coordinate()
            | nodes.Variable()
            | nodes.Operator()
        ):
            return True

        case nodes.Sum() | nodes.Product() | nodes.Division():
            return e.value_shape == ()
        case _ if field_terminal(e):
            return True
        case nodes.Curl(domain=nodes.Domain(dimension=2) as D) if (
            not nodes.is_parametrised(D) and ambient_dimension(D) == 3
        ):
            return True
        case nodes.Divergence() | nodes.Curl():
            return piola_law(e) is not None
        case nodes.Gradient(f, p):
            return gradient_remains(f, p)
        case nodes.Integral():
            return not requires_reference_integration(e)
        case nodes.PullBack():
            return pullback_remains(e)
        case nodes.Application():
            return not requires_application(e)
        case _:
            return False


def in_core_normal_form(e: nodes.AbstractExpression) -> bool:
    return all(map(allowed_in_core_normal_form, canonical_values(e)))

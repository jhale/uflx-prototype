# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Recognise the core normal form without importing the lowering passes."""

from __future__ import annotations

from .. import nodes
from ..algorithms.traversal import everywhere
from ..nodes.static import field_terminal
from .coordinates import piola_law
from .gradients import gradient_remains
from .pullbacks import pullback_remains
from .structural import application_retained


def requires_reference_integration(e: nodes.Integral) -> bool:
    """Only complete mesh integrals are expanded at the reference boundary."""
    return e.domain is None and isinstance(e.integration_domain, nodes.Mesh)


def requires_application(e: nodes.Partial) -> bool:
    return () in e.arguments or not application_retained(e.form)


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
            | nodes.Function()
            | nodes.Form()
            | nodes.ReferenceValue()
            | nodes.PushForward()
        ):
            return True

        case nodes.Sum() | nodes.Product() | nodes.Division():
            return e.value_shape == ()
        case _ if field_terminal(e):
            return True
        case nodes.Divergence() | nodes.Curl():
            return piola_law(e) is not None
        case nodes.Gradient(f, p):
            return gradient_remains(f, p)
        case nodes.Integral():
            return not requires_reference_integration(e)
        case nodes.PullBack():
            return pullback_remains(e)
        case nodes.Partial():
            return not requires_application(e)
        case _:
            return False


def in_core_normal_form(e: nodes.AbstractExpression) -> bool:
    return everywhere(e, allowed_in_core_normal_form)

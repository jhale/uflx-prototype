# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Geometry exposure probes against finite differences and independent field data."""

import pytest

from uflx._src.binding.occurrence import occurs_in_metadata
from uflx.arithmetic import num
from uflx.binding import occurs, replace
from uflx.calculus import coordinate, directional_derivative, gradient
from uflx.forms import form, function, partial
from uflx.passes import apply_derivatives, expand_applications, lower
from uflx_basix.spaces import function_space

from ..testutil import integrate
from ..uflx.spaces import space
from .shape_derivatives import D, functionals, p1, v0, v1, x0, x1


def test_geometry_dependence_is_detected_even_with_value_dependence():
    f = functionals()["area"] * x0
    assert occurs_in_metadata(x0, f)


def test_unknown_geometry_dependent_space_is_rejected():
    u = function(space("unknown-physical", D, scalar_type="real"), "u")
    with pytest.raises(ValueError, match="unresolved geometry or space dependence"):
        apply_derivatives(directional_derivative(u, x0, v0, at=x0))
    # An unused declaration still carries its parameter-space dependency.
    assert occurs(x0, form(num(1), u))


def test_ordinary_coefficient_derivative_preserves_geometry():
    V = space("physical-coefficient", D, scalar_type="real")
    u, w = function(V, "u"), function(V, "w")
    assert not occurs_in_metadata(u, u * u)
    assert apply_derivatives(directional_derivative(u * u, u, w, at=u)) is w * u + u * w


def test_dependent_binder_spaces_are_explicitly_unsupported():
    u = function(space("dependent-parameter", D, scalar_type="real"), "u")
    with pytest.raises(ValueError, match="argument space depends"):
        form(u, x0, u)
    with pytest.raises(ValueError, match="variable spaces must be independent"):
        directional_derivative(u, (x0, u), (v0, u), at=(x0, u))


def test_nested_hidden_geometry_derivative_is_resolved_inside_out():
    inner = directional_derivative(functionals()["area"], x0, v0, at=x0)
    nested = apply_derivatives(directional_derivative(inner, x1, v1, at=x1))
    staged = apply_derivatives(
        directional_derivative(
            apply_derivatives(directional_derivative(functionals()["area"], x0, v0, at=x0)),
            x1,
            v1,
            at=x1,
        )
    )
    assert nested is staged


def test_dependent_inherited_slots_are_also_rejected():
    u = function(space("dependent-inner-parameter", D, scalar_type="real"), "u")
    with pytest.raises(ValueError, match="argument space depends"):
        form(form(u, u), x0)


def test_application_preserves_a_shape_derivatives_slot_space():
    V = function_space(D, p1, p1)
    u, v, p = (function(V, label) for label in ("u", "v", "p"))
    residual = form(integrate(gradient(u, D) @ gradient(v, D), D), v)
    variation = directional_derivative(residual, x0, v0)
    action = partial(variation, p)
    assert expand_applications(action) is action
    staged = partial(apply_derivatives(variation), p)
    assert lower(action) is lower(staged)


def test_shape_derivative_exposes_the_mesh_at_its_point():
    position = coordinate(D)
    variation = directional_derivative(position, x0, v0)
    assert (variation + position).domain is D
    moved = replace(D, {x0: v1})
    assert directional_derivative(position, x0, v0, at=v1).domain is moved


def test_only_complete_products_with_varying_geometry_expand():
    from uflx._src.passes.integrals import expand_reference_integrals
    from uflx.algorithms import walk
    from uflx.nodes import Integral, Partial
    from uflx.passes import expand_integrals

    domain = (D, D)
    complete = integrate(coordinate(domain)[0], domain)
    assert expand_integrals(complete) is complete
    assert expand_reference_integrals(complete, varying=(v0,)) is complete

    expanded = expand_reference_integrals(complete, varying=(x0,))
    pieces = [
        node
        for node in walk(expanded)
        if isinstance(node, Partial) and isinstance(node.form, Integral)
    ]
    # The two cells of D give four ordered choices, even with repeated factors.
    assert len(pieces) == 4
    assert all(piece.form.integration_domain == (D[0].source, D[0].source) for piece in pieces)

    outer = D[0].source
    partial_product = integrate(coordinate((domain, outer))[0], domain)
    assert expand_reference_integrals(partial_product, varying=(x0,)) is partial_product

# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Geometry exposure probes against finite differences and independent field data."""

import pytest

from uflx import domains, geometry, nodes, spaces
from uflx._src.binding.occurrence import occurs_in_metadata
from uflx.arithmetic import num
from uflx.binding import occurs, replace, value_substitution
from uflx.calculus import coordinate, directional_derivative, gradient, integral
from uflx.forms import apply, compose, operator, variable
from uflx.geometry import pull_back
from uflx.passes import apply_derivatives, expand_applications, lower
from uflx_basix.spaces import function_space

from ..uflx.spaces import space
from .shape_derivatives import D, K, functionals, p1, v0, v1, x0, x1


def test_moving_points_and_fixed_reference_coefficients():
    X = spaces.tensor_product_space(function_space(K, p1), spaces.euclidean_space(2))
    x, h = variable("x", X), variable("h", X)
    target = domains.domain("Ω", 2, spaces.euclidean_space(2))
    mesh = domains.parametrised_domain(x, target)
    mapping = geometry.Coordinates(K, x, target)
    P = spaces.expansion(function_space(mesh, p1))
    u_hat = variable("u", P.argument_spaces[0])
    u = apply(P, u_hat)
    a = variable("a", spaces.function_space("W", target, spaces.euclidean_space()))

    fixed = lower(pull_back(u, mesh[0]))
    moving = pull_back(a, mapping)
    assert fixed is u_hat
    assert isinstance(moving, nodes.PullBack)

    with pytest.raises(
        TypeError, match="coordinate map, cell inclusion or inverse parametrisation"
    ):
        pull_back(u, mesh)

    with pytest.raises(ValueError, match="pull-back target"):
        pull_back(a, mesh[0])

    with pytest.raises(ValueError, match="pull-back target"):
        pull_back(u, mapping)

    substitute = value_substitution({x: h})
    assert substitute(fixed) is fixed
    assert substitute(moving) is pull_back(a, geometry.Coordinates(K, h, target))

    assert isinstance(lower(directional_derivative(fixed, x, h)), nodes.Zero)
    assert lower(directional_derivative(moving, x, h)) is lower(pull_back(gradient(a), mapping) @ h)


def test_single_cell_reference_reads_expose_geometry():
    X = spaces.tensor_product_space(function_space(K, p1), spaces.euclidean_space(2))
    x, h = variable("x", X), variable("h", X)
    mesh = domains.parametrised_domain(x)
    P = spaces.expansion(function_space(mesh, p1))
    u_hat = variable("u", P.argument_spaces[0])
    u = apply(P, u_hat)

    def variation(field):
        return lower(directional_derivative(pull_back(field, mesh[0]), x, h))

    assert isinstance(variation(u * u), nodes.Zero)
    assert variation(coordinate(mesh)) is h
    local = pull_back(gradient(u), mesh[0])
    assert variation(gradient(u)) is lower(directional_derivative(local, x, h))


def test_reference_read_on_several_cells_needs_a_slot_for_geometry():
    P = spaces.expansion(function_space(D, p1, p1))
    u = apply(P, variable("u", P.argument_spaces[0]))
    with pytest.raises(TypeError, match="cell inclusion"):
        pull_back(gradient(u), D)

    for i in (0, 1):
        direct = pull_back(gradient(u), D[i])
        assert lower(directional_derivative(direct, x0, v0)) is lower(
            directional_derivative(lower(direct), x0, v0)
        )


def test_geometry_dependence_is_detected_even_with_value_dependence():
    f = functionals()["area"] * x0
    assert occurs_in_metadata(x0, f)


def test_unknown_geometry_dependent_space_is_rejected():
    u = variable("u", space("unknown-physical", D, scalar_type="real"))
    with pytest.raises(ValueError, match="unresolved geometry or space dependence"):
        apply_derivatives(directional_derivative(u, x0, v0, at=x0))
    # An unused declaration still carries its parameter-space dependency.
    assert occurs(x0, operator(num(1), u))


def test_ordinary_coefficient_derivative_preserves_geometry():
    V = space("physical-coefficient", D, scalar_type="real")
    u, w = variable("u", V), variable("w", V)
    assert not occurs_in_metadata(u, u * u)
    assert apply_derivatives(directional_derivative(u * u, u, w, at=u)) is w * u + u * w


def test_dependent_binder_spaces_are_explicitly_unsupported():
    u = variable("u", space("dependent-parameter", D, scalar_type="real"))
    with pytest.raises(ValueError, match="argument space depends"):
        operator(u, x0, u)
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
    u = variable("u", space("dependent-inner-parameter", D, scalar_type="real"))
    with pytest.raises(ValueError, match="argument space depends"):
        operator(operator(u, u), x0)


def test_application_preserves_a_shape_derivatives_slot_space():
    V = function_space(D, p1, p1)
    u, v = variable("u", V), variable("v", V)
    residual = operator(integral(gradient(u, D) @ gradient(v, D), D), v)
    P = spaces.expansion(V)
    residual = compose(residual, P)
    u_hat, p = (variable(label, P.argument_spaces[0]) for label in ("u", "p"))
    residual = value_substitution({u: apply(P, u_hat)})(residual)
    variation = directional_derivative(residual, x0, v0)
    action = apply(variation, p)
    assert variation.argument_spaces == (p.space,)
    assert expand_applications(action).argument_spaces == ()
    staged = apply(apply_derivatives(variation), p)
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
    from uflx.nodes import Integral
    from uflx.passes import expand_integrals

    domain = (D, D)
    complete = integral(coordinate(domain)[0], domain)
    assert expand_integrals(complete) is complete
    assert expand_reference_integrals(complete, varying=(v0,)) is complete

    expanded = expand_reference_integrals(complete, varying=(x0,))
    pieces = [node for node in walk(expanded) if isinstance(node, Integral)]
    # The two cells of D give four ordered choices, even with repeated factors.
    assert len(pieces) == 4
    assert all(piece.integration_domain == (D[0].source, D[0].source) for piece in pieces)

    outer = D[0].source
    partial_product = integral(coordinate((domain, outer))[0], domain)
    assert expand_reference_integrals(partial_product, varying=(x0,)) is partial_product

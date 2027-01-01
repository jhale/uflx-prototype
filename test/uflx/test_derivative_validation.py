# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Admissibility belongs to the derivative; slot declarations belong to Operator."""

import pytest

from uflx._src.nodes import ConjugateSpace
from uflx.arithmetic import conjugate, num
from uflx.calculus import coordinate, curl, directional_derivative, divergence, gradient, integral
from uflx.forms import apply, operator, variable
from uflx.nodes import AbstractExtent, Variable
from uflx.passes import apply_derivatives, lower
from uflx.spaces import dual_space, euclidean_space
from uflx.tensors import broadcast_to, determinant, identity, index, tensor

from .spaces import space


@pytest.fixture
def variables():
    V = space("validation", None)
    return tuple(variable(V, label) for label in ("u", "v", "w", "z"))


@pytest.mark.parametrize(
    "arguments,message",
    [
        (lambda u, v, w, z: (u, (), (), ()), "at least two"),
        (lambda u, v, w, z: (u, (u,), (u,), (w,)), "at least two"),
        (lambda u, v, w, z: (u, u, (u,), w), "tuple structure"),
        (lambda u, v, w, z: (u, (u, v), (u,), (w, z)), "tuple structure"),
        (lambda u, v, w, z: (u, (u, u), (u, v), (w, z)), "distinct"),
        (lambda u, v, w, z: (u, u, tensor((num(1), num(2))), w), "value shape"),
        (lambda u, v, w, z: (u, u, operator(v, v), w), "argument spaces"),
    ],
)
def test_rejected_derivative_inputs(variables, arguments, message):
    with pytest.raises(ValueError, match=message):
        body, wrt, point, direction = arguments(*variables)
        directional_derivative(body, wrt, direction, at=point)


def test_real_variable_rejects_complex_point_but_mixed_variables_are_valid(variables):
    u, _, w, _ = variables
    R = space("real-validation", None, scalar_type="real")
    r, s = variable(R, "r"), variable(R, "s")
    with pytest.raises(ValueError, match="scalar type"):
        directional_derivative(r, r, s, at=num(1j))
    d = directional_derivative(r * u, (r, u), (s, w), at=(r, u))
    assert d.scalar_type == "complex"
    assert d.argument_spaces == ()
    # A real direction in a compatible space is admissible for a complex variable.
    assert operator(directional_derivative(u, u, s, at=u), s).argument_spaces == (R,)
    with pytest.raises(ValueError, match="one scalar type"):
        operator(d, (s, w))


def test_directions_are_expressions_not_declarations(variables):
    u, v, w, z = variables
    d = directional_derivative(u * v, (u, v), (w, conjugate(z)), at=(u, v))
    assert d.argument_spaces == ()
    assert directional_derivative(u, u, w, at=w + num(1)).point is w + num(1)
    # Repeated directions are valid; repeated form declarations are not.
    d = directional_derivative(u * v, (u, v), (w, w), at=(u, v))
    with pytest.raises(ValueError, match="operator binders must be distinct"):
        operator(d, (w, w))
    with pytest.raises(ValueError, match="operator arguments"):
        operator(d, conjugate(u * w))


def test_point_support_and_no_support():
    V = space("supported", euclidean_space(2))
    u, w = variable(V, "u"), variable(V, "w")
    other = variable(space("other-domain", euclidean_space(3)), "a")
    with pytest.raises(ValueError, match="domain"):
        directional_derivative(u, u, w, at=other)
    for point in (num(2), variable(V, "a")):
        assert operator(directional_derivative(u, u, w, at=point), w).argument_spaces == (V,)


def test_pointwise_parameter_domains_and_nested_derivatives():
    line = euclidean_space(1)
    t = coordinate(line)[0]
    F = variable(euclidean_space(2, 2), "F")
    I = identity(2)
    W = determinant(F)
    for point, direction in ((t * I, I), (I, t * I), (t * I, t * I)):
        d = directional_derivative(W, F, direction, at=point)
        assert d.domain is line
        assert apply_derivatives(d).domain is line

    q = variable(euclidean_space(), "q")
    first = directional_derivative(q * q * q, q, num(1))
    second = directional_derivative(first, q, num(1), at=t)
    assert second.domain is apply_derivatives(second).domain is line
    with pytest.raises(ValueError, match="domains differ"):
        directional_derivative(W, F, coordinate(euclidean_space(2))[0] * I, at=t * I)
    r = variable(q.space, "r")
    nonlocal_law = directional_derivative(integral(r * r, line), r, num(1), at=q)
    for law in (integral(q * q, line), gradient(q, line), nonlocal_law):
        d = directional_derivative(law, q, num(1), at=t)
        assert d.domain is line
        for expand in (apply_derivatives, lower):
            with pytest.raises(ValueError, match="pointwise"):
                expand(d)
    with pytest.raises(ValueError, match="domain"):
        apply(operator(q, q), t)


def test_pointwise_law_rejects_parameter_dependent_dimensions_and_nonlocal_applications():
    class ParameterExtent(AbstractExtent):
        identifier = "test.ParameterExtent"
        size: Variable

    q = variable(euclidean_space(), "q")
    r = variable(q.space, "r")
    line = euclidean_space(1)
    t = coordinate(line)[0]
    varying_shape = directional_derivative(broadcast_to(q, (ParameterExtent(q),)), q, num(1), at=t)
    nonlocal_application = directional_derivative(
        apply(operator(integral(r, line), r), q), q, num(1), at=t
    )
    with pytest.raises(ValueError, match="shape or index"):
        apply_derivatives(varying_shape)
    with pytest.raises(ValueError, match="pointwise"):
        apply_derivatives(nonlocal_application)


def test_map_valued_variable_is_bindable(variables):
    u, _, _, _ = variables
    operator_space = ConjugateSpace(dual_space(u.space))
    x, h = variable(operator_space, "x"), variable(operator_space, "h")
    assert apply_derivatives(directional_derivative(x, x, h, at=x)) is h
    assert operator(x, x).argument_spaces == (*x.argument_spaces, operator_space)


def test_dual_variable_accepts_symbolic_form_point(variables):
    u, v, _, _ = variables
    D = dual_space(u.space)
    x, h = variable(D, "load"), variable(D, "direction")
    point = operator(conjugate(v), conjugate(v))
    F = apply(x, conjugate(u))
    assert operator(directional_derivative(F, x, h, at=point), h).argument_spaces == (D,)
    with pytest.raises(ValueError, match="argument spaces"):
        directional_derivative(F, x, h, at=operator(v, v))


def test_family_extents_are_checked_between_body_points_and_directions(variables):
    u, v, w, z = variables
    k = index("family-validation")
    a = tensor((num(1), num(2)))[k]
    b = tensor((num(1), num(2), num(3)))[k]
    with pytest.raises(ValueError, match="inconsistent extents"):
        directional_derivative(u * a, u, w, at=b)
    with pytest.raises(ValueError, match="inconsistent extents"):
        directional_derivative(u * v, (u, v), (w, z), at=(a, b))
    with pytest.raises(ValueError, match="inconsistent extents"):
        directional_derivative(u, u, b, at=a)
    assert directional_derivative(u * a, u, w, at=a).free_indices == ((k, 2),)


def test_free_indices_follow_first_occurrence_in_nested_operands(variables):
    u, v, w, _ = variables
    i, j, k, l = (index(name) for name in ("i", "j", "k", "l"))
    a = tensor((num(1), num(2)))
    point = ((a[j], a[k]), a[i])
    direction = ((a[i], a[l]), a[j])
    derivative = directional_derivative(u * a[k], ((u, v), w), direction, at=point)
    assert derivative.free_indices == ((k, 2), (j, 2), (i, 2), (l, 2))


def test_explicit_binding_adds_slots_after_existing_slots(variables):
    u, v, w, z = variables
    F = operator(u * w, w)
    out = operator(directional_derivative(F, u, z, at=num(2)), z)
    assert out.argument_spaces == (u.space, u.space)
    # u*v is holomorphic, so its full differential can be bound complex-linearly.
    joint = operator(directional_derivative(u * v, (u, v), (w, z), at=(num(2), num(3))), (w, z))
    assert joint.argument_spaces == ((u.space, v.space),)


def test_only_one_derivative_primitive_is_exported():
    import uflx.calculus as calculus

    assert "directional_derivative" in calculus.__all__
    assert "gateaux_derivative" not in calculus.__all__
    assert not hasattr(calculus, "gateaux_derivative")


def test_different_slots_may_have_different_scalar_types(variables):
    u, _, _, _ = variables
    r = variable(space("real-slot", None, scalar_type="real"), "r")
    f = operator(u * r, u, r)
    assert f.argument_spaces == (u.space, r.space)


@pytest.mark.parametrize("op", [gradient, divergence, curl])
def test_spatial_derivatives_infer_each_field_domain(op):
    D, E = euclidean_space(2), euclidean_space(3)
    u, v = coordinate(D), coordinate(E)
    assert op(u) is op(u, D)
    assert op((u, (v, u))) == (op(u, D), (op(v, E), op(u, D)))

    constant = tensor((num(1), num(2)))
    with pytest.raises(ValueError, match="cannot infer a spatial domain"):
        op((u, constant))
    assert op((u, constant), D) == (op(u, D), op(constant, D))


def test_gradient_uses_one_product_domain_for_all_fields():
    D, E = euclidean_space(1), euclidean_space(2)
    x = coordinate((D, E))
    assert gradient((x, x), (D, E)) == (gradient(x), gradient(x))
    with pytest.raises(ValueError):
        gradient((coordinate(D), coordinate(E)), (D, E))

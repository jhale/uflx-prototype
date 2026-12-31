# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import pytest

from uflx import calculus, forms, geometry
from uflx.arithmetic import num
from uflx.calculus import coordinate, directional_derivative
from uflx.forms import function, value_space
from uflx.passes import apply_derivatives
from uflx.tensors import index, tensor
from uflx_extensions.external_operators import (
    apply_external_derivatives,
    external_operator,
    jvp,
    operation,
    output_type,
    vjp,
)

from ..uflx.spaces import space
from .operations import Energy, EnergyTangent


def test_operation_signature():
    def preserve(operands):
        (x,) = operands
        return output_type(x.value_shape, x.scalar_type, x.domain)

    def norm_type(operands):
        (x,) = operands
        if len(x.value_shape) != 1:
            raise ValueError("expected a vector")
        return output_type((), "real", x.domain)

    law = operation("square", 1, preserve)
    assert law is operation("square", arity=1, output_type=preserve)
    domain = value_space((2,))
    x = coordinate(domain)
    assert external_operator(law, x).output_type == ((2,), "real", domain)
    norm = operation("norm", 1, norm_type)
    assert external_operator(norm, x).output_type == ((), "real", domain)
    with pytest.raises(ValueError, match="expects 1 operands"):
        external_operator(law, x, x)
    with pytest.raises(ValueError, match="expected a vector"):
        external_operator(norm, x[0])
    with pytest.raises(ValueError, match="different output type rule"):
        operation("square", 1, norm_type)


def test_pullback_index_selects_operand_type_and_validates_seed():
    domain = value_space((2,))
    x = coordinate(domain)
    scale = num(2)
    law = operation("scaled_norm", 2, lambda operands: output_type((), "real", domain))
    pullback = law.vjp_operator()
    operands = (scale, x, num(1))
    assert external_operator(pullback[0], *operands).output_type == ((), "real", domain)
    assert external_operator(pullback[1], *operands).output_type == ((2,), "real", domain)
    with pytest.raises(ValueError, match="invalid external VJP operand"):
        external_operator(pullback[2], *operands)
    with pytest.raises(ValueError, match="output shape"):
        external_operator(pullback[1], scale, x, x)
    with pytest.raises(ValueError, match="scalar type"):
        external_operator(pullback[1], scale, x, num(1j))
    with pytest.raises(ValueError, match="domain"):
        external_operator(pullback[1], scale, x, coordinate(value_space((1,)))[0])


def test_jvp_operator_receives_points_then_directions():
    V = space("R", None, scalar_type="real")
    x, y, a, b, h, k = (function(V, name) for name in "xyabhk")
    energy = external_operator(Energy(), x, y)
    derivative = directional_derivative(energy, (x, y), (h, k), at=(a, b))
    action = apply_derivatives(derivative)
    assert action is external_operator(EnergyTangent(), a, b, h, k)
    assert apply_external_derivatives(derivative) is action
    combined = directional_derivative(energy + x, (x, y), (h, k), at=(a, b))
    assert apply_derivatives(combined) is action + h
    second = apply_derivatives(directional_derivative(action, a, h, at=a))
    assert second.operation is EnergyTangent().jvp_operator()


def test_operator_inherits_free_indices_from_its_operands():
    i, j = index("i"), index("j")
    data = tensor((num(2), num(3)))
    operator = external_operator(Energy(), data[j], data[i])
    assert operator.free_indices == ((j, 2), (i, 2))


@pytest.mark.parametrize("action", [jvp, vjp])
def test_action_point_defaults_to_variable_and_is_keyword_only(action):
    u, a, h = (function(value_space(), name) for name in "uah")
    assert action(u * u, u, h) is action(u * u, u, h, at=u)
    assert action(u * u, u, h, at=a) is not action(u * u, u, h)
    with pytest.raises(TypeError):
        action(u * u, u, a, h)


def test_adjoint_pairs_components_before_integration():
    D = geometry.domain("D", 2, 2)
    W = forms.function_space("W", D, ())
    u = function(W, "u")
    law = operation("vector_law", 1, lambda operands: output_type((2,), "real", D))
    field = external_operator(law, u)
    seed = tensor((num(1), num(2)))
    I = calculus.integral(forms.dual_space(W))
    expected = vjp(field, u, seed)
    paired = forms.form(forms.partial(I, expected.opened.body), *expected.opened.arguments)

    for Z in (forms.tensor_product(W, value_space((2,))), forms.function_space("W", D, (2,))):
        operator = calculus.integral_operator(Z, D)
        assert vjp(forms.partial(operator, field), u, seed) == paired

# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Tensor arithmetic stays explicit until scalar component lowering."""

import pytest

from uflx.arithmetic import num
from uflx.forms import symmetric
from uflx.geometry import euclidean_space
from uflx.optimisation import simplify
from uflx.tensors import identity, tensor

from .library import runtime_array


def test_value_basis():
    assert euclidean_space().basis is tensor((num(1),))
    assert euclidean_space((3,)).basis is identity(3)
    assert euclidean_space((2, 0)).basis.value_shape == (0, 2, 0)
    E = euclidean_space((2, 3)).basis
    assert E.value_shape == (6, 2, 3)
    assert simplify(E[4, 1, 1]) is num(1)
    assert simplify(E[4, 0, 1]) is num(0)


def test_symmetric_value_basis_uses_lower_triangle_order():
    E = symmetric(euclidean_space((3, 3))).basis
    assert E.value_shape == (6, 3, 3)
    assert simplify(E[4, 2, 1]) is simplify(E[4, 1, 2]) is num(1)
    assert simplify(E[4, 2, 2]) is num(0)


@pytest.mark.parametrize("operation", [lambda a, b: a + b, lambda a, b: a * b, lambda a, b: a / b])
def test_invalid_tensor_operands(operation):
    with pytest.raises(ValueError):
        operation(runtime_array("a", (2,)), runtime_array("b", (3,)))

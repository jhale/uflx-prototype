# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Broadcasting preserves value axes, family indices and lazy empty values."""

import pytest

from uflx.nodes import Boolean, ComponentTensor, Zero
from uflx.optimisation import reduce_tensors
from uflx.tensors import broadcast_to, index, tensor

from .library import RuntimeArray, RuntimeExtent


@pytest.mark.parametrize("source,target", [((2,), ()), ((2,), (3,)), ((0,), (1,)), ((), (-1,))])
def test_invalid_shapes(source, target):
    with pytest.raises(ValueError):
        broadcast_to(Zero(source, (), (), "real"), target)


def test_repeated_axes_are_not_bound_names():
    n = RuntimeExtent("n")
    v = tensor((Boolean(True), Boolean(False)))
    expr = broadcast_to(v, (n, n, 2))
    assert isinstance(expr, ComponentTensor)
    (i,) = expr.bound()
    j = index("j")
    assert expr.opened.axes == (((), n), ((), n), (i, 2))
    assert expr is ComponentTensor(v[j], (((), n), ((), n), (j, 2)))
    assert expr.scalar_type == "boolean"
    assert broadcast_to(v, v.value_shape) is v


def test_repetition_extent_is_not_a_fixed_selector():
    v = RuntimeArray("v", (2,))
    empty = broadcast_to(v[0], (0,))
    assert reduce_tensors(empty).value_shape == (0,)

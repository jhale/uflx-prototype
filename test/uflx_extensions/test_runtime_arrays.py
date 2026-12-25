# SPDX-License-Identifier: MIT
"""Runtime lengths in ordinary array forms."""

import pytest

from uflx.forms import form, function
from uflx.tensors import index
from uflx_extensions.runtime_arrays import array_space, runtime_extent


def test_extent_as_scalar_and_axis() -> None:
    n = runtime_extent("n")
    x = function(array_space((2, n)), "x")
    i = index("i")
    assert dict(x[0, i].free_indices) == {i: n}
    kernel = form(x / n, (x,))
    assert kernel.value_shape == (2, n)
    assert kernel.opened.body == kernel.bound()[0] / n
    with pytest.raises(ValueError, match="nonnegative"):
        _ = array_space((-1, n))

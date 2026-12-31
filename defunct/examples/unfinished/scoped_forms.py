# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Run with PYTHONPATH=src python examples/unfinished/scoped_forms.py."""

from uflx.binding import open_scope, replace
from uflx.calculus import directional_derivative
from uflx.forms import form, function, partial, value_space
from uflx.passes import expand_applications
from uflx.tensors import component_tensor, index, index_sum, tensor


def example():
    V = value_space()
    x, y, w = (function(V, name) for name in "xyw")

    # Renaming the argument leaves the free coefficient unchanged.
    F = form(x * w, x)
    assert F is form(y * w, y)
    assert F.free_functions == (w,)

    shared = (y + w) * w
    A = form(x * shared, x)
    assert A.opened.body.second is shared

    # A free coefficient can use the same name as a source argument.
    G = replace(F, {w: x})
    assert G.free_functions == (x,)
    assert expand_applications(partial(G, y)) is y * x

    # The second slot becomes the first remaining slot.
    H = form(x * y + w, x, y)
    R = expand_applications(partial(H, y))
    assert expand_applications(partial(R, x)) is y * x + w

    # Bind one index for a squared norm and two for an outer product.
    a = tensor((x, y))
    i, j = index("i"), index("j")
    square = index_sum(a[i] * a[i], i)
    outer = component_tensor(a[i] * a[j], i, j)
    assert square is index_sum(a[j] * a[j], j)
    assert outer is component_tensor(a[j] * a[i], j, i)

    # Inspect the same names twice, then transform a fresh copy of the summand.
    assert square.opened is square.opened
    body, (k,) = open_scope(square)
    assert body is a[k] * a[k]
    weighted = index_sum(w * body, k)
    assert weighted is index_sum(w * (a[i] * a[i]), i)

    # Only the index binds. The second axis repeats each component three times.
    repeated = component_tensor(a[i], i, 3)
    view = open_scope(repeated)
    assert view.axes == (*view.indices, 3)
    assert component_tensor(view.body, *view.axes) is repeated

    # The point and direction lie outside the derivative's scope.
    derivative = directional_derivative(w * w, w, y, at=x)
    body, u = open_scope(derivative)
    assert body is u * u
    assert directional_derivative(body, u, derivative.direction, at=derivative.point) is derivative

    print("Free coefficients", tuple(v.label for v in G.free_functions))
    print("After supplying y", expand_applications(partial(G, y)))
    print("Squared norm and outer product shapes", square.value_shape, outer.value_shape)
    print("Derivative point", derivative.point)


if __name__ == "__main__":
    example()

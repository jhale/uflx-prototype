# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Run with PYTHONPATH=src python examples/unfinished/scoped_forms.py."""

from uflx import scoped
from uflx.binding import open_scope, replace
from uflx.calculus import directional_derivative
from uflx.forms import apply, form, function, partial
from uflx.geometry import euclidean_space
from uflx.passes import expand_applications
from uflx.tensors import component_tensor, index, index_sum, tensor


def example():
    V = euclidean_space()
    x, y, w = (function(V, name) for name in "xyw")

    # Python parameter names are local. Both styles produce ordinary forms.
    F = form(V, lambda u: u * w)
    assert F is form(x * w, (x,))
    assert F.free_functions == (w,)

    shared = (y + w) * w
    A = form(V, lambda u: u * shared)
    assert A is form(V, lambda v: v * shared)
    assert A.opened.body.second is shared

    # A free coefficient can use the same name as a source argument.
    G = replace(F, {w: x})
    assert G.free_functions == (x,)
    assert partial(G, {0: y}) is y * x
    assert expand_applications(apply(G, (y,))) is y * x

    # The second slot becomes the first remaining slot.
    H = form((V, V), lambda u, v: u * v + w)
    R = partial(H, {0: y})
    assert partial(R, {0: x}) is y * x + w

    # Index and derivative builders produce ordinary symbolic expressions.
    a = tensor((x, y))
    square = scoped.index_sum(lambda i: a[i] * a[i])
    outer = scoped.component_tensor(lambda i, j: a[i] * a[j])
    derivative = scoped.directional_derivative(lambda u: u * u, at=x, direction=y)

    # Explicit names and builder parameters give the same interned objects.
    i, j = index("i"), index("j")
    assert square is index_sum(a[i] * a[i], (i,))
    assert outer is component_tensor(a[i] * a[j], (i, j))
    assert derivative is directional_derivative(w * w, w, x, y)

    # Inspect the same names twice, then transform a fresh copy of the summand.
    assert square.opened is square.opened
    body, (k,) = open_scope(square)
    assert body is a[k] * a[k]
    weighted = index_sum(w * body, (k,))
    assert weighted is index_sum(w * (a[i] * a[i]), (i,))

    # Only the index binds. The second axis repeats each component three times.
    repeated = component_tensor(a[i], (i, 3))
    view = open_scope(repeated)
    assert view.axes == (*view.indices, 3)
    assert component_tensor(*view) is repeated

    # The point and direction lie outside the derivative's scope.
    body, u = open_scope(derivative)
    assert body is u * u
    assert directional_derivative(body, u, derivative.point, derivative.direction) is derivative

    print("Free coefficients", tuple(v.label for v in G.free_functions))
    print("After supplying y", partial(G, {0: y}))
    print("Squared norm and outer product shapes", square.value_shape, outer.value_shape)
    print("Derivative point", derivative.point)


if __name__ == "__main__":
    example()

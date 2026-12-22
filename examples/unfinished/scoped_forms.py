# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Run with PYTHONPATH=src python examples/unfinished/scoped_forms.py."""

from uflx import scoped
from uflx.forms import function
from uflx.geometry import euclidean_space
from uflx.passes import expand_applications
from uflx.tensors import tensor


def example():
    V = euclidean_space()
    x, y, w = (function(V, name) for name in "xyw")

    # Use named arguments or introduce them with a Python function.
    F = scoped.form(x * w, (x,))
    assert F.arguments == (x,)
    assert F.free_functions == (w,)
    assert F.expression is x * w
    assert F.named is scoped.form(V, lambda x: x * w).named

    # The two views use ordinary UFLx nodes and share the free subtree.
    shared = (y + w) * w
    A = scoped.form(x * shared, (x,))
    B = scoped.form(V, lambda u: u * shared)
    assert A.scope is B.scope
    assert type(A.scope.expression) is type(A.expression)
    assert A.scope.expression.second is shared

    # After replacement, x is both a selector and a free coefficient.
    G = scoped.replace(F, {w: x})
    assert G.arguments == (x,)
    assert G.free_functions == (x,)
    assert scoped.partial(G, {x: y}) is y * x
    assert expand_applications(scoped.apply(G, (y,))) is y * x

    # G.named is an ordinary UFLx form. Its declaration keeps the two roles
    # distinct when inspecting the body or handing it to an existing pass.
    (bound,) = G.named.arguments
    assert bound is not x
    assert G.expression is bound * x

    # Supply some arguments now and keep the others for later.
    H = scoped.form((V, V), lambda x, y: x * y + w)
    R = scoped.partial(H, {x: y})
    assert R.arguments == (y,)
    assert scoped.partial(R, {y: x}) is y * x + w

    # Index and derivative builders produce ordinary symbolic expressions.
    a = tensor((x, y))
    square = scoped.index_sum(lambda i: a[i] * a[i])
    outer = scoped.component_tensor(lambda i, j: a[i] * a[j])
    derivative = scoped.directional_derivative(lambda u: u * u, at=x, direction=y)

    print("Selectors", tuple(v.label for v in G.arguments))
    print("Free coefficients", tuple(v.label for v in G.free_functions))
    print("After supplying y", scoped.partial(G, {x: y}))
    print("Squared norm and outer product shapes", square.value_shape, outer.value_shape)
    print("Derivative point", derivative.point)


if __name__ == "__main__":
    example()

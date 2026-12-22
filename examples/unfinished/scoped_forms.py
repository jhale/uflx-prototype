# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Keep user-facing argument names outside the shared mathematical scope.

Run with PYTHONPATH=src python examples/unfinished/scoped_forms.py.
This sketch handles full application of flat, unindexed function arguments.
"""

from dataclasses import dataclass, replace

from uflx._src.binding.locally_nameless import Scope, abstract, instantiate, materialise, substitute
from uflx.binding import alpha_equivalent
from uflx.forms import form, function
from uflx.geometry import euclidean_space
from uflx.nodes import Function


@dataclass(frozen=True)
class NamedForm:
    arguments: tuple[Function, ...]
    scope: Scope

    def supply(self, values):
        if values.keys() != set(self.arguments):
            raise ValueError("supply exactly the declared arguments")
        return materialise(instantiate(self.scope, tuple(values[x] for x in self.arguments)))

    def replace_free(self, mapping):
        return replace(self, scope=substitute(self.scope, mapping))


def named_form(body, *arguments):
    return NamedForm(arguments, abstract(form(body, arguments)))


def example():
    V = euclidean_space()
    x, y, w = (function(V, label) for label in "xyw")
    f = named_form(x * w, x)
    g = named_form(y * w, y)

    # Different public selectors, identical interned mathematics.
    assert f.arguments != g.arguments
    assert f.scope is g.scope

    # x now plays two roles. The selector still refers to the original slot.
    changed = f.replace_free({w: x})
    assert changed.scope.body is f.scope.body
    assert changed.supply({x: y}) is y * x

    # The ordinary named representation needs a distinct binder here.
    rendered = materialise(changed.scope)
    assert rendered.arguments != (x,)
    assert alpha_equivalent(rendered, form(y * x, (y,)))

    print("Original body", f.scope.body)
    print("Original free terms", f.scope.captures)
    print("Updated free terms", changed.scope.captures)
    print("After supplying y", changed.supply({x: y}))


if __name__ == "__main__":
    example()

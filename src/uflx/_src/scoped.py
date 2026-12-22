# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Experimental named forms with selectors independent of lexical declarations."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import TypeAlias, overload

from . import forms, nodes, types
from .algorithms.rewriting import complete_family
from .algorithms.traversal import walk_graph
from .binding.locally_nameless import abstract, instantiate, is_bound
from .binding.substitution import freshen
from .binding.substitution import replace as structural_replace
from .nodes.forms import entry_space
from .nodes.structure import operands
from .nodes.validation import merge_indices

_Entry: TypeAlias = types.Argument[nodes.Function | nodes.Conjugate]
_Value: TypeAlias = types.Argument[nodes.AbstractExpression]


@dataclass(frozen=True)
class Form:
    """Use arguments for selection and named for inspection, arithmetic and lowering.

    When a selector also occurs free, named.arguments contains a distinct
    declaration for it. Only the selector belongs in a call to partial.
    """

    arguments: tuple[_Entry, ...]
    named: nodes.Form

    def __post_init__(self) -> None:
        if len(set(self.arguments)) != len(self.arguments):
            raise ValueError("form selectors must be distinct")
        if tuple(map(entry_space, self.arguments)) != tuple(map(entry_space, self.named.arguments)):
            raise ValueError("selectors must match the declared spaces and grouping")

    @cached_property
    def scope(self) -> nodes.Form:
        """The same form with a canonical internal name for each bound variable."""
        return abstract(self.named)

    @property
    def expression(self) -> nodes.AbstractExpression:
        """The open expression. Its bound variables are listed in named.arguments."""
        return self.named.expression

    @property
    def argument_spaces(self) -> tuple[types.Argument[nodes.AbstractFunctionSpace], ...]:
        return self.named.argument_spaces

    @cached_property
    def free_functions(self) -> tuple[nodes.Function, ...]:
        """Free function operands in first-occurrence order, excluding labels and types."""
        return tuple(
            n
            for n in walk_graph((self.scope,), operands)
            if isinstance(n, nodes.Function) and not is_bound(n)
        )


@overload
def form(expression: nodes.AbstractExpression | Form, arguments: tuple[_Entry, ...]) -> Form: ...


@overload
def form(
    expression: nodes.AbstractFunctionSpace | tuple[nodes.AbstractFunctionSpace, ...],
    arguments: Callable[..., nodes.AbstractExpression | Form],
) -> Form: ...


def form(
    expression: nodes.AbstractExpression
    | Form
    | nodes.AbstractFunctionSpace
    | tuple[nodes.AbstractFunctionSpace, ...],
    arguments: tuple[_Entry, ...] | Callable[..., nodes.AbstractExpression | Form],
) -> Form:
    """Bind named arguments, or evaluate a Python function once on symbolic variables."""
    if callable(arguments):
        from .scoped_builders import build_form

        if isinstance(expression, Form | nodes.AbstractExpression):
            raise TypeError("a form builder needs one space per argument")
        return build_form(expression, arguments)
    if isinstance(expression, Form):
        expression = expression.named
    if not isinstance(expression, nodes.AbstractExpression):
        raise TypeError("expected a symbolic expression")
    return Form(arguments, forms.form(expression, arguments))


def apply(form: Form, arguments: tuple[_Value, ...]) -> nodes.AbstractExpression:
    """Construct an ordinary lazy UFLx application in positional order."""
    return forms.apply(form.named, arguments)


def partial(form: Form, mapping: Mapping[_Entry, _Value]) -> Form | nodes.AbstractExpression:
    """Supply any subset of the original selectors, preserving the others."""
    if len(mapping) == 0:
        return form
    if any(key not in form.arguments for key in mapping):
        raise ValueError("selector is not an outer argument entry")

    remaining = tuple(k for k in form.arguments if k not in mapping)
    # Only retained declarations need names in the output. A supplied value
    # can mention a retained selector, so freshen the named view in that case.
    named = form.named
    if remaining != ():
        named = freshen(named, tuple(mapping.values()))
    declarations = dict(zip(form.arguments, named.arguments, strict=True))
    supplied, retained = forms.prepare_arguments(
        named, {declarations[k]: v for k, v in mapping.items()}
    )
    values = tuple(supplied.get(name, name) for name in named.bound())
    body = instantiate(form.scope, values)
    indices = merge_indices(named.free_indices, *(v.free_indices for v in supplied.values()))
    body = complete_family(indices, body)
    return Form(remaining, nodes.Form(body, retained)) if remaining != () else body


def replace(form: Form, mapping: Mapping[nodes.Base, types.Construction]) -> Form:
    """Rewrite the named construction while keeping selectors for unchanged slot types."""
    changed = structural_replace(form.named, mapping)
    if changed is form.named:
        return form
    if not isinstance(changed, nodes.Form):
        raise TypeError("a scoped form replacement must produce a form")
    # Keep the public names when rewriting the body. A changed space requires
    # a new typed selector, which the construction rewrite already supplies.
    if form.named in mapping:
        return Form(changed.arguments, changed)
    selectors = tuple(
        old if entry_space(old) == entry_space(new) else new
        for old, new in zip(form.arguments, changed.arguments, strict=True)
    )
    return Form(selectors, changed)

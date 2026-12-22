# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Stage Python callables once using separate symbols for nested builders."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from inspect import Parameter, signature
from typing import TypeVar

from . import nodes, tensors
from .binding.occurrence import occurs
from .binding.substitution import freshen, rename_bound
from .scoped import Form

_depth = ContextVar("uflx.scoped.depth", default=0)
_T = TypeVar("_T")
_Binder = TypeVar("_Binder", bound=nodes.AbstractExpression)
_Name = nodes.Function | nodes.Index


def _parameters(builder: Callable[..., object]) -> tuple[str, ...]:
    parameters = tuple(signature(builder).parameters.values())
    if parameters == () or any(
        p.kind not in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
        for p in parameters
    ):
        raise TypeError("a builder requires fixed positional parameters")
    return tuple(p.name for p in parameters)


def _call(builder: Callable[..., _T], symbols: tuple[nodes.Base, ...]) -> _T:
    token = _depth.set(_depth.get() + 1)
    try:
        return builder(*symbols)
    finally:
        _depth.reset(token)


def _publish(binder: _Binder, body: nodes.AbstractExpression, names: tuple[_Name, ...]) -> _Binder:
    """Keep parameter names when safe. Never expose a reusable staging symbol."""
    variables = binder.bound()
    hints: dict[_Name, _Name] = {
        variable: name
        for variable, name in zip(variables, names, strict=True)
        if not occurs(name, body)
    }
    if len(hints) > 0:
        binder = rename_bound(binder, hints)
    if len(hints) < len(variables):
        binder = freshen(binder, variables)
    return binder


def build_form(
    space: nodes.AbstractFunctionSpace | tuple[nodes.AbstractFunctionSpace, ...],
    builder: Callable[..., nodes.AbstractExpression | Form],
) -> Form:
    spaces = space if isinstance(space, tuple) else (space,)
    names = _parameters(builder)
    if len(names) != len(spaces):
        raise ValueError("expected one space for each builder parameter")
    variables = tuple(
        nodes.Function(V, ("uflx.builder", _depth.get(), i)) for i, V in enumerate(spaces)
    )
    body = _call(builder, variables)
    selectors = tuple(nodes.Function(V, name) for V, name in zip(spaces, names, strict=True))
    expression = body.named if isinstance(body, Form) else body
    named = _publish(nodes.Form(expression, variables), expression, selectors)
    return Form(selectors, named)


def _indexed(
    builder: Callable[..., nodes.AbstractExpression],
    bind: Callable[[nodes.AbstractExpression, tuple[nodes.Index, ...]], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    names = _parameters(builder)
    axes = tuple(nodes.Index(("uflx.builder", _depth.get(), i)) for i, _ in enumerate(names))
    body = _call(builder, axes)
    return _publish(bind(body, axes), body, tuple(nodes.Index(name) for name in names))


def index_sum(builder: Callable[..., nodes.AbstractExpression]) -> nodes.AbstractExpression:
    """Sum over one index per positional parameter."""
    return _indexed(builder, tensors.index_sum)


def component_tensor(builder: Callable[..., nodes.AbstractExpression]) -> nodes.AbstractExpression:
    """Construct one tensor axis per positional parameter."""
    return _indexed(builder, tensors.component_tensor)


def directional_derivative(
    builder: Callable[[nodes.Function], nodes.AbstractExpression],
    *,
    at: nodes.Function,
    direction: nodes.AbstractExpression,
) -> nodes.DirectionalDerivative:
    """Bind the builder parameter in the expression only."""
    (name,) = _parameters(builder)
    variable = nodes.Function(at.space, ("uflx.builder", _depth.get(), 0))
    body = _call(builder, (variable,))
    derivative = nodes.DirectionalDerivative(body, variable, at, direction)
    return _publish(derivative, body, (nodes.Function(at.space, name),))

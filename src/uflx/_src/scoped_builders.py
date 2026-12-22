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
from typing import TypeVar, final

from . import nodes, tensors, types

_depth = ContextVar("uflx.scoped.depth", default=0)
_T = TypeVar("_T")


@final
class BuilderParameter(nodes.Base):
    """Temporary variables cannot coincide with ordinary string or tuple labels."""

    identifier = "uflx.BuilderParameter"
    depth: int
    position: int


def _arity(builder: Callable[..., object]) -> int:
    parameters = tuple(signature(builder).parameters.values())
    if parameters == () or any(
        p.kind not in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
        for p in parameters
    ):
        raise TypeError("a builder requires fixed positional parameters")
    return len(parameters)


def _call(builder: Callable[..., _T], symbols: tuple[types.Argument[nodes.Base], ...]) -> _T:
    token = _depth.set(_depth.get() + 1)
    try:
        return builder(*symbols)
    finally:
        _depth.reset(token)


def stage_form(
    space: types.Argument[nodes.AbstractFunctionSpace],
    builder: Callable[..., nodes.AbstractExpression],
) -> tuple[nodes.AbstractExpression, tuple[types.Argument[nodes.Function], ...]]:
    """Evaluate once with temporary parameters distinct from any captured slots."""
    from .forms import function

    spaces = space if isinstance(space, tuple) else (space,)
    if _arity(builder) != len(spaces):
        raise ValueError("expected one space for each builder parameter")
    variables = tuple(
        function(V, (BuilderParameter(_depth.get(), i),)) for i, V in enumerate(spaces)
    )
    return _call(builder, variables), variables


def _indexed(
    builder: Callable[..., nodes.AbstractExpression],
    bind: Callable[[nodes.AbstractExpression, tuple[nodes.Index, ...]], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    axes = tuple(nodes.Index((BuilderParameter(_depth.get(), i),)) for i in range(_arity(builder)))
    body = _call(builder, axes)
    return bind(body, axes)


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
    from .calculus import directional_derivative as differentiate

    if _arity(builder) != 1:
        raise ValueError("expected one derivative parameter")
    variable = nodes.Function(at.space, (BuilderParameter(_depth.get(), 0),))
    body = _call(builder, (variable,))
    return differentiate(body, variable, at, direction)

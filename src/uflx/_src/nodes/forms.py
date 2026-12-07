# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import TYPE_CHECKING, final

import numpy as np
from typing_extensions import override

from ..typing import Argument, NumericalScalarType
from .arguments import argument_leaves, map_argument
from .arithmetic import Conjugate
from .caching import cached
from .expressions import AbstractExpression, BindingExpression
from .scalar_types import numerical_type
from .spaces import AbstractFunctionSpace

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..typing.nodes import ArgumentSpaces, Construction, FormEntry, Transform
    from .domains import AbstractDomain
    from .indices import AbstractExtent, Index
    from .maps import DomainMap
    from .meshes import CellMap, MappedFunctionSpace, SideMap
    from .topology import AbstractTopology


def entry_function(m: Function | Conjugate) -> Function:
    # The function v of an entry v or conjugate(v).
    f = m.operand if isinstance(m, Conjugate) else m
    if not isinstance(f, Function):
        raise ValueError("form arguments must be functions or their conjugates")
    return f


def entry_space(entry: FormEntry) -> Argument[AbstractFunctionSpace]:
    # The space of v, the conjugate of the space for conjugate(v), and a tuple for a tuple entry.
    from ..spaces import conjugated

    def space(m: Function | Conjugate) -> AbstractFunctionSpace:
        V = entry_function(m).space
        return conjugated(V) if isinstance(m, Conjugate) else V

    return map_argument(space, entry)


@final
class Function(AbstractExpression):
    identifier = "uflx.Function"
    is_terminal = True
    is_pointwise = False
    requires_matching_domains = False
    labels = ("label",)
    value_fields = index_fields = binding_fields = scope = commuting = ()
    space: AbstractFunctionSpace
    label: str | tuple[Construction, ...]

    @property
    @cached
    def mapped_space(self) -> MappedFunctionSpace | None:
        from .meshes import mapped_representation

        return mapped_representation(self.space)

    def expand_pullback(self, mapping: DomainMap | CellMap | SideMap) -> AbstractExpression | None:
        from ..rules.coordinates import mapped_field
        from .maps import PullBack
        from .meshes import CellMap

        match mapping:
            case CellMap(parent=self.domain) if (field := mapped_field(self)) is not None:
                return PullBack(field, mapping)
            case _:
                return None

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.space.value_shape

    @property
    @cached
    def argument_spaces(self) -> ArgumentSpaces:
        return self.space.argument_spaces

    @property
    @cached
    def scalar_type(self) -> NumericalScalarType:
        return self.space.scalar_type

    @property
    @cached
    def domain(self) -> AbstractDomain | AbstractTopology | None:
        return self.space.domain

    @property
    @cached
    def free_indices(self) -> tuple[()]:
        return ()


@final
class Form(BindingExpression[Function]):
    identifier = "uflx.Form"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False
    value_fields = commuting = ("expression",)
    binding_fields = ("arguments",)
    scope = ("expression", "arguments")
    index_fields = labels = ()
    expression: AbstractExpression
    arguments: tuple[FormEntry, ...]

    def bind_arguments(
        self, arguments: tuple[Argument[AbstractExpression], ...]
    ) -> tuple[AbstractExpression, tuple[Argument[AbstractExpression], ...]]:
        """Supply this form's explicit slots and return its inherited arguments."""
        from ..forms import partial

        body = self.expression
        inherited = len(body.argument_spaces)
        if self.arguments != ():
            supplied = dict(zip(self.arguments, arguments[inherited:], strict=True))
            body = partial(self, supplied)
        return body, arguments[:inherited]

    def expand_application(
        self, arguments: tuple[Argument[AbstractExpression], ...]
    ) -> AbstractExpression:
        from ..forms import apply

        return apply(*self.bind_arguments(arguments))

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.expression.value_shape

    @property
    @cached
    def argument_spaces(self) -> ArgumentSpaces:
        # The arguments of the expression come first, then the entries.
        return self.expression.argument_spaces + tuple(map(entry_space, self.arguments))

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return self.expression.free_indices

    @property
    @cached
    def scalar_type(self) -> NumericalScalarType:
        return numerical_type(self.expression.scalar_type)

    @property
    @cached
    def domain(self) -> AbstractDomain | AbstractTopology | None:
        return self.expression.domain

    @override
    def _validate(self) -> None:
        from ..algorithms.occurrence import occurs
        from .validation import product_scalar_type

        # Cache the inherited output type while the immediate body is available.
        _ = self.value_shape
        domain = self.domain
        for space in self.argument_spaces[len(self.expression.argument_spaces) :]:
            _ = product_scalar_type(space)

        binders = self.bound()
        if len(set(binders)) != len(binders):
            raise ValueError("form binders must be distinct")
        if any(occurs(name, self.argument_spaces) for name in binders):
            raise ValueError("a form argument space depends on a bound function")
        if domain is not None and any(occurs(name, domain) for name in binders):
            raise ValueError("the form's output domain depends on a bound function")


@final
class Apply(AbstractExpression):
    identifier = "uflx.Apply"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False
    value_fields = ("form", "arguments")
    index_fields = labels = binding_fields = scope = commuting = ()
    form: AbstractExpression
    arguments: tuple[Argument[AbstractExpression], ...]

    def forward_derivative_with_dependencies(
        self,
        at: Transform,
        derivative: Transform,
        depends_on_variable: Callable[[AbstractExpression], bool],
    ) -> AbstractExpression:
        """Vary the form and each dependent argument slot in turn."""
        from ..arithmetic import total

        points = tuple(map_argument(at, slot) for slot in self.arguments)
        terms = []
        if depends_on_variable(self.form):
            terms.append(Apply(derivative(self.form), points))

        for i, slot in enumerate(self.arguments):
            if not any(map(depends_on_variable, argument_leaves(slot))):
                continue
            arguments = list(points)
            arguments[i] = map_argument(derivative, slot)
            terms.append(Apply(at(self.form), tuple(arguments)))

        # The pass has already returned a typed zero for an independent application.
        return total(terms)

    @property
    @override
    @cached
    def dtype(self) -> np.dtype | None:
        body, arguments = self.form, self.arguments
        while isinstance(body, Form) and any(
            arg.dtype is not None for arg in argument_leaves(arguments)
        ):
            body, arguments = body.bind_arguments(arguments)
        return body.dtype

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.form.value_shape

    @property
    @cached
    def argument_spaces(self) -> tuple[()]:
        return ()

    @property
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        arguments = (m for slot in self.arguments for m in argument_leaves(slot))
        from .static import free_indices

        return free_indices(self.form, *arguments)

    @property
    @cached
    def scalar_type(self) -> NumericalScalarType:
        return numerical_type(self.form.scalar_type)

    @property
    @cached
    def domain(self) -> AbstractDomain | AbstractTopology | None:
        return self.form.domain

    @override
    def _validate(self) -> None:
        from ..rules.structural import validate_indexed_application
        from .validation import admissible

        if self.arguments == () or len(self.arguments) != len(self.form.argument_spaces):
            raise ValueError("application must supply every argument slot")
        for space, value in zip(self.form.argument_spaces, self.arguments, strict=True):
            admissible(space, value)
        validate_indexed_application(self.form, self.arguments)

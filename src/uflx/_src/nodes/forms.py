# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar, final

import numpy as np
from typing_extensions import override

from ..rules.differentiation import linear_derivative
from ..typing import Argument, NumericalScalarType
from .arguments import argument_leaves, map_argument
from .arithmetic import Conjugate
from .caching import cached
from .expressions import AbstractExpression, BindingExpression
from .scalar_types import numerical_type
from .spaces import AbstractFunctionSpace
from .structure import ArgumentBlock, bind

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..typing.nodes import ArgumentSpaces, Construction, FormEntry, Transform
    from .domains import FieldDomain
    from .indices import AbstractExtent
    from .maps import DomainMap
    from .meshes import CellMap, MappedFunctionSpace, SideMap


_T = TypeVar("_T")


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
    operand_fields = ()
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
            case CellMap(target=self.domain) if (field := mapped_field(self)) is not None:
                return PullBack(field, mapping)
            case _:
                return None

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.space.value_shape

    @property
    @override
    @cached
    def argument_spaces(self) -> ArgumentSpaces:
        return self.space.argument_spaces

    @property
    @cached
    def scalar_type(self) -> NumericalScalarType:
        return self.space.scalar_type

    @property
    @cached
    def domain(self) -> FieldDomain | None:
        return self.space.domain


@final
class Form(BindingExpression[Function]):
    identifier = "uflx.Form"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False
    operand_fields = ("expression",)
    binding_fields = ("arguments",)
    labels = ()
    forward_derivative = linear_derivative
    arguments: tuple[FormEntry, ...]

    def split_arguments(self, values: tuple[_T, ...]) -> tuple[tuple[_T, ...], dict[FormEntry, _T]]:
        """Separate inherited slots and outer declarations for either spaces or values."""
        fields = bind(self, values)
        named = dict(zip(self.arguments, fields.get("arguments", ()), strict=True))
        return fields.get("expression", ()), named

    def bind_arguments(
        self, arguments: tuple[Argument[AbstractExpression], ...]
    ) -> tuple[AbstractExpression, tuple[Argument[AbstractExpression], ...]]:
        """Supply this form's explicit slots and return its inherited arguments."""
        from ..forms import partial

        inherited, named = self.split_arguments(arguments)
        # Substitute before applying the inherited slots to avoid capturing their values.
        body = partial(self, named) if len(named) != 0 else self.expression
        return body, inherited

    def expand_application(
        self, arguments: tuple[Argument[AbstractExpression], ...]
    ) -> AbstractExpression:
        from ..forms import apply

        return apply(*self.bind_arguments(arguments))

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.expression.value_shape

    @override
    def argument_blocks(self) -> tuple[ArgumentBlock, ...]:
        declared = ArgumentBlock(self.binding_fields, tuple(map(entry_space, self.arguments)))
        return (*super().argument_blocks(), declared)

    @property
    @cached
    def scalar_type(self) -> NumericalScalarType:
        return numerical_type(self.expression.scalar_type)

    @property
    @cached
    def domain(self) -> FieldDomain | None:
        return self.expression.domain

    @override
    def _validate(self) -> None:
        from ..algorithms.occurrence import occurs
        from .validation import product_scalar_type

        # Cache the inherited output type while the immediate body is available.
        _ = self.value_shape
        domain = self.domain
        _, named = self.split_arguments(self.argument_spaces)
        for space in named.values():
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
    operand_fields = ("form", "arguments")
    labels = ()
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
    @override
    @cached
    def argument_spaces(self) -> tuple[()]:
        return ()

    @property
    @cached
    def scalar_type(self) -> NumericalScalarType:
        return numerical_type(self.form.scalar_type)

    @property
    @cached
    def domain(self) -> FieldDomain | None:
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

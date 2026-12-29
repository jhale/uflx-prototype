# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, final

import numpy as np
from typing_extensions import override

from . import protocols, scalar_types
from .arguments import argument_leaves, map_argument
from .arithmetic import Conjugate
from .base import binding, bound_body, label, template, value
from .caching import cached
from .expressions import AbstractExpression
from .scalar_types import numerical_type
from .spaces import AbstractSpace
from .structure import ArgumentBlock, operand_fields

if TYPE_CHECKING:
    from .. import types
    from .indices import AbstractExtent
    from .maps import DomainMap, Inclusion


def entry_function(m: Function | Conjugate) -> Function:
    """Return the function v underlying a form argument v or conjugate(v)."""
    f = m.operand if isinstance(m, Conjugate) else m
    if not isinstance(f, Function):
        raise ValueError("form arguments must be functions or their conjugates")

    return f


def entry_space(
    entry: types.Argument[Function | Conjugate],
) -> types.Argument[AbstractSpace]:
    # The space of v, the conjugate of the space for conjugate(v), and a tuple for a tuple entry.
    from ..spaces import conjugated

    def space(m: Function | Conjugate) -> AbstractSpace:
        V = entry_function(m).space
        return conjugated(V) if isinstance(m, Conjugate) else V

    return map_argument(space, entry)


@final
class Function(AbstractExpression):
    identifier = "uflx.Function"
    is_pointwise = False

    space: AbstractSpace
    label: str | tuple[types.Construction, ...] = label()

    @property
    @cached
    def mapped_space(self) -> protocols.MappedFunctionSpace | None:
        from .mapped import mapped_representation

        return mapped_representation(self.space)

    def expand_pullback(
        self, mapping: DomainMap | Inclusion
    ) -> tuple[AbstractExpression, types.TransformationLaw] | None:
        """Read the stored reference coefficients and return the field's component law."""
        from ..maps import pull_back
        from ..transformations import is_physical_cell, reference_value
        from .domains import reference_topology

        if not is_physical_cell(mapping) or mapping.target != self.domain:
            return None

        space = self.mapped_space
        if space is None:
            return None

        cell = reference_topology(space.domain)[mapping.slot]
        return pull_back(reference_value(self, space), cell), space.law

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.space.value_shape

    @property
    @override
    @cached
    def argument_spaces(self) -> tuple[types.Argument[AbstractSpace], ...]:
        return self.space.argument_spaces

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return self.space.scalar_type

    @property
    @cached
    def domain(self) -> types.FieldDomain | None:
        return self.space.domain


@final
class Form(AbstractExpression):
    identifier = "uflx.Form"
    is_pointwise = False
    _body: AbstractExpression = bound_body()
    _arguments: tuple[types.Argument[Function | Conjugate], ...] = binding()
    linear_in = ((_body,),)

    @property
    @cached
    def opened(self) -> types.OpenForm:
        """The body and declarations used by read-only traversal of this form."""
        from .. import types

        return types.OpenForm._make(self._scope_values())

    @property
    def canonical(self) -> types.OpenForm:
        """Inspect the stored scope. Its slots are meaningful only within this binder."""
        return template(self).opened

    @override
    def bound(self) -> tuple[Function, ...]:
        return tuple(map(entry_function, argument_leaves(self.opened.arguments)))

    @property
    @cached
    def free_functions(self) -> tuple[Function, ...]:
        """Free function operands in first-occurrence order, excluding labels and types."""
        from ..algorithms.traversal import walk_graph
        from ..binding.occurrence import occurs_in_values
        from .structure import nodes_in

        return tuple(
            n
            for n in walk_graph((self,), lambda n: nodes_in(n, operand_fields(n)))
            if isinstance(n, Function) and occurs_in_values(n, self)
        )

    @property
    def arity(self) -> int:
        """Number of explicit argument groups, excluding inherited slots."""
        return len(self.canonical.arguments)

    def bind_arguments(
        self, arguments: tuple[types.Argument[AbstractExpression], ...]
    ) -> tuple[AbstractExpression, tuple[types.Argument[AbstractExpression], ...]]:
        """Supply this form's explicit slots and return its inherited arguments."""
        from ..binding.scope import instantiate

        if len(arguments) != len(self.argument_spaces):
            raise ValueError("binding requires one value per argument slot")

        # Inherited slots come first, but the outer declarations bind the body.
        start = len(arguments) - self.arity
        explicit = arguments[start:]
        body = instantiate(self, explicit) if explicit != () else self.opened.body

        return body, arguments[:start]

    def expand_application(
        self, arguments: tuple[types.Argument[AbstractExpression], ...]
    ) -> AbstractExpression:
        from ..forms import partial

        body, values = self.bind_arguments(arguments)
        return partial(body, *values)

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self._body.value_shape

    @override
    def argument_blocks(self) -> tuple[ArgumentBlock, ...]:
        declared = ArgumentBlock(
            self.binding_fields, tuple(map(entry_space, self.opened.arguments))
        )
        return (*super().argument_blocks(), declared)

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(self._body.scalar_type)

    @property
    @cached
    def domain(self) -> types.FieldDomain | None:
        return self._body.domain

    @override
    def _validate(self) -> None:
        from ..binding.occurrence import occurs
        from .validation import product_scalar_type

        # Cache the inherited output type while the immediate body is available.
        _ = self.value_shape
        domain = self.domain

        for entry in self._arguments:
            _ = product_scalar_type(entry_space(entry))

        binders = self.bound()
        if len(set(binders)) != len(binders):
            raise ValueError("form binders must be distinct")

        if any(occurs(name, self.argument_spaces) for name in binders):
            raise ValueError("a form argument space depends on a bound function")

        if domain is not None and any(occurs(name, domain) for name in binders):
            raise ValueError("the form's output domain depends on a bound function")


@final
class Partial(AbstractExpression):
    """Symbolic application. Each empty tuple represents one open argument slot."""

    identifier = "uflx.Partial"
    is_pointwise = False
    form: AbstractExpression = value()
    arguments: tuple[types.Argument[AbstractExpression], ...] = value()

    def forward_derivative(
        self,
        at: Callable[[AbstractExpression], AbstractExpression],
        d: Callable[[AbstractExpression], AbstractExpression],
        depends: Callable[[AbstractExpression], bool],
    ) -> AbstractExpression:
        """Vary the form and each dependent argument slot in turn."""
        from ..arithmetic import total
        from ..forms import apply_slots

        points = tuple(map_argument(at, slot) for slot in self.arguments)
        terms = []

        if depends(self.form):
            terms.append(apply_slots(d(self.form), points))

        for i, slot in enumerate(self.arguments):
            if not any(map(depends, argument_leaves(slot))):
                continue

            arguments = list(points)
            arguments[i] = map_argument(d, slot)
            terms.append(apply_slots(at(self.form), tuple(arguments)))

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
            if () in arguments:
                from ..rules.applications import complete_slots

                arguments, _ = complete_slots(self)

            body, arguments = body.bind_arguments(arguments)

        return body.dtype

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.form.value_shape

    @property
    @override
    @cached
    def argument_spaces(self) -> tuple[types.Argument[AbstractSpace], ...]:
        return tuple(
            space
            for space, arg in zip(self.form.argument_spaces, self.arguments, strict=True)
            if arg == ()
        )

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(self.form.scalar_type)

    @property
    @cached
    def domain(self) -> types.FieldDomain | None:
        return self.form.domain

    @override
    def _validate(self) -> None:
        from ..application_validation import validate_indexed_application
        from .validation import admissible

        if len(self.arguments) != len(self.form.argument_spaces) or all(
            arg == () for arg in self.arguments
        ):
            raise ValueError("expected one entry per slot and at least one supplied value")

        for space, argument in zip(self.form.argument_spaces, self.arguments, strict=True):
            if argument != ():
                admissible(space, argument)

        validate_indexed_application(self)

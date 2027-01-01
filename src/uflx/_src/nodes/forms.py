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

from . import scalar_types
from .arguments import argument_leaves, map_argument
from .arithmetic import Conjugate
from .base import binding, bound_body, label, template, value
from .caching import cached
from .expressions import AbstractExpression
from .scalar_types import numerical_type
from .spaces import AbstractSpace
from .structure import ArgumentBlock

if TYPE_CHECKING:
    from .. import types
    from .indices import AbstractExtent


def entry_variable(m: Variable | Conjugate) -> Variable:
    """Return the variable v underlying an operator argument v or conjugate(v)."""
    f = m.operand if isinstance(m, Conjugate) else m
    if not isinstance(f, Variable):
        raise ValueError("operator arguments must be variables or their conjugates")

    return f


def entry_space(
    entry: types.Argument[Variable | Conjugate],
) -> types.Argument[AbstractSpace]:
    # The space of v, the conjugate of the space for conjugate(v), and a tuple for a tuple entry.
    from ..spaces import conjugated

    def space(m: Variable | Conjugate) -> AbstractSpace:
        V = entry_variable(m).space
        return conjugated(V) if isinstance(m, Conjugate) else V

    return map_argument(space, entry)


@final
class Variable(AbstractExpression):
    """A named member of a space, including a field, array or functional."""

    identifier = "uflx.Variable"
    is_pointwise = False

    label: str | tuple[types.Construction, ...] = label()
    space: AbstractSpace

    @override
    def _validate(self) -> None:
        if not isinstance(self.space, AbstractSpace):
            raise TypeError("Expected a variable space")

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
class Operator(AbstractExpression):
    """An expression with explicit argument bindings, which may be nonlinear."""

    identifier = "uflx.Operator"
    is_pointwise = False
    _body: AbstractExpression = bound_body()
    _arguments: tuple[types.Argument[Variable | Conjugate], ...] = binding()
    target: AbstractSpace | tuple[()]
    linear_in = ((_body,),)

    @property
    @cached
    def opened(self) -> types.OpenOperator:
        """The body and declarations used by read-only traversal of this operator."""
        from .. import types

        return types.OpenOperator._make(self.scope_values())

    @property
    def canonical(self) -> types.OpenOperator:
        """Inspect the stored scope. Its slots are meaningful only within this binder."""
        return template(self).opened

    @override
    def bound(self) -> tuple[Variable, ...]:
        return tuple(map(entry_variable, argument_leaves(self.opened.arguments)))

    @property
    @cached
    def free_variables(self) -> tuple[Variable, ...]:
        """Free variable operands in first-occurrence order, excluding labels and types."""
        from ..binding.occurrence import free_variables

        return free_variables(self)

    @property
    def arity(self) -> int:
        """Number of explicit argument groups, excluding inherited slots."""
        return len(self.canonical.arguments)

    def bind_arguments(
        self, arguments: tuple[types.Argument[AbstractExpression], ...]
    ) -> tuple[AbstractExpression, tuple[types.Argument[AbstractExpression], ...]]:
        """Supply this operator's explicit slots and return its inherited arguments."""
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
        from ..forms import apply

        body, values = self.bind_arguments(arguments)
        return apply(body, *values)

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

        if self.target != ():
            from .validation import admissible

            if not isinstance(self.target, AbstractSpace):
                raise TypeError("Expected an operator target space")

            admissible(self.target, self._body)
            if any(occurs(v, self.target) for v in self.bound()):
                raise ValueError("An operator target cannot depend on its arguments")

        for entry in self._arguments:
            _ = product_scalar_type(entry_space(entry))

        binders = self.bound()
        if len(set(binders)) != len(binders):
            raise ValueError("operator binders must be distinct")

        if any(occurs(name, self.argument_spaces) for name in binders):
            raise ValueError("an operator argument space depends on a bound variable")

        if domain is not None and any(occurs(name, domain) for name in binders):
            raise ValueError("the operator's output domain depends on a bound variable")


@final
class Application(AbstractExpression):
    """Supply operator slots or evaluate a field at one point.

    Each empty tuple marks an open slot. A spatial point is supplied only
    once the operator has no remaining slots.
    """

    identifier = "uflx.Application"
    is_pointwise = False
    operator: AbstractExpression = value()
    arguments: tuple[types.Argument[AbstractExpression], ...] = value()

    @property
    def point(self) -> AbstractExpression | None:
        """The spatial argument may be a fixed point or a coordinate field."""
        if self.operator.argument_spaces == () and len(self.arguments) == 1:
            point = self.arguments[0]
            if isinstance(point, AbstractExpression):
                return point

        return None

    def forward_derivative(
        self,
        at: Callable[[AbstractExpression], AbstractExpression],
        d: Callable[[AbstractExpression], AbstractExpression],
        depends: Callable[[AbstractExpression], bool],
    ) -> AbstractExpression:
        """Vary the operator and each dependent argument slot in turn."""
        from ..arithmetic import total
        from ..forms import apply_slots

        if (point := self.point) is not None:
            from ..rules.applications import evaluation_derivative

            return evaluation_derivative(self.operator, point, at, d, depends)

        points = tuple(map_argument(at, slot) for slot in self.arguments)
        terms = []

        if depends(self.operator):
            terms.append(apply_slots(d(self.operator), points))

        for i, slot in enumerate(self.arguments):
            if not any(map(depends, argument_leaves(slot))):
                continue

            arguments = list(points)
            arguments[i] = map_argument(d, slot)
            terms.append(apply_slots(at(self.operator), tuple(arguments)))

        # The pass has already returned a typed zero for an independent application.
        return total(terms)

    @property
    @override
    @cached
    def dtype(self) -> np.dtype | None:
        if self.point is not None:
            return self.operator.dtype

        body, arguments = self.operator, self.arguments

        while isinstance(body, Operator) and any(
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
        return self.operator.value_shape

    @property
    @override
    @cached
    def argument_spaces(self) -> tuple[types.Argument[AbstractSpace], ...]:
        if self.point is not None:
            return ()

        return tuple(
            space
            for space, arg in zip(self.operator.argument_spaces, self.arguments, strict=True)
            if arg == ()
        )

    @property
    @cached
    def scalar_type(self) -> scalar_types.ExpressionScalarType:
        if self.point is not None:
            return self.operator.scalar_type

        return numerical_type(self.operator.scalar_type)

    @property
    @cached
    def domain(self) -> types.FieldDomain | None:
        return point.domain if (point := self.point) is not None else self.operator.domain

    @override
    def _validate(self) -> None:
        from ..application_validation import validate_indexed_application
        from .validation import admissible

        if (point := self.point) is not None:
            from .domains import is_coordinate_target, validate_coordinates

            if point.argument_spaces != () or point.scalar_type != "real":
                raise ValueError("invalid coordinate expression")

            # Substitution can turn the field into a constant.
            domain = self.operator.domain
            if domain is not None:
                if not is_coordinate_target(domain):
                    raise ValueError("expected a coordinate target for the field")

                validate_coordinates(point, domain)

            return

        if len(self.arguments) != len(self.operator.argument_spaces) or all(
            arg == () for arg in self.arguments
        ):
            raise ValueError("expected one entry per slot and at least one supplied value")

        for space, argument in zip(self.operator.argument_spaces, self.arguments, strict=True):
            if argument != ():
                admissible(space, argument)

        validate_indexed_application(self)

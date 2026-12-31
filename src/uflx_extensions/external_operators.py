# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Library-defined external operations and their directional derivative recipe."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import Placeholder, cache, cached_property, reduce
from operator import add
from typing import NamedTuple, TypeAlias, cast, final, overload

from typing_extensions import override

from uflx import extension, nodes, protocols, types
from uflx._src.extension import (
    derived_indices,
    expand_application,
    free_indices,
    prepare_derivative_body,
    value_operands,
)
from uflx.algorithms import bottom_up
from uflx.arithmetic import num
from uflx.binding import occurs, occurs_in_values, open_scope, value_substitution
from uflx.calculus import directional_derivative, integral_operator
from uflx.extension import value as value_field
from uflx.forms import form, function, function_space, partial
from uflx.tensors import index_sum

__all__ = [
    "AbstractOperation",
    "ExternalOperator",
    "OutputType",
    "Pullback",
    "PullbackComponent",
    "apply_external_derivatives",
    "external_operator",
    "jvp",
    "operation",
    "output_type",
    "vjp",
]


class OutputType(NamedTuple):
    value_shape: tuple[int | nodes.AbstractExtent, ...]
    scalar_type: types.ExpressionScalarType
    domain: types.FieldDomain | None


_OutputRule: TypeAlias = Callable[[tuple[nodes.AbstractExpression, ...]], OutputType]


def output_type(
    value_shape: tuple[int | nodes.AbstractExtent, ...],
    scalar_type: types.ExpressionScalarType,
    domain: types.FieldDomain | None,
) -> OutputType:
    """Describe the value returned by an external operation."""
    return OutputType(value_shape, scalar_type, domain)


class AbstractOperation(extension.Base, ABC):
    @abstractmethod
    def output_type(self, operands: tuple[nodes.AbstractExpression, ...]) -> OutputType:
        """Validate the operand signature and describe the result, or raise ValueError."""
        ...

    def jvp_operator(self) -> AbstractOperation:
        """Identify the operation taking all point values followed by all directions."""
        return _JVPAction(self)

    def vjp_operator(self) -> Pullback:
        """Identify the pullback returning one cotangent per primal operand, in order."""
        return Pullback(self)


@final
class _JVPAction(AbstractOperation):
    identifier = "uflx.extensions.JVPAction"
    primal: AbstractOperation

    @override
    def output_type(self, operands: tuple[nodes.AbstractExpression, ...]) -> OutputType:
        n = len(operands) // 2
        points, directions = operands[:n], operands[n:]
        typed_points = []

        for x, h in zip(points, directions, strict=True):
            if h.value_shape != x.value_shape or (
                x.domain is not None and h.domain not in (None, x.domain)
            ):
                raise ValueError("incompatible external tangent direction")

            # A constant point can stand for a field on the direction's domain.
            typed_points.append(h if x.domain is None and h.domain is not None else x)

        return self.primal.output_type(tuple(typed_points))


@final
class Pullback(extension.Base):
    """Binding for a callable taking the primal values followed by the output seed."""

    identifier = "uflx.extensions.Pullback"
    primal: AbstractOperation

    def __getitem__(self, operand: int) -> PullbackComponent:
        return PullbackComponent(self, operand)


@final
class PullbackComponent(AbstractOperation):
    """Symbolic selection of one input cotangent from a pullback."""

    identifier = "uflx.extensions.PullbackComponent"

    pullback: Pullback
    operand: int

    @override
    def output_type(self, operands: tuple[nodes.AbstractExpression, ...]) -> OutputType:
        *points, seed = operands
        result = self.pullback.primal.output_type(tuple(points))
        if seed.value_shape != result.value_shape:
            raise ValueError("external VJP seed must match the output shape")

        if seed.scalar_type != result.scalar_type:
            raise ValueError("external VJP seed must match the output scalar type")

        if result.domain is not None and seed.domain not in (None, result.domain):
            raise ValueError("external VJP seed has an incompatible domain")

        if not 0 <= self.operand < len(points):
            raise ValueError("invalid external VJP operand")

        x = points[self.operand]
        domain = result.domain if seed.domain is None else seed.domain

        return output_type(x.value_shape, x.scalar_type, domain if x.domain is None else x.domain)


@final
class _NamedOperation(AbstractOperation):
    identifier = "uflx.extensions.NamedOperation"

    name: str
    arity: int

    @override
    def _validate(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("expected a string operation name")

        if type(self.arity) is not int or self.arity < 0:
            raise ValueError("arity must be a nonnegative integer")

    @override
    def output_type(self, operands: tuple[nodes.AbstractExpression, ...]) -> OutputType:
        if len(operands) != self.arity:
            raise ValueError(f"{self.name} expects {self.arity} operands, got {len(operands)}")

        return self._output_rule(operands)

    @property
    def _output_rule(self) -> _OutputRule:
        return cast(_OutputRule, vars(self)["_rule"])

    @override
    def __reduce__(
        self,
    ) -> tuple[Callable[[str, int, _OutputRule], AbstractOperation], tuple[str, int, _OutputRule]]:
        return operation, (self.name, self.arity, self._output_rule)


def operation(
    name: str, arity: int, output_type: Callable[[tuple[nodes.AbstractExpression, ...]], OutputType]
) -> AbstractOperation:
    """Declare an external operation. Its rule validates operands and returns their result type.

    The name and arity identify the symbolic operation. Reuse the same rule when
    declaring it again. Bind the numerical implementation separately when tracing.
    """
    if not callable(output_type):
        raise TypeError("expected an output type rule")

    op = _NamedOperation(name, arity)

    # Keep Python callables outside the symbolic construction arguments.
    if vars(op).setdefault("_rule", output_type) is not output_type:
        raise ValueError(f"{name} with arity {arity} already has a different output type rule")

    return op


@final
class ExternalOperator(extension.AbstractExpression):
    identifier = "uflx.extensions.ExternalOperator"
    is_pointwise = False
    operation: AbstractOperation
    operands: tuple[nodes.AbstractExpression, ...] = value_field()

    @cached_property
    def output_type(self) -> OutputType:
        return self.operation.output_type(self.operands)

    @property
    def value_shape(self) -> tuple[int | nodes.AbstractExtent, ...]:
        return self.output_type.value_shape

    @property
    def scalar_type(self) -> types.ExpressionScalarType:
        return self.output_type.scalar_type

    @property
    def domain(self) -> types.FieldDomain | None:
        return self.output_type.domain

    @property
    @override
    def argument_spaces(self) -> tuple[()]:
        return ()

    def forward_derivative(
        self,
        at: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
        d: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
        _depends: Callable[[nodes.AbstractExpression], bool],
    ) -> ExternalOperator:
        points = tuple(map(at, self.operands))
        directions = tuple(map(d, self.operands))
        return external_operator(self.operation.jvp_operator(), *points, *directions)

    def reverse_derivative(
        self,
        slot: int,
        points: tuple[nodes.AbstractExpression, ...],
        cotangent: nodes.AbstractExpression,
    ) -> ExternalOperator:
        if self.operands[slot].scalar_type != "real" or self.scalar_type != "real":
            raise ValueError("external VJP requires real operands and results")

        component = self.operation.vjp_operator()[slot]
        return external_operator(component, *points, cotangent)

    @override
    def _validate(self) -> None:
        if isinstance(self.operation, nodes.AbstractExpression):
            raise ValueError("external operation metadata cannot be an expression")


def external_operator(
    operation: AbstractOperation, /, *operands: nodes.AbstractExpression
) -> ExternalOperator:
    """Build a symbolic operation with one positional argument per operand."""
    return ExternalOperator(operation, operands)


def _select_pullback(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    if isinstance(node, nodes.Partial) and node.argument_spaces != ():
        # Expose the residual seed without first expanding the derivative body.
        node = expand_application(node)

    if not isinstance(node, nodes.Form):
        return node

    match node.opened:
        case (
            nodes.Partial(
                nodes.DirectionalDerivative() as derivative, (nodes.AbstractExpression() as seed,)
            ),
            (slot,),
        ):
            pass

        case _:
            return node

    match derivative:
        case nodes.DirectionalDerivative(
            opened=(nodes.Form() as residual, nodes.Function() as wrt),
            point=nodes.AbstractExpression() as point,
            direction=nodes.Function() as h,
        ) if h == slot:
            if any(occurs(h, value) for value in (seed, residual, point)):
                return node

            return _residual_vjp(residual, wrt, point, h, seed)

        case _:
            return node


def apply_external_derivatives(f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Expand seeded reverse actions before expanding the remaining forward derivatives.

    Supply the test seed and leave the direction open to request a reverse action.
    Supplying both slots before this pass selects the forward rule.
    """
    from uflx.passes import apply_derivatives

    return apply_derivatives(bottom_up(f, _select_pullback))


@overload
def jvp(
    expression: nodes.Form,
    wrt: nodes.Function,
    direction: nodes.AbstractExpression,
    *,
    at: nodes.AbstractExpression | None = None,
) -> nodes.Form: ...


@overload
def jvp(
    expression: nodes.AbstractExpression,
    wrt: nodes.Function,
    direction: nodes.AbstractExpression,
    *,
    at: nodes.AbstractExpression | None = None,
) -> nodes.AbstractExpression: ...


def jvp(
    expression: nodes.AbstractExpression,
    wrt: nodes.Function,
    direction: nodes.AbstractExpression,
    *,
    at: nodes.AbstractExpression | None = None,
) -> nodes.AbstractExpression:
    """Push direction through expression at wrt or the supplied point, preserving open slots."""
    if isinstance(expression, nodes.Form):
        residual = open_scope(expression)
        return form(jvp(residual.body, wrt, direction, at=at), *residual.arguments)

    return apply_external_derivatives(directional_derivative(expression, wrt, direction, at=at))


def _pair(
    left: nodes.AbstractExpression, right: nodes.AbstractExpression
) -> nodes.AbstractExpression:
    if left.value_shape != right.value_shape:
        raise ValueError("cotangent and value shapes differ")

    if left.value_shape == ():
        return left * right

    axes = derived_indices("uflx.external_pair", (left, right), len(left.value_shape))
    return index_sum(left[axes] * right[axes], *axes)


def _residual_vjp(
    residual: nodes.Form,
    variable: nodes.Function,
    point: nodes.AbstractExpression,
    direction: nodes.Function,
    seed: nodes.AbstractExpression,
) -> nodes.Form:
    """Differentiate with the test slot open, then supply its value."""
    view = open_scope(residual)
    if len(view.arguments) != 1 or not isinstance(view.arguments[0], nodes.Function):
        raise ValueError("expected a residual with one test function")

    test = view.arguments[0]

    if (residual.value_shape, residual.free_indices, view.body.argument_spaces) != (
        (),
        (),
        (),
    ):
        raise ValueError("expected a scalar residual with one test slot")

    if any(x.scalar_type != "real" for x in (residual, test, variable, direction)):
        raise ValueError("external adjoint action requires real values")

    if variable == test or direction.space != variable.space or direction == variable:
        raise ValueError("expected a separate coefficient and a direction in its space")

    if direction == test or occurs(direction, view.body):
        raise ValueError("direction already occurs in the residual")

    body = _pullback(view.body, variable, point, direction, num(1))
    adjoint = form(body, direction, test)
    result = expand_application(partial(adjoint, Placeholder, seed))
    assert isinstance(result, nodes.Form)
    return result


def _pairing_integral(I: nodes.Integral) -> nodes.Integral:
    """The cotangent contracts the output components before integration."""
    if I.value_shape == ():
        return I

    W = I.integrands
    match W:
        case nodes.TensorProductSpace(
            (nodes.AbstractSpace(value_shape=()) as scalar, nodes.ValueSpace())
        ):
            return integral_operator(scalar, I.integration_domain)
        case _:
            label = W.label if isinstance(W, nodes.FunctionSpace) else "uflx.pairing"
            scalar = function_space(label, cast(types.SpatialDomain, W.domain), ())
            return integral_operator(scalar, I.integration_domain)


def _pullback(
    expression: nodes.AbstractExpression,
    variable: nodes.Function,
    point: nodes.AbstractExpression,
    direction: nodes.Function,
    seed: nodes.AbstractExpression,
) -> nodes.AbstractExpression:
    """Pair the fixed seed with the variation, propagating cotangents to active operands."""
    from uflx.passes import apply_derivatives

    at = value_substitution({} if point == variable else {variable: point})

    @cache
    def needs_reverse_traversal(node: nodes.AbstractExpression) -> bool:
        return occurs_in_values(variable, node) and (
            isinstance(node, protocols.SupportsReverseDerivative)
            or any(map(needs_reverse_traversal, value_operands(node)))
        )

    def reverse(
        node: nodes.AbstractExpression, cotangent: nodes.AbstractExpression
    ) -> nodes.AbstractExpression:
        if not needs_reverse_traversal(node):
            return _pair(
                cotangent,
                apply_derivatives(directional_derivative(node, variable, direction, at=point)),
            )

        match node:
            case protocols.SupportsReverseDerivative():
                operands = value_operands(node)
                primals = tuple(map(at, operands))
                contributions = []

                for slot, operand in enumerate(operands):
                    if occurs_in_values(variable, operand):
                        bar = node.reverse_derivative(slot, primals, cotangent)
                        contributions.append(reverse(operand, bar))

                return reduce(add, contributions)

            case nodes.Partial(nodes.Integral() as I, (nodes.AbstractExpression() as body,)) if (
                cotangent.domain is None
            ):
                return partial(_pairing_integral(I), reverse(body, cotangent))
            case nodes.Sum(left, right):
                return reverse(left, cotangent) + reverse(right, cotangent)
            case nodes.Product(left, right):
                factors = (left, right)
            case nodes.IndexSum(
                opened=(nodes.Product(nodes.Indexed(left, a), nodes.Indexed(right, b)), axes)
            ) if a == b == axes and not any(i in axes for i, _ in free_indices(left, right)):
                factors = (left, right)
            case _:
                raise TypeError(f"unsupported external adjoint through {type(node).__name__}")

        terms: list[nodes.AbstractExpression] = []

        for value, factor in (factors, factors[::-1]):
            if occurs_in_values(variable, value):
                factor = at(factor)
                weight = (
                    _pair(cotangent, factor)
                    if value.value_shape == () and factor.value_shape != ()
                    else cotangent * factor
                )
                terms.append(reverse(value, weight))

        return reduce(add, terms)

    derivative = directional_derivative(expression, variable, direction, at=point)
    if seed.domain not in (None, derivative.domain):
        raise ValueError("expected a seed compatible with the derivative domain")

    # Reverse traversal uses the original expression and its free variable.
    parameters = frozenset(v for v, _ in derivative.field_arguments(variable))

    return reverse(prepare_derivative_body(expression, variable, field_parameters=parameters), seed)


def vjp(
    residual: nodes.AbstractExpression,
    wrt: nodes.Function,
    seed: nodes.AbstractExpression,
    *,
    at: nodes.AbstractExpression | None = None,
) -> nodes.Form:
    """Pull a fixed seed through a real expression or one-slot residual at the given point.

    The evaluation point defaults to wrt. For an expression F, the resulting
    form pairs seed with DF(point)[h] over all output components. For a
    residual, seed supplies the test-slot value.
    """
    point = wrt if at is None else at
    if isinstance(residual, nodes.Form) and residual.argument_spaces != ():
        direction = function(wrt.space, ("uflx.extensions.vjp", residual, wrt, point, seed))
        adjoint = _residual_vjp(residual, wrt, point, direction, seed)
        result = apply_external_derivatives(adjoint)
        assert isinstance(result, nodes.Form)
        return result

    objective = residual.opened.body if isinstance(residual, nodes.Form) else residual
    if len(objective.free_indices) > 0 or len(objective.argument_spaces) > 0:
        raise ValueError("expected an expression without free indices or argument slots")

    if seed.value_shape != objective.value_shape or seed.argument_spaces != ():
        raise ValueError("expected a seed matching the expression shape without argument slots")

    if any(x.scalar_type != "real" for x in (objective, wrt, seed)):
        raise ValueError("external adjoint action requires real values")

    direction = function(wrt.space, ("uflx.extensions.vjp", objective, wrt, point, seed))
    return form(_pullback(objective, wrt, point, direction, seed), direction)

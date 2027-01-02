# SPDX-License-Identifier: MIT
"""Check linear dependence on operator arguments and expression operands."""

from collections.abc import Callable
from functools import cache

from . import nodes
from .algorithms.traversal import canonical_values
from .binding.occurrence import occurs_in_values
from .forms import apply, operator, variable
from .nodes.arguments import argument_leaves
from .nodes.structure import expressions_in, value_operands
from .passes.applications import expand_applications


def is_zero(e: nodes.AbstractExpression) -> bool:
    """Recognise literal and typed zeros without evaluating an expression."""
    match e:
        case nodes.Zero() | nodes.Integer(0) | nodes.Float(0.0):
            return True
        case nodes.Tensor():
            # Literal integer tables retain their entries for exact contractions.
            return all(
                isinstance(x, nodes.Tensor) or (isinstance(x, nodes.Integer) and x.value == 0)
                for x in canonical_values(e)
            )
        case nodes.Complex(real, imag):
            return real.value == imag.value == 0
        case _:
            return False


def application_groups(e: nodes.Application) -> tuple[tuple[nodes.AbstractExpression, ...], ...]:
    """The operator and each supplied slot, keeping mixed components together."""
    return ((e.operator,), *map(argument_leaves, e.arguments))


def linear_operands(
    e: nodes.AbstractExpression,
) -> tuple[tuple[tuple[nodes.AbstractExpression, ...], ...], tuple[nodes.AbstractExpression, ...]]:
    """Return jointly linear groups and the operands that must stay fixed."""
    match e:
        case nodes.Determinant(nodes.Tensor(rows)):
            return tuple((row,) for row in rows), ()
        case nodes.Application(nodes.Inverse(A), args):
            return tuple(map(argument_leaves, args)), (A,)
        case nodes.Application(
            nodes.Variable(space=nodes.LinearMapSpace() | nodes.TensorProductSpace())
        ):
            # Each map slot is linear jointly in its mixed components.
            return application_groups(e), ()
        case _:
            pass

    if e.linear_in == ():
        return (), value_operands(e)

    if e.linear_in == (e.value_fields,):
        return (value_operands(e),), ()

    operands: dict[object, tuple[nodes.AbstractExpression, ...]] = {
        field: expressions_in(e, (field,)) for field in e.value_fields
    }
    groups = tuple(
        tuple(x for field in fields for x in operands.pop(field)) for fields in e.linear_in
    )
    return groups, tuple(x for values in operands.values() for x in values)


def has_zero_group(groups: tuple[tuple[nodes.AbstractExpression, ...], ...]) -> bool:
    """One zero argument suffices, but every component of that argument must vanish."""
    return any(group != () and all(map(is_zero, group)) for group in groups)


def linear_support(
    e: nodes.AbstractExpression, visit: Callable[[nodes.AbstractExpression], set[int] | None]
) -> set[int] | None:
    """Operands in one linear block share slots. Different blocks must be disjoint."""
    # None denotes an identically zero operand. An empty set denotes a
    # coefficient, which need not vanish when the arguments are zero.
    if is_zero(e):
        return None

    groups, fixed = linear_operands(e)

    # Check every group before descending into a potentially nonlinear factor.
    if len(groups) > 1 and has_zero_group(groups):
        return None

    result: set[int] = set()
    for group in groups:
        active = [visit(x) for x in group]
        nonzero = [slots for slots in active if slots is not None]
        if not bool(nonzero):
            return None

        first, *rest = nonzero
        if not result.isdisjoint(first) or any(slots != first for slots in rest):
            raise ValueError(f"Cannot establish multilinearity through {type(e).__name__}")

        result.update(first)

    if any(visit(x) for x in fixed):
        raise ValueError(f"Nonlinear argument in {type(e).__name__}")

    return result


def check_multilinear(a: nodes.AbstractExpression) -> None:
    """Require one linear dependence on each remaining slot of an operator.

    Alternative fields of a mixed argument occupy the same slot.
    Applications and tensor selections are resolved first. A supplied parameter
    can enter nonlinearly. The check is conservative for other unlowered operations.

    **Simple** — The two factors occupy distinct slots.

    >>> from uflx.forms import operator, variable
    >>> from uflx.spaces import euclidean_space
    >>> from uflx.optimisation import check_multilinear
    >>> u, v = (variable(name, euclidean_space()) for name in "uv")
    >>> check_multilinear(operator(u * v, u, v))

    **Advanced** — Each term uses one member of a mixed argument.

    >>> from uflx.forms import operator, variable
    >>> from uflx.spaces import euclidean_space
    >>> from uflx.optimisation import check_multilinear
    >>> u, v, p = (variable(name, euclidean_space()) for name in "uvp")
    >>> check_multilinear(operator(u * v + p * v, (u, p), v))
    """
    if isinstance(a, nodes.Application) and isinstance(a.operator, nodes.Variable):
        return

    if isinstance(a, nodes.Inverse) and a.target is not None:
        check_multilinear(a.operand)
        return

    if isinstance(a, nodes.Variable | nodes.Zero) or a.argument_spaces == ():
        return

    if isinstance(a, nodes.Operator) and a.arity == len(a.argument_spaces):
        _ = multilinear_body(a)
        return

    # Expose all open slots, including inherited slots and partial applications.
    arguments = tuple(
        variable(("linear", a, i), space) for i, space in enumerate(a.argument_spaces)
    )
    _ = multilinear_body(operator(apply(a, *arguments), *arguments))


def multilinear_body(a: nodes.Operator) -> nodes.AbstractExpression:
    """Resolve tensor selections before analysing which arguments each term uses."""
    from .optimisation.simplification import reduce_tensors

    body = expand_applications(a.opened.body)
    arguments = a.opened.slots
    if arguments == ():
        return body

    slots: dict[nodes.AbstractExpression, int] = {
        f: i for i, slot in enumerate(arguments) for f in slot
    }

    conjugates = {
        entry.operand
        for entry in argument_leaves(a.opened.arguments)
        if isinstance(entry, nodes.Conjugate)
    }

    @cache
    def visit(e: nodes.AbstractExpression, conjugated: bool = False) -> set[int] | None:
        if e in slots:
            if e.scalar_type == "complex" and (e in conjugates) != conjugated:
                raise ValueError("Operator argument has the wrong complex linearity")

            return {slots[e]}

        match e:
            case nodes.Conjugate(x):
                return visit(x, not conjugated)
            case nodes.RealPart(x) | nodes.ImaginaryPart(x):
                active = visit(x, conjugated)
                if active is not None and any(
                    arguments[i][0].scalar_type == "complex" for i in active
                ):
                    raise ValueError("Projection is not complex linear")

                return active
            case nodes.Application(x, point=nodes.AbstractExpression() as point):
                if any(occurs_in_values(arg, point) for arg in slots):
                    raise ValueError("Operator argument in evaluation point")

                return visit(x, conjugated)
            case _:
                return linear_support(e, lambda x: visit(x, conjugated))

    # Check only the selected components, preserving the expanded body for callers.
    used = visit(reduce_tensors(body))
    # An identically zero form is linear in every slot.
    if used is not None and len(used) != len(arguments):
        raise ValueError("Unused operator argument")

    return body

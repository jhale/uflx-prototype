# SPDX-License-Identifier: MIT
"""Check linear dependence on operator arguments and expression operands."""

from collections.abc import Callable
from functools import cache

from . import nodes
from .binding.occurrence import occurs_in_values
from .forms import apply, operator, variable
from .nodes.arguments import argument_leaves
from .nodes.structure import expressions_in
from .passes.applications import expand_applications


def linear_support(
    e: nodes.AbstractExpression, visit: Callable[[nodes.AbstractExpression], set[int] | None]
) -> set[int] | None:
    """Operands in one linear block share slots. Different blocks must be disjoint."""
    # None denotes an identically zero operand. An empty set denotes a
    # coefficient, which need not vanish when the arguments are zero.
    match e:
        case nodes.Zero() | nodes.Integer(0) | nodes.Float(0.0):
            return None
        case nodes.Application(nodes.Inverse(A), args):
            groups = tuple(map(argument_leaves, args))
            fixed = ((A,),)
        case nodes.Application(
            nodes.Variable(space=nodes.LinearMapSpace() | nodes.TensorProductSpace()) as op, args
        ):
            # Each map slot is linear jointly in its mixed components.
            groups = ((op,), *map(argument_leaves, args))
            fixed = ()
        case _:
            operands: dict[object, tuple[nodes.AbstractExpression, ...]] = {
                field: expressions_in(e, (field,)) for field in e.value_fields
            }
            groups = tuple(
                tuple(x for field in fields for x in operands.pop(field)) for fields in e.linear_in
            )
            fixed = tuple(operands.values())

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

    if any(visit(x) for group in fixed for x in group):
        raise ValueError(f"Nonlinear argument in {type(e).__name__}")

    return result


def check_multilinear(a: nodes.AbstractExpression) -> None:
    """Require one linear dependence on each remaining slot of an operator.

    Alternative fields of a mixed argument occupy the same slot.
    Explicit applications are expanded first. A supplied parameter can
    enter nonlinearly. The check is conservative for other unlowered operations.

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
    """Expand applications inside the existing opening before selecting columns."""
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
            case nodes.PullBack(x, point) | nodes.Application(
                x, point=nodes.AbstractExpression() as point
            ):
                if isinstance(point, nodes.AbstractExpression) and any(
                    occurs_in_values(arg, point) for arg in slots
                ):
                    raise ValueError("Operator argument in evaluation point")

                return visit(x, conjugated)
            case nodes.Determinant(nodes.Tensor(rows)):
                # A directional derivative replaces one row at a time.
                used: set[int] = set()
                for row in rows:
                    active = visit(row, conjugated)
                    if active is None:
                        return None

                    if not used.isdisjoint(active):
                        raise ValueError("Cannot establish multilinearity through determinant rows")

                    used.update(active)

                return used
            case _:
                return linear_support(e, lambda x: visit(x, conjugated))

    used = visit(body)
    # An identically zero form is linear in every slot.
    if used is not None and len(used) != len(arguments):
        raise ValueError("Unused operator argument")

    return body

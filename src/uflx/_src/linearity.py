# SPDX-License-Identifier: MIT
"""Check linear dependence on operator arguments and expression operands."""

from collections.abc import Callable, Generator, Iterator
from typing import TypeVar

from . import nodes
from .algorithms.scheduler import resolve
from .algorithms.traversal import canonical_values
from .binding.occurrence import free_variables
from .forms import apply, operator, variable
from .nodes.arguments import argument_leaves
from .nodes.structure import expressions_in, value_operands
from .passes.applications import expand_applications


def literal_zero(e: nodes.AbstractExpression) -> bool:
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
        case nodes.Application(field, point=nodes.AbstractExpression() as point):
            return ((field,),), (point,)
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


def structural_zero(root: nodes.AbstractExpression) -> bool:
    """A multilinear operation vanishes if one whole argument group is zero."""
    key = "uflx.structural_zero"
    if isinstance(known := vars(root).get(key), bool):
        return known

    done: dict[nodes.AbstractExpression, bool] = {}

    def zero(child: nodes.AbstractExpression) -> Generator[nodes.AbstractExpression, None, bool]:
        if isinstance(known := vars(child).get(key), bool):
            return known

        yield child
        return done[child]

    def all_zero(
        group: tuple[nodes.AbstractExpression, ...],
    ) -> Generator[nodes.AbstractExpression, None, bool]:
        # Resume at the next operand after a cache miss, without replaying the prefix.
        for child in group:
            if not (yield from zero(child)):
                return False

        return True

    def visit(node: nodes.AbstractExpression) -> Generator[nodes.AbstractExpression, None, bool]:
        # Tensor entries already form one linear group. A separate literal
        # check would walk each nested tensor again at every enclosing level.
        if node.is_terminal:
            return literal_zero(node)

        if isinstance(node, nodes.Operator) or node.scalar_type == "boolean":
            return False

        if isinstance(node, nodes.Division) and (yield from zero(node.denominator)):
            return False

        if isinstance(node, nodes.Determinant) and (yield from zero(node.matrix)):
            return node.matrix.value_shape[0] != 0

        groups, _ = linear_operands(node)
        for group in groups:
            if group != () and (yield from all_zero(group)):
                return True

        return False

    result = resolve(root, visit, done)
    for node, value in done.items():
        vars(node)[key] = value

    return result


def _include_group(
    e: nodes.AbstractExpression, result: set[int], supports: Iterator[set[int]]
) -> None:
    """Alternatives use identical slots. Independent groups use disjoint slots."""
    first = next(supports, None)
    if first is None:
        return

    if not result.isdisjoint(first) or any(slots != first for slots in supports):
        raise ValueError(f"Cannot establish multilinearity through {type(e).__name__}")

    result.update(first)


_Key = TypeVar("_Key")


def linear_support(
    e: nodes.AbstractExpression,
    done: dict[_Key, set[int]],
    key: Callable[[nodes.AbstractExpression], _Key],
) -> Generator[_Key, None, set[int]]:
    """Skip vanishing operands, retaining constants with empty support."""
    if isinstance(e, nodes.Division) and structural_zero(e.denominator):
        raise ValueError("Division by zero in linearity analysis")

    groups, fixed = linear_operands(e)
    result: set[int] = set()
    for group in groups:
        active = [key(x) for x in group if not structural_zero(x)]
        yield from active
        _include_group(e, result, (done[k] for k in active))

    for child in fixed:
        if structural_zero(child):
            continue

        k = key(child)
        yield k
        if len(done[k]) > 0:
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

    done: dict[tuple[nodes.AbstractExpression, bool], set[int]] = {}

    def visit(
        key: tuple[nodes.AbstractExpression, bool],
    ) -> Generator[tuple[nodes.AbstractExpression, bool], None, set[int]]:
        e, conjugated = key

        if e in slots:
            if e.scalar_type == "complex" and (e in conjugates) != conjugated:
                raise ValueError("Operator argument has the wrong complex linearity")

            return {slots[e]}

        match e:
            case nodes.Conjugate(x):
                yield x, not conjugated
                return done[x, not conjugated]
            case nodes.RealPart(x) | nodes.ImaginaryPart(x):
                yield x, conjugated
                active = done[x, conjugated]
                if any(arguments[i][0].scalar_type == "complex" for i in active):
                    raise ValueError("Projection is not complex linear")

                return active
            case nodes.Application(x, point=nodes.AbstractExpression() as point):
                if any(arg in slots for arg in free_variables(point)):
                    raise ValueError("Operator argument in evaluation point")

                yield x, conjugated
                return done[x, conjugated]
            case _:
                return (yield from linear_support(e, done, lambda x: (x, conjugated)))

    # Check only the selected components, preserving the expanded body for callers.
    selected = reduce_tensors(body)
    if structural_zero(selected):
        return body

    support = resolve((selected, False), visit, done)
    if len(support) != len(arguments):
        raise ValueError("Unused operator argument")

    return body

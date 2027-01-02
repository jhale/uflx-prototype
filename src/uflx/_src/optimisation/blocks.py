# SPDX-License-Identifier: MIT
"""Extract array blocks and combine linear sums over shared axes."""

from collections.abc import Generator
from itertools import product

from .. import nodes, types
from ..algorithms.completion import zero_like
from ..algorithms.reconstruction import map_values
from ..algorithms.scheduler import resolve
from ..arithmetic import total
from ..binding.occurrence import free_variables
from ..binding.substitution import value_substitution
from ..indices import derived_indices
from ..linearity import linear_support, multilinear_body, structural_zero
from ..literals import zero
from ..nodes.structure import value_operands
from ..passes.applications import explicit_operator
from ..tensors import basis_columns, component_tensor, index_sum
from .simplification import optimise, simplify


def extract_blocks(
    a: nodes.Operator | nodes.Application,
) -> dict[tuple[nodes.Variable, ...], nodes.AbstractExpression]:
    """Expand a real multilinear array form into tensors in slot order.

    Each key selects one leaf from each argument of a.opened. The selected
    array axes precede the value axes. Missing blocks are shaped zeros.
    Each block evaluates the complete operator on the selected basis columns,
    with all other components of each mixed argument set to zero.

    **Simple** — Recover the matrix of a bilinear pairing.

    >>> from uflx.forms import operator, variable
    >>> from uflx.spaces import euclidean_space
    >>> from uflx.optimisation import extract_blocks
    >>> v, u = (variable(name, euclidean_space(3)) for name in "vu")
    >>> a = operator(v @ u, v, u)
    >>> extract_blocks(a)[a.bound()].value_shape
    (3, 3)

    **Advanced** — The last mixed slot varies fastest, even for zero blocks.

    >>> from uflx.forms import operator, variable
    >>> from uflx.spaces import euclidean_space
    >>> from uflx.optimisation import extract_blocks
    >>> v, u = (variable(name, euclidean_space(2)) for name in "vu")
    >>> q, p = (variable(name, euclidean_space(3)) for name in "qp")
    >>> a = operator(v @ u + q @ p, (v, q), (u, p))
    >>> [block.value_shape for block in extract_blocks(a).values()]
    [(2, 2), (2, 3), (3, 2), (3, 3)]
    """
    a = explicit_operator(a)
    body = multilinear_body(a)
    if a.free_indices != () or body.argument_spaces != () or a.scalar_type != "real":
        raise ValueError("Expected a real array form without inherited slots or free indices")

    fields = a.bound()
    if any(
        not isinstance(f.space, nodes.EuclideanSpace) or f.scalar_type != "real" for f in fields
    ):
        raise ValueError("Expected real array arguments")

    axes = {f: derived_indices("output", (f,), len(f.value_shape)) for f in fields}
    columns = {f: basis_columns(f.value_shape, axes[f]) for f in fields}

    # Every extension of a zero projection vanishes by multilinearity.
    slots = a.opened.slots
    partials: dict[tuple[nodes.Variable, ...], nodes.AbstractExpression] = {}
    if slots == () or not structural_zero(body):
        partials[()] = body

    for slot in slots:
        if len(partials) == 0:
            break

        zeros = {f: zero_like(f, ()) for f in slot}
        projected: dict[tuple[nodes.Variable, ...], nodes.AbstractExpression] = {}
        projections = {f: value_substitution(zeros | {f: columns[f]}) for f in slot}
        for key, expression in partials.items():
            for field in free_variables(expression):
                if field not in projections:
                    continue

                selected = simplify(projections[field](expression))
                if not structural_zero(selected):
                    projected[(*key, field)] = selected

        partials = projected

    components = derived_indices("result", (body,), len(body.value_shape))
    blocks: dict[tuple[nodes.Variable, ...], nodes.AbstractExpression] = {}
    # Restore the complete Cartesian product in declaration order.
    for key in product(*slots):
        shape = tuple(n for f in key for n in f.value_shape) + body.value_shape
        selected = partials.get(key)
        if selected is None:
            blocks[key] = zero(shape, (), (), "real")
            continue

        indices = tuple(i for f in key for i in axes[f]) + components
        block = component_tensor(selected[components], *zip(indices, shape, strict=True))
        blocks[key] = optimise(block)

    return blocks


def _aligned_body(term: nodes.IndexSum, axes: tuple[nodes.Index, ...]) -> nodes.AbstractExpression:
    """Match named axes by position. Repeated axes have no index to replace."""
    body, bindings = term.opened
    names = {i: j for (i, _), j in zip(bindings, axes, strict=True) if isinstance(i, nodes.Index)}
    return value_substitution(names)(body)


def _project_reductions(
    expression: nodes.AbstractExpression,
    terms: list[nodes.IndexSum],
    indices: tuple[nodes.Index, ...],
    outer: dict[nodes.AbstractExpression, tuple[nodes.AbstractExpression, ...]],
) -> nodes.AbstractExpression:
    """Keep only contributions to these bounds in the original opening."""
    values: dict[nodes.AbstractExpression, nodes.AbstractExpression] = {
        term: _aligned_body(term, indices) for term in terms
    }

    def select(child: nodes.AbstractExpression) -> nodes.AbstractExpression:
        if child in values:
            return values[child]

        if child in outer or isinstance(child, nodes.IndexSum):
            return zero_like(child, child.argument_spaces)

        return child

    for node, children in outer.items():
        present = [values[x] for x in children if x in values]
        if len(present) == 0:
            continue

        values[node] = total(present) if isinstance(node, nodes.Sum) else map_values(node, select)

    return select(expression)


def group_reductions(expression: nodes.AbstractExpression) -> tuple[nodes.IndexSum, ...]:
    """Fuse a linear combination of finite sums with equal bounds.

    Each result contributes additively to the original expression. Groups
    follow the order of first use. Repeated axes align by position even
    when different terms use different subsets of the indices.
    A product of independent sums is not a linear combination of those
    sums and raises ValueError.

    **Simple** — Add the summands under one shared index.

    >>> from uflx.forms import variable
    >>> from uflx.spaces import euclidean_space
    >>> from uflx.optimisation import group_reductions
    >>> from uflx.tensors import index, index_sum
    >>> x, y = (variable(name, euclidean_space(3)) for name in "xy")
    >>> i, j = index("i"), index("j")
    >>> (total,) = group_reductions(index_sum(x[i], i) + index_sum(y[j], j))
    >>> total == index_sum(x[i] + y[i], i)
    True

    **Advanced** — Distinct bounds give separate contributions.

    >>> from uflx.forms import variable
    >>> from uflx.spaces import euclidean_space
    >>> from uflx.optimisation import group_reductions
    >>> from uflx.tensors import index, index_sum
    >>> x, y = variable("x", euclidean_space(2)), variable("y", euclidean_space(3))
    >>> i = index("i")
    >>> terms = group_reductions(index_sum(x[i], i) - index_sum(y[i], i))
    >>> [term.extents for term in terms]
    [(2,), (3,)]
    """
    if isinstance(expression, nodes.IndexSum):
        return (expression,)

    groups: dict[tuple[types.Extent, ...], list[nodes.IndexSum]] = {}
    outer: dict[nodes.AbstractExpression, tuple[nodes.AbstractExpression, ...]] = {}

    done: dict[nodes.AbstractExpression, set[int]] = {}

    def visit(e: nodes.AbstractExpression) -> Generator[nodes.AbstractExpression, None, set[int]]:
        if isinstance(e, nodes.IndexSum):
            groups.setdefault(e.extents, []).append(e)
            # All sums are alternatives for the same linear slot.
            return {0}

        if not e.is_pointwise:
            return set()

        support = yield from linear_support(e, done, lambda x: x)
        if bool(support):
            # Keep the original opening for sums that refer to enclosing bound indices.
            outer[e] = value_operands(e)

        return support

    if structural_zero(expression) or not bool(resolve(expression, visit, done)):
        raise ValueError("Expected a linear combination of discrete sums")

    result = []
    for shape, terms in groups.items():
        indices = derived_indices("reduction", tuple(terms), len(shape))
        summand = simplify(_project_reductions(expression, terms, indices, outer))
        if not isinstance(summand, nodes.Zero):
            first, *rest = zip(indices, shape, strict=True)
            result.append(index_sum(summand, first, *rest))

    return tuple(result)

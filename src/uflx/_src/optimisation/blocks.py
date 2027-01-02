# SPDX-License-Identifier: MIT
"""Extract array blocks and combine linear sums over shared axes."""

from functools import cache

from .. import nodes, types
from ..algorithms.completion import zero_like
from ..algorithms.reconstruction import map_values
from ..binding.occurrence import occurs_in_values
from ..binding.substitution import value_substitution
from ..indices import derived_indices
from ..linearity import linear_support, multilinear_body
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

    # Project one slot at a time so later choices share the simplified expression.
    partials: dict[tuple[nodes.Variable, ...], nodes.AbstractExpression] = {(): body}

    for slot in a.opened.slots:
        zeros = {f: zero_like(f, ()) for f in slot}
        projections = {f: value_substitution(zeros | {f: columns[f]}) for f in slot}

        projected: dict[tuple[nodes.Variable, ...], nodes.AbstractExpression] = {}
        for key, expression in partials.items():
            for field, project in projections.items():
                if occurs_in_values(field, expression):
                    selected = simplify(project(expression))
                else:
                    # Multilinearity forces the restriction to this component to vanish.
                    selected = zero_like(body, ())

                projected[(*key, field)] = selected

        partials = projected

    components = derived_indices("result", (body,), len(body.value_shape))
    blocks: dict[tuple[nodes.Variable, ...], nodes.AbstractExpression] = {}
    for key, selected in partials.items():
        indices = tuple(i for f in key for i in axes[f]) + components
        shape = tuple(n for f in key for n in f.value_shape) + body.value_shape
        block = component_tensor(selected[components], *zip(indices, shape, strict=True))
        blocks[key] = optimise(block)

    return blocks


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
    outer: list[nodes.AbstractExpression] = []

    @cache
    def visit(e: nodes.AbstractExpression) -> set[int] | None:
        if isinstance(e, nodes.IndexSum):
            groups.setdefault(e.extents, []).append(e)
            # All the sums are alternatives for the same linear slot.
            return {0}

        support = linear_support(e, visit) if e.is_pointwise else set()
        if bool(support):
            outer.append(e)

        return support

    if not bool(visit(expression)):
        raise ValueError("Expected a linear combination of discrete sums")

    zeros: dict[nodes.AbstractExpression, nodes.AbstractExpression] = {
        term: zero_like(term, term.argument_spaces) for group in groups.values() for term in group
    }
    result = []

    for shape, terms in groups.items():
        # Project onto this group by setting every other sum to zero.
        axes = derived_indices("reduction", tuple(terms), len(shape))
        replacements = zeros.copy()

        for term in terms:
            opened: types.OpenAxes = term.opened
            names = {
                i: j
                for (i, _), j in zip(opened.axes, axes, strict=True)
                if isinstance(i, nodes.Index)
            }
            replacements[term] = value_substitution(names)(opened.body)

        # Rebuild in the same opening used to collect the sums. A sum inside
        # a component tensor can refer to the tensor's bound indices.
        for node in outer:
            replacements[node] = map_values(node, lambda child: replacements.get(child, child))

        summand = simplify(replacements[expression])
        if not isinstance(summand, nodes.Zero):
            first, *rest = zip(axes, shape, strict=True)
            result.append(index_sum(summand, first, *rest))

    return tuple(result)

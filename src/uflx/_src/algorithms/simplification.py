"""Local algebraic simplification of symbolic expressions."""

from collections import Counter
from collections.abc import Callable, Container
from itertools import product
from math import prod

from .. import nodes
from ..nodes.static import free_indices
from ..tensors import component, identity, index_sum, indexed
from .alpha_equivalence import alpha_equivalent
from .rewriting import rewrite, zero_like
from .substitution import substitute_values
from .traversal import preorder, resolve_requests


def _zero(value: nodes.AbstractExpression) -> bool:
    return isinstance(value, nodes.Zero) or (
        isinstance(value, (nodes.Integer, nodes.Float)) and value.value == 0
    )


def _symmetric_terms(
    expr: nodes.AbstractExpression, indices: tuple[nodes.Index, ...], bindings: Container[object]
) -> tuple[nodes.Sum, float] | None:
    """Recognize X[i,j] + X[j,i], optionally multiplied by one half."""
    scale = 1.0
    if isinstance(expr, nodes.Product) and expr not in bindings:
        for scalar, value in ((expr.first, expr.second), (expr.second, expr.first)):
            if isinstance(scalar, nodes.Float) and scalar.value == 0.5 and scalar not in bindings:
                expr, scale = value, 0.5
                break
    if not isinstance(expr, nodes.Sum) or expr in bindings:
        return None
    a, b = expr.first, expr.second
    if (
        isinstance(a, nodes.Indexed)
        and isinstance(b, nodes.Indexed)
        and a not in bindings
        and b not in bindings
        and a.expression == b.expression
        and a.indices == b.indices[::-1]
        and a.indices in (indices, indices[::-1])
        and set(indices).isdisjoint(dict(a.expression.free_indices))
    ):
        return expr, scale
    return None


def symmetric_contraction_operands(
    node: nodes.IndexSum, bindings: Container[object] = ()
) -> tuple[float, nodes.AbstractExpression, nodes.Sum] | None:
    """Use transpose invariance of a full contraction of two symmetric sums."""
    if len(node.indices) != 2 or not isinstance(node.expression, nodes.Product):
        return None
    product = node.expression
    if product.scalar_type != "real" or product in bindings:
        return None
    left = _symmetric_terms(product.first, node.indices, bindings)
    right = _symmetric_terms(product.second, node.indices, bindings)
    if left is None or right is None:
        return None
    # (X + Xᵀ) : (Y + Yᵀ) = 2 X : (Y + Yᵀ).
    left_sum, p = left
    right_sum, q = right
    return 2 * p * q, left_sum.first, right_sum


def _reconstruct(tensor: nodes.Tensor) -> nodes.AbstractExpression:
    """Recover a tensor or slice from all its leading components in order."""
    match tensor.entries[0]:
        case nodes.Indexed(a, indices) | nodes.ComponentTensor(nodes.Indexed(a, indices)):
            # Keep any selectors before the axes being reconstructed.
            prefix = indices[: -len(tensor.value_shape)]
        case _:
            return tensor
    if a.value_shape[len(prefix) :] == tensor.value_shape and all(
        alpha_equivalent(entry, a[*prefix, k]) for k, entry in enumerate(tensor.entries)
    ):
        return component(a, prefix)
    return tensor


def _factors(
    read: Callable[[nodes.AbstractExpression], Counter[nodes.AbstractExpression]],
    x: nodes.AbstractExpression,
) -> Counter[nodes.AbstractExpression]:
    """Count repeated factors without expanding shared products."""
    if isinstance(x, nodes.Product):
        return read(x.first) + read(x.second)
    return Counter((x,))


def _integer_entry(factor: nodes.Indexed, values: dict[nodes.Index, int]) -> int:
    entry = factor.expression
    for i in factor.indices:
        assert isinstance(entry, nodes.Tensor) and isinstance(i, nodes.Index | int)
        entry = entry.entries[i if isinstance(i, int) else values[i]]
    assert isinstance(entry, nodes.Integer)
    return entry.value


def _contract_constants(
    node: nodes.IndexSum, factors: Counter[nodes.AbstractExpression]
) -> nodes.AbstractExpression:
    """Contract the integer factors without expanding any field-dependent sums."""
    candidates = set(node.indices)
    literals: dict[nodes.Indexed, int] = {}
    for x, count in factors.items():
        if (
            isinstance(x, nodes.Indexed)
            and isinstance(x.expression, nodes.Tensor)
            and all(isinstance(i, nodes.Index | int) for i in x.indices)
            and all(isinstance(v, nodes.Tensor | nodes.Integer) for v in preorder(x.expression))
        ):
            literals[x] = count
        else:
            candidates.difference_update(dict(x.free_indices))
    if len(candidates) == 0:
        return node

    constants = {
        x: n for x, n in literals.items() if not candidates.isdisjoint(dict(x.free_indices))
    }
    bound = tuple(i for i in node.indices if i in candidates)
    dims = {i: n for i, n in free_indices(*constants) if isinstance(n, int)}
    axes = tuple(i for i in dims if i not in bound)
    # Avoid a larger dense table or more work than a pairwise contraction.
    # Count repeated factors too, since shared products can encode large powers.
    size = sum(prod(n for n in x.expression.value_shape if isinstance(n, int)) for x in constants)
    work = prod(dims.values()) * sum(constants.values())
    if prod(dims[i] for i in axes) > size or work > size**2:
        return node

    def build(prefix: tuple[int, ...]) -> nodes.AbstractExpression:
        if len(prefix) < len(axes):
            extent = dims[axes[len(prefix)]]
            return nodes.Tensor(tuple(build((*prefix, k)) for k in range(extent)))
        total = 0
        for key in product(*(range(dims[i]) for i in bound)):
            values = dict(zip(axes + bound, prefix + key, strict=True))
            total += prod(_integer_entry(x, values) ** n for x, n in constants.items())
        return nodes.Integer(total)

    table = indexed(build(()), axes)
    body = substitute_values(node.expression, dict.fromkeys(constants, nodes.Integer(1)))
    return index_sum(table * body, tuple(i for i in node.indices if i not in bound))


def _contract_identity(
    node: nodes.IndexSum, factors: Counter[nodes.AbstractExpression]
) -> nodes.AbstractExpression:
    """Eliminate an identity factor by substituting its contracted index."""
    one = nodes.Integer(1)
    for factor in factors:
        match factor:
            case nodes.Indexed(nodes.Tensor(entries) as a, (i, j)):
                if a.value_shape != (len(entries), len(entries)) or a != identity(len(entries)):
                    continue
                if i not in node.indices:
                    i, j = j, i
            case nodes.Indexed(nodes.Tensor(entries), (i,)):
                # Projection of a fixed row of the identity leaves a unit vector.
                if entries.count(one) != 1 or entries.count(nodes.Integer(0)) != len(entries) - 1:
                    continue
                j = entries.index(one)
            case _:
                continue
        if i not in node.indices or not isinstance(j, nodes.Index | int):
            continue
        body = substitute_values(node.expression, {factor: one, i: j})
        assert isinstance(body, nodes.AbstractExpression)
        free = dict(body.free_indices)
        # If only the delta carried the remaining summed index, its sum is n.
        if j in node.indices and j not in free:
            body = nodes.Integer(len(entries)) * body
        return index_sum(body, tuple(k for k in node.indices if k in free))
    return node


def _reduce_tensors(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    match node:
        case nodes.Indexed(nodes.Tensor(entries), (int(k), *rest)):
            return indexed(entries[k], tuple(rest))
        case nodes.Tensor():
            return _reconstruct(node)
        case nodes.Indexed(nodes.ComponentTensor(body, bound), selectors):
            return substitute_values(body, dict(zip(bound, selectors, strict=True)))
        case nodes.ComponentTensor(nodes.Indexed(a, selectors), bound) if (
            selectors == bound and set(bound).isdisjoint(dict(a.free_indices))
        ):
            return a
        case _:
            return node


def _simplify(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    match node:
        case nodes.Sum(a, b) if _zero(a):
            return b
        case nodes.Sum(a, b) if _zero(b):
            return a
        case nodes.Product(nodes.Integer(1) | nodes.Float(1.0), b):
            return b
        case nodes.Product(a, nodes.Integer(1) | nodes.Float(1.0)):
            return a
        case nodes.Product(a, b) if _zero(a) or _zero(b):
            return zero_like(node, node.argument_spaces)
        case nodes.Division(a, b) if _zero(a) and not _zero(b):
            return zero_like(node, node.argument_spaces)
        case (
            nodes.BroadcastTo(a)
            | nodes.Indexed(a)
            | nodes.ComponentTensor(a)
            | nodes.IndexSum(a)
            | nodes.Gradient(a)
            | nodes.PullBack(a)
        ) if _zero(a):
            return zero_like(node, node.argument_spaces)
        case nodes.IndexSum():
            return _contract_identity(node, resolve_requests(_factors)(node.expression))
        case _:
            return _reduce_tensors(node)


def _optimise(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    if not isinstance(node, nodes.IndexSum) or _zero(node.expression):
        return _simplify(node)

    operands = symmetric_contraction_operands(node)
    if operands is not None:
        scale, term, symmetric = operands
        value = nodes.IndexSum(term * symmetric, node.indices)
        return value if scale == 1 else nodes.Float(scale) * value

    factors = resolve_requests(_factors)(node.expression)
    result = _contract_identity(node, factors)
    return _contract_constants(node, factors) if result is node else result


def reduce_tensors(expression: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Reduce tensor notation without rewriting scalar arithmetic.

    Select entries of explicit tensors, substitute indices into component
    tensors (β) and recover tensors from their ordered components (η).
    """
    return rewrite(expression, _reduce_tensors)


def simplify(expression: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Reduce tensor notation, zeros, unit factors and identity contractions.

    Assumes defined, finite operands and nonzero divisors. Eliminating a
    zero product can discard an operand, including a division. Floating-point
    exceptions and the sign of zero need not be preserved.
    """
    return rewrite(expression, _simplify)


def optimise(expression: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Simplify and exploit symmetry and small constant tensor contractions.

    In addition to the assumptions of ``simplify``, allow changes to the
    order of floating-point operations and hence to rounding.
    """
    return rewrite(expression, _optimise)


def lower_optimised(f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Lower to checked core normal form under the assumptions of ``optimise``.

    Optimise physical contractions after differentiation, before pullback
    obscures them. Optimise again to reduce the indexing and arithmetic
    introduced by expansion. This assumes finite, defined operands and
    nonzero divisors, and permits changes to rounding. Use ``lower`` to
    preserve explicit arithmetic.
    """
    from ..passes.derivatives import apply_derivatives
    from ..passes.lowering import checked_core, expand_to_core

    physical = optimise(apply_derivatives(f))
    return checked_core(optimise(expand_to_core(physical)))

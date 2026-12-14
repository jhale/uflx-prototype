"""Local algebraic simplification of symbolic expressions."""

from collections.abc import Container

from .. import nodes
from ..tensors import component, identity, index_sum, indexed
from .alpha_equivalence import alpha_equivalent
from .rewriting import rewrite, zero_like
from .substitution import substitute_values
from .traversal import walk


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


def _contract_identity(node: nodes.IndexSum) -> nodes.AbstractExpression:
    """Use ∑ᵢ δᵢⱼ f(i) = f(j), preserving product grouping and argument order."""

    def factors(x: nodes.AbstractExpression) -> tuple[nodes.AbstractExpression, ...]:
        return (x.first, x.second) if isinstance(x, nodes.Product) else ()

    one = nodes.Integer(1)
    for factor in walk((node.expression,), factors):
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
        case nodes.IndexSum():
            operands = symmetric_contraction_operands(node)
            if operands is None:
                return _contract_identity(node)
            scale, term, symmetric = operands
            value = nodes.IndexSum(term * symmetric, node.indices)
            return value if scale == 1 else nodes.Float(scale) * value
        case _:
            return node


def simplify(expression: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Simplify zeros, unit factors, tensor indexing, and symmetric contractions.

    A fixed leading index selects an entry of an explicit tensor (projection).
    Indexing a component tensor substitutes the selectors into its body (β).
    Rebuilding a tensor from its own components in axis order recovers it (η).
    Contracting an identity tensor substitutes one index for the other.

    This opt-in pass assumes defined, finite operands and nonzero divisors.
    It need not preserve floating-point exceptions or the sign of zero.
    """
    return rewrite(expression, _simplify)

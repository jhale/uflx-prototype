# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Local algebraic simplification of symbolic expressions."""

from collections import Counter
from collections.abc import Callable, Generator
from fractions import Fraction
from functools import reduce
from operator import add, mul

from .. import nodes
from ..algorithms.reconstruction import map_values, rebuild_values
from ..algorithms.rewriting import complete_indices, value_rewriter, visit_operands, zero_like
from ..algorithms.scheduler import resolve_requests
from ..binding.locally_nameless import SlotConflict, bind_indices
from ..binding.scope import instantiate, open_scope
from ..nodes.base import template
from ..nodes.structure import value_operands
from ..rules.arithmetic import expand_arithmetic_node
from ..tensors import component, gram, index_sum, indexed, inverse, transpose
from .contractions import (
    contract_constants,
    contract_identity,
    contract_inverse,
    contract_symmetric,
    extract_scale,
)


def _canonical_operands(
    node: nodes.AbstractExpression, done: dict[nodes.AbstractExpression, nodes.AbstractExpression]
) -> Generator[nodes.AbstractExpression, None, nodes.AbstractExpression]:
    """Only these algebra rules may see a body with loose index slots."""
    if isinstance(node, nodes.ComponentTensor | nodes.IndexSum):
        raw = template(node)
        yield from value_operands(raw)
        updated = map_values(node, done.__getitem__, arguments=raw.construction_arguments)
        return updated if updated is node else bind_indices(updated)
    yield from value_operands(node)
    return rebuild_values(node, done)


def _local(
    expression: nodes.AbstractExpression,
    rule: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    visit = _canonical_operands

    def operands(
        node: nodes.AbstractExpression,
        done: dict[nodes.AbstractExpression, nodes.AbstractExpression],
    ) -> Generator[nodes.AbstractExpression, None, nodes.AbstractExpression]:
        if (
            rule is _optimise
            and isinstance(node, nodes.Sum)
            and node.value_shape == ()
            and node.argument_spaces == ()
        ):
            return _sum_operands(node, done)
        return visit(node, done)

    try:
        return value_rewriter(rule, operands=operands, normal="uflx.normal." + rule.__name__)(
            expression
        )
    except SlotConflict:
        # Reconstructing a slice can introduce a new binder at a level
        # occupied by an outer index. Retry these pure rules with names.
        visit = visit_operands
        return value_rewriter(rule, operands=operands)(expression)


def _zero(value: nodes.AbstractExpression) -> bool:
    return isinstance(value, nodes.Zero) or (
        isinstance(value, (nodes.Integer, nodes.Float)) and value.value == 0
    )


def _reconstruct(tensor: nodes.Tensor) -> nodes.AbstractExpression:
    """Recover a tensor or slice from all its leading components in order."""
    match tensor.entries[0]:
        case (
            nodes.Indexed(a, indices) | nodes.ComponentTensor(opened=(nodes.Indexed(a, indices), _))
        ):
            # Keep any selectors before the axes being reconstructed.
            prefix = indices[: -len(tensor.value_shape)]
        case _:
            return tensor
    if a.value_shape[len(prefix) :] == tensor.value_shape and all(
        entry is a[*prefix, k] for k, entry in enumerate(tensor.entries)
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


def _reduce_tensors(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    match template(node):
        case nodes.Indexed(nodes.Tensor(entries), (int(k), *rest)):
            return indexed(entries[k], tuple(rest))
        case nodes.Tensor() as tensor:
            return _reconstruct(tensor)
        case nodes.Indexed(nodes.IndexSum() as total, selectors):
            # A selector may itself be an index from the cached opening.
            body, indices = open_scope(total)
            return index_sum(indexed(body, selectors), indices)
        case nodes.Indexed(nodes.ComponentTensor() as tensor, selectors) if (
            template(tensor).opened.axes == template(tensor).opened.indices
        ):
            return instantiate(tensor, selectors)
        case nodes.ComponentTensor(opened=(nodes.Indexed(a, selectors), axes)) as tensor if (
            selectors == axes == tensor.opened.indices
            and set(axes).isdisjoint(dict(a.free_indices))
        ):
            return a
        case _:
            return node


def _simplify(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    match template(node):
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
            nodes.Indexed(a)
            | nodes.ComponentTensor(opened=(a, _))
            | nodes.IndexSum(opened=(a, _))
            | nodes.Gradient(a)
            | nodes.PullBack(a)
            | nodes.ReferenceValue(a)
        ) if _zero(a):
            return zero_like(node, node.argument_spaces)
        case nodes.IndexSum(opened=(body, _)):
            assert isinstance(node, nodes.IndexSum)
            result = contract_identity(node, resolve_requests(_factors)(body))
            return node if result is None else result
        case _:
            return _reduce_tensors(node)


def _exact_float(value: Fraction, original: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Fold a literal coefficient only if its value is exactly representable."""
    try:
        rounded = float(value)
    except OverflowError:
        return original
    return nodes.Float(rounded) if rounded == value else original


def factor_measure(
    *factors: nodes.AbstractExpression,
) -> tuple[nodes.AbstractExpression, nodes.AbstractExpression | None]:
    """Split a product containing a volume or surface measure into numerator and scale.

    Collect divisions by the signed determinant or embedded density through products,
    sums with equal weights and nonempty contractions. With no cancellation
    return the original product and None.
    """
    for k, measure in enumerate(factors):
        if isinstance(measure, nodes.Absolute) and measure.operand.scalar_type == "real":
            divisor = measure.operand
        elif isinstance(measure, nodes.SquareRoot) and measure.scalar_type == "real":
            divisor = measure
        else:
            continue
        rest = factors[:k] + factors[k + 1 :]
        if len(rest) == 0:
            break
        value = reduce(mul, rest)
        numerator, n = resolve_requests(_remove_divisor)(value, divisor)
        if n > 0:
            return numerator, _measure_scale(measure, divisor, n)
    return (reduce(mul, factors) if len(factors) > 0 else nodes.Float(1.0)), None


def _remove_divisor(
    read: Callable[
        [nodes.AbstractExpression, nodes.AbstractExpression], tuple[nodes.AbstractExpression, int]
    ],
    e: nodes.AbstractExpression,
    d: nodes.AbstractExpression,
) -> tuple[nodes.AbstractExpression, int]:
    match e:
        case nodes.Division(a, b) if b == d:
            x, n = read(a, d)
            return x, n + 1
        case nodes.Product(a, b):
            x, m = read(a, d)
            y, n = read(b, d)
            if m + n > 0:
                return _simplify(x * y), m + n
        case nodes.Sum(a, b):
            x, m = read(a, d)
            y, n = read(b, d)
            if m == n and n > 0:
                return x + y, n
        case nodes.IndexSum(opened=(a, indices)) if set(indices).isdisjoint(dict(d.free_indices)):
            dims = dict(a.free_indices)
            if all(isinstance(dims[i], int) and dims[i] != 0 for i in indices):
                x, n = read(a, d)
                return index_sum(x, indices), n
        case _:
            pass
    return e, 0


def _power(x: nodes.AbstractExpression, n: int) -> nodes.AbstractExpression:
    """Rebuild repeated factors without expanding shared powers."""
    if n == 0:
        return nodes.Integer(1)
    result = None
    while n > 0:
        if n % 2 == 1:
            result = x if result is None else result * x
        n //= 2
        if n > 0:
            x = x * x
    assert result is not None
    return result


def _measure_scale(
    measure: nodes.AbstractExpression, divisor: nodes.AbstractExpression, n: int
) -> nodes.AbstractExpression:
    """Only odd powers of a signed determinant retain the orientation sign."""
    magnitude = _power(nodes.Integer(1) / measure, n - 1)
    if measure == divisor or n % 2 == 0:
        return magnitude
    sign = measure / divisor
    return sign if n == 1 else sign * magnitude


def _product(factors: Counter[nodes.AbstractExpression]) -> nodes.AbstractExpression:
    if len(factors) == 0:
        return nodes.Integer(1)
    return reduce(mul, (_power(x, n) for x, n in factors.items()))


def _cofactor(
    product: nodes.AbstractExpression, factor: nodes.AbstractExpression
) -> nodes.AbstractExpression | None:
    """Recognise a direct factor without unpacking a shared product."""
    if isinstance(product, nodes.Product) and not isinstance(factor, nodes.Float | nodes.Integer):
        if product.first is factor:
            return product.second
        if product.second is factor:
            return product.first
    return None


def _fold_pair(node: nodes.Sum) -> nodes.AbstractExpression:
    a, b = node.first, node.second
    if _zero(a):
        return b
    if _zero(b):
        return a
    if isinstance(a, nodes.Integer | nodes.Float) and isinstance(b, nodes.Integer | nodes.Float):
        return _exact_float(Fraction(a.value) + Fraction(b.value), node)
    if a == b:
        return nodes.Float(2.0) * a
    x = _cofactor(a, b)
    if x is not None and x.free_indices == ():
        return (x + nodes.Integer(1)) * b
    x = _cofactor(b, a)
    if x is not None and x.free_indices == ():
        return (nodes.Integer(1) + x) * a
    return node


def _sum_operands(
    node: nodes.Sum, done: dict[nodes.AbstractExpression, nodes.AbstractExpression]
) -> Generator[nodes.AbstractExpression, None, nodes.AbstractExpression]:
    """Fold interior additions locally and collect only at the root of a scalar sum."""

    # Interior sums are not fixed points. Keep them out of the rewrite cache
    # so another consumer can still optimise them independently.
    local: dict[nodes.AbstractExpression, nodes.AbstractExpression] = {}
    pending = [node]
    while len(pending) > 0:
        term = pending[-1]
        a, b = term.first, term.second
        # A repeated operand can itself be a large sum. Let the scheduler
        # optimise it once for both the addition and the multiplication.
        shared = a is b or _cofactor(a, b) is not None or _cofactor(b, a) is not None
        for child in (a, b):
            if child in local:
                continue
            if isinstance(child, nodes.Sum) and not shared and child not in done:
                pending.append(child)
                break
            yield child
            local[child] = done[child]
        else:
            _ = pending.pop()
            rebuilt = term if local[a] is a and local[b] is b else local[a] + local[b]
            assert isinstance(rebuilt, nodes.Sum)
            folded = rebuilt if term is node else _fold_pair(rebuilt)
            if folded is not rebuilt:
                folded = complete_indices(rebuilt, folded)
                yield folded
                folded = done[folded]
            local[term] = folded
    return local[node]


def _collect(node: nodes.Sum) -> nodes.AbstractExpression:
    """Collect scalar products without distributing over sums or permuting argument slots."""
    if node.value_shape != () or node.argument_spaces != ():
        return node
    folded = _fold_pair(node)
    if folded is not node:
        return folded

    # Look through additions only. Products containing sums stay factored.
    terms: list[nodes.AbstractExpression] = [node]
    seen = set()
    products = []
    factors = resolve_requests(_factors)
    while len(terms) > 0:
        term = terms.pop()
        if isinstance(term, nodes.Sum):
            # Keep shared sums intact. Flattening a DAG as a tree can be exponential.
            if term in seen:
                return node
            seen.add(term)
            terms.extend((term.second, term.first))
        else:
            products.append((term, factors(term)))

    # Factor independent groups in one pass. Prefer the most frequent
    # factors and defer overlaps until the rewritten sum is visited again.
    groups: dict[nodes.AbstractExpression, list[int]] = {}
    for k, (_, fs) in enumerate(products):
        for factor in fs:
            if not isinstance(factor, nodes.Float | nodes.Integer):
                groups.setdefault(factor, []).append(k)

    replacements: dict[int, nodes.AbstractExpression | None] = {}
    for positions in sorted(groups.values(), key=len, reverse=True):
        if len(positions) < 2:
            break
        if not replacements.keys().isdisjoint(positions):
            continue
        for k in positions:
            replacements[k] = None
        group = [products[k][1] for k in positions]
        common = reduce(lambda left, right: left & right, group)
        # Leave numerical coefficients in the sum so they can be added exactly.
        common = Counter({f: n for f, n in common.items() if f in groups})
        coefficient = reduce(add, (_product(fs - common) for fs in group))
        replacements[positions[0]] = coefficient * _product(common)

    if len(replacements) == 0:
        return node
    # Preserve the position of each group's first term and all unrelated terms.
    result = (replacements.get(k, term) for k, (term, _) in enumerate(products))
    return reduce(add, (term for term in result if term is not None))


def _optimise(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    match node:
        case nodes.Tensor(entries) if all(isinstance(x, nodes.Zero) for x in entries):
            return zero_like(node, node.argument_spaces)
        case nodes.Sum(a, b) if not _zero(a) and not _zero(b):
            return _collect(node)
        case nodes.Product(nodes.Float(a), y) | nodes.Product(y, nodes.Float(a)) if isinstance(
            y, nodes.Product
        ):
            match y:
                case nodes.Product(nodes.Float(b), x) | nodes.Product(x, nodes.Float(b)):
                    scale = _exact_float(Fraction(a) * Fraction(b), node)
                    return node if scale is node else scale * x
                case _:
                    return _simplify(node)
        case nodes.Division(nodes.Integer(p), nodes.Integer(q)) if q != 0 and p != 0:
            return _exact_float(Fraction(p, q), node)
        case nodes.Product(nodes.Float(a), nodes.Float(b)) if a != 0 and b != 0:
            return _exact_float(Fraction(a) * Fraction(b), node)
        case nodes.Product(x, (nodes.Absolute() | nodes.SquareRoot()) as m) | nodes.Product(
            (nodes.Absolute() | nodes.SquareRoot()) as m, x
        ):
            numerator, scale = factor_measure(x, m)
            return numerator * scale if scale is not None else _simplify(node)
        case nodes.IndexSum() if not _zero(template(node).opened.body):
            factors = resolve_requests(_factors)(template(node).opened.body)
        case _:
            return _simplify(node)

    for rule in (
        contract_inverse,
        contract_symmetric,
        contract_identity,
        contract_constants,
        extract_scale,
    ):
        result = rule(node, factors)
        if result is not None:
            return result
    return node


def _scalarisation_rule(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    if isinstance(node, nodes.Inverse):
        x = node.matrix
        if x.value_shape[0] != x.value_shape[1]:
            return inverse(gram(x)) @ transpose(x)
    return expand_arithmetic_node(node)


def expand_for_scalarisation(expression: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Expand tensor arithmetic and full-column-rank pseudoinverses in one traversal.

    Forming the Gram matrix squares the condition number. Backends that solve
    least-squares problems directly should use expand_arithmetic instead.
    """
    return _local(expression, _scalarisation_rule)


def reduce_tensors(expression: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Remove redundant tensor construction and indexing.

    Select entries, push indexing through sums, substitute component indices
    and recover tensors from their ordered components. Scalar arithmetic stays as written.

    **Simple** — Extract the second entry of an explicit vector.

    >>> from uflx.arithmetic import num
    >>> from uflx.optimisation import reduce_tensors
    >>> from uflx.tensors import tensor
    >>> row = tensor((num(3), num(5)))
    >>> reduce_tensors(row[1]) == num(5)
    True

    **Advanced** — Select a row of a matrix before summing its entries.

    >>> from uflx.forms import function
    >>> from uflx.geometry import euclidean_space
    >>> from uflx.optimisation import reduce_tensors
    >>> from uflx.tensors import component_tensor, index, index_sum
    >>> A = function(euclidean_space((2, 3)), "A")
    >>> i, j = index("i"), index("j")
    >>> rows = component_tensor(index_sum(A[i, j], (j,)), (i,))
    >>> reduce_tensors(rows[1]) == index_sum(A[1, j], (j,))
    True
    """
    return _local(expression, _reduce_tensors)


def simplify(expression: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Remove redundant tensor operations, zero terms and identity factors.

    Assume finite, defined operands and nonzero divisors. Removing a term
    can suppress a floating-point exception or change the sign of zero.

    **Simple** — Remove multiplication by one.

    >>> from uflx.arithmetic import num
    >>> from uflx.optimisation import simplify
    >>> a = num(5)
    >>> simplify(num(1) * a) == a
    True

    **Advanced** — Collapse an indexed sum against a row of the identity matrix.

    >>> from uflx.forms import function
    >>> from uflx.geometry import euclidean_space
    >>> from uflx.optimisation import simplify
    >>> from uflx.tensors import identity, index, index_sum
    >>> v = function(euclidean_space((3,)), "v")
    >>> i = index("i")
    >>> expr = index_sum(identity(3)[1, i] * v[i], (i,))
    >>> simplify(expr) == v[1]
    True
    """
    return _local(expression, _simplify)


def optimise(expression: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Simplify an expression and reduce repeated arithmetic.

    Factor common terms, exploit symmetry and evaluate small constant
    tensor sums. Cancel inverse products assuming full column rank.
    Like ``simplify``, assume finite, defined operands and nonzero divisors.
    Reordering operations can change rounding.

    **Simple** — Combine two copies of a scalar.

    >>> from uflx.arithmetic import num
    >>> from uflx.forms import function
    >>> from uflx.geometry import euclidean_space
    >>> from uflx.optimisation import optimise
    >>> x = function(euclidean_space(), "x")
    >>> optimise(x + x) == num(2.0) * x
    True

    **Advanced** — Evaluate the squared length of a constant vector.

    >>> from uflx.arithmetic import num
    >>> from uflx.optimisation import optimise
    >>> from uflx.tensors import index, index_sum, tensor
    >>> i = index("i")
    >>> v = tensor((num(2), num(-3)))
    >>> optimise(index_sum(v[i] * v[i], (i,))) == num(13)
    True
    """
    return _local(expression, _optimise)

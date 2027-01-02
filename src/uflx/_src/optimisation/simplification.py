# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Local algebraic simplification of symbolic expressions."""

from collections import Counter
from collections.abc import Callable, Generator
from fractions import Fraction
from functools import cache, reduce
from math import prod
from operator import add, mul

from .. import nodes
from ..algorithms.completion import check_rewrite, zero_like
from ..algorithms.reconstruction import rebuild_values
from ..algorithms.rewriting import value_rewriter
from ..algorithms.scheduler import resolve
from ..algorithms.traversal import canonical_values, fresh_operands, walk_graph
from ..binding.occurrence import occurs
from ..binding.scope import instantiate, open_scope
from ..linearity import has_zero_group, is_zero, linear_operands
from ..literals import num
from ..nodes.base import template
from ..nodes.domains import is_point_domain
from ..nodes.static import is_statically_nonempty_sum
from ..rules.arithmetic import expand_arithmetic_node
from ..tensors import gram, index_sum, indexed, inverse, transpose
from .contractions import (
    contract_constants,
    contract_identity,
    contract_inverse,
    contract_symmetric,
    separate_sum,
)


def _local(
    expression: nodes.AbstractExpression,
    rule: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    return value_rewriter(rule, normal="uflx.normal." + rule.__name__)(expression)


def _vanishes(node: nodes.AbstractExpression) -> bool:
    """A multilinear operation vanishes if one whole argument group is zero."""
    # Keep explicit binders intact, including the operator of a restriction.
    if node.is_terminal or isinstance(node, nodes.Operator) or node.scalar_type == "boolean":
        return False

    if isinstance(node, nodes.Division) and is_zero(node.denominator):
        return False

    if isinstance(node, nodes.Determinant) and isinstance(node.matrix, nodes.Zero):
        return node.matrix.value_shape[0] != 0

    groups, _ = linear_operands(node)
    return has_zero_group(groups)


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
        return a[prefix]

    return tensor


def _factors(
    root: nodes.AbstractExpression,
    done: dict[nodes.AbstractExpression, Counter[nodes.AbstractExpression]],
) -> Counter[nodes.AbstractExpression]:
    """Count repeated factors without expanding shared products."""

    def visit(
        node: nodes.AbstractExpression,
    ) -> Generator[nodes.AbstractExpression, None, Counter[nodes.AbstractExpression]]:
        if isinstance(node, nodes.Product):
            yield node.first
            yield node.second
            return done[node.first] + done[node.second]

        return Counter((node,))

    return resolve(root, visit, done)


def _reduce_tensors(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    match template(node):
        case nodes.Indexed(nodes.Tensor(entries), (int(k), *rest)):
            return indexed(entries[k], *rest)
        case nodes.Tensor() as tensor:
            return _reconstruct(tensor)

        case nodes.Indexed(nodes.IndexSum() as total, selectors):
            # A selector may itself be an index from the cached opening.
            body, axes = open_scope(total)
            return index_sum(indexed(body, *selectors), *axes)

        case nodes.Indexed(nodes.ComponentTensor() as tensor, selectors) if (
            tensor.canonical.repetitions == ()
        ):
            return instantiate(tensor, selectors)

        case nodes.ComponentTensor(opened=(nodes.Indexed(a, selectors), _)) as tensor if (
            tensor.opened.repetitions == ()
            and selectors == tensor.opened.indices
            and set(selectors).isdisjoint(dict(a.free_indices))
        ):
            return a

        case _:
            return node


def _repeat_sum(node: nodes.IndexSum) -> nodes.AbstractExpression:
    """Fold fixed multiplicities, retaining possibly empty runtime repetitions."""
    if 0 in node.extents:
        return zero_like(node, node.argument_spaces)

    view = node.opened
    repetitions = view.repetitions
    count = prod(a for a in repetitions if isinstance(a, int))
    runtime = tuple(a for a in repetitions if isinstance(a, nodes.AbstractExtent))

    # Keep runtime repetitions outside the named contraction. This lets
    # contraction rules simplify the body even when the range may be empty.
    value = index_sum(view.body, *view.indices)
    if count != 1:
        value = num(count) * value

    return index_sum(value, *runtime)


def _simplify(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    match template(node):
        case nodes.Integral(value, region) if value.domain is None and is_point_domain(region):
            return value
        case nodes.Sum(a, b) if is_zero(a):
            return b
        case nodes.Sum(a, b) if is_zero(b):
            return a
        case nodes.Product(nodes.Integer(1) | nodes.Float(1.0), b):
            return b
        case nodes.Product(a, nodes.Integer(1) | nodes.Float(1.0)):
            return a
        # Keep integer table rows intact for exact contraction and fixed indexing.
        case nodes.Tensor() as table if is_zero(table):
            return node
        case nodes.Indexed(nodes.Tensor(), (int(), *_)):
            return _reduce_tensors(node)
        case value if _vanishes(value):
            return zero_like(node, node.argument_spaces)

        case nodes.IndexSum(opened=(body, _)):
            assert isinstance(node, nodes.IndexSum)
            if node.canonical.repetitions != ():
                return _repeat_sum(node)

            result = contract_identity(node, _factors(body, {}))
            return node if result is None else result

        case _:
            return _reduce_tensors(node)


def _exact_float(value: Fraction, original: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Fold a literal coefficient only if its value is exactly representable."""
    try:
        rounded = float(value)
    except OverflowError:
        return original

    return num(rounded) if rounded == value else original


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
        numerator, n = _remove_divisor(value, divisor)

        if n > 0:
            return numerator, _measure_scale(measure, divisor, n)

    return (reduce(mul, factors) if len(factors) > 0 else num(1.0)), None


def _remove_divisor(
    root: nodes.AbstractExpression, divisor: nodes.AbstractExpression
) -> tuple[nodes.AbstractExpression, int]:
    """Extract the common denominator power and its numerator in one postorder pass."""
    done: dict[nodes.AbstractExpression, tuple[nodes.AbstractExpression, int]] = {}

    def visit(
        e: nodes.AbstractExpression,
    ) -> Generator[nodes.AbstractExpression, None, tuple[nodes.AbstractExpression, int]]:
        match e:
            case nodes.Division(a, b) if b == divisor:
                yield a
                x, n = done[a]
                return x, n + 1

            case nodes.Product(a, b) | nodes.Sum(a, b):
                yield a
                yield b
                x, m = done[a]
                y, n = done[b]

                if isinstance(e, nodes.Product):
                    if m + n > 0:
                        return _simplify(x * y), m + n
                elif m == n and n > 0:
                    return x + y, n

            case nodes.IndexSum(opened=(a, axes)) if set(e.opened.indices).isdisjoint(
                dict(divisor.free_indices)
            ):
                if is_statically_nonempty_sum(e):
                    yield a
                    x, n = done[a]
                    return index_sum(x, *axes), n

            case _:
                pass

        return e, 0

    return resolve(root, visit, done)


def _power(x: nodes.AbstractExpression, n: int) -> nodes.AbstractExpression:
    """Rebuild repeated factors without expanding shared powers."""
    if n == 0:
        return num(1)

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
    magnitude = _power(num(1) / measure, n - 1)
    if measure == divisor or n % 2 == 0:
        return magnitude

    sign = measure / divisor
    return sign if n == 1 else sign * magnitude


def _product(factors: Counter[nodes.AbstractExpression]) -> nodes.AbstractExpression:
    if len(factors) == 0:
        return num(1)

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
    if is_zero(a):
        return b

    if is_zero(b):
        return a

    if isinstance(a, nodes.Integer | nodes.Float) and isinstance(b, nodes.Integer | nodes.Float):
        return _exact_float(Fraction(a.value) + Fraction(b.value), node)

    if a == b:
        return num(2.0) * a

    x = _cofactor(a, b)
    if x is not None and x.free_indices == ():
        return (x + num(1)) * b

    x = _cofactor(b, a)
    if x is not None and x.free_indices == ():
        return (num(1) + x) * a

    return node


def _shared_sums(
    root: nodes.AbstractExpression,
    children: Callable[[nodes.AbstractExpression], tuple[nodes.AbstractExpression, ...]],
) -> set[nodes.Sum]:
    """Find additions with multiple uses before choosing which sums to flatten."""
    # Most forms have no nested scalar additions. Inspect their closed graph
    # before paying to open binders, including already optimised subtrees.
    if not any(
        isinstance(node, nodes.Sum)
        and (isinstance(node.first, nodes.Sum) or isinstance(node.second, nodes.Sum))
        for node in canonical_values(root)
    ):
        return set()

    uses: Counter[nodes.Sum] = Counter()
    for node in walk_graph((root,), children):
        for child in children(node):
            if isinstance(child, nodes.Sum):
                uses[child] += 1

    return {term for term, count in uses.items() if count > 1}


def _sum_operands(
    node: nodes.Sum,
    done: dict[nodes.AbstractExpression, nodes.AbstractExpression],
    shared: set[nodes.Sum],
) -> Generator[nodes.AbstractExpression, None, nodes.AbstractExpression]:
    """Fold interior additions locally and collect only at the root of a scalar sum."""

    # Interior sums are not fixed points. Keep them out of the rewrite cache
    # so another consumer can still optimise them independently.
    local: dict[nodes.AbstractExpression, nodes.AbstractExpression] = {}

    # A rewritten prefix can coincide with an unrelated term in another output.
    # Preserve it only in the sum that used the original prefix.
    boundaries: set[nodes.Sum] = set()
    pending = [node]

    while len(pending) > 0:
        term = pending[-1]
        a, b = term.first, term.second

        # A repeated operand can itself be a large sum. Let the scheduler
        # optimise it once for both the addition and the multiplication.
        paired = a is b or _cofactor(a, b) is not None or _cofactor(b, a) is not None

        for child in (a, b):
            if child in local:
                continue

            if isinstance(child, nodes.Sum) and not paired and child not in shared:
                pending.append(child)
                break

            yield child
            result = done[child]
            if child in shared and isinstance(result, nodes.Sum):
                boundaries.add(result)

            local[child] = result
        else:
            _ = pending.pop()
            rebuilt = term if local[a] is a and local[b] is b else local[a] + local[b]
            assert isinstance(rebuilt, nodes.Sum)

            folded = _collect(rebuilt, boundaries) if term is node else _fold_pair(rebuilt)
            if folded is not rebuilt:
                folded = check_rewrite(rebuilt, folded)
                yield folded
                folded = done[folded]

            local[term] = folded

    return local[node]


def _additive_terms(node: nodes.Sum, boundaries: set[nodes.Sum]) -> list[nodes.AbstractExpression]:
    """Flatten additions in source order, keeping shared sums intact."""
    pending = [node.second, node.first]
    terms = []
    seen = set()

    while len(pending) > 0:
        term = pending.pop()
        if isinstance(term, nodes.Sum) and term not in boundaries:
            # Rewrites can introduce sharing absent from the original graph.
            if term in seen:
                return []

            seen.add(term)
            pending.extend((term.second, term.first))
        else:
            terms.append(term)

    return terms


def _factor_groups(products: list[Counter[nodes.AbstractExpression]]) -> list[list[int]]:
    """Prefer frequent factors, deferring overlapping groups to the next rewrite."""
    positions: dict[nodes.AbstractExpression, list[int]] = {}

    for k, factors in enumerate(products):
        for factor in factors:
            if not isinstance(factor, nodes.Float | nodes.Integer):
                positions.setdefault(factor, []).append(k)

    groups = []
    used: set[int] = set()

    for group in sorted(positions.values(), key=len, reverse=True):
        if len(group) < 2:
            break

        if used.isdisjoint(group):
            groups.append(group)
            used.update(group)

    return groups


def _factor_group(products: list[Counter[nodes.AbstractExpression]]) -> nodes.AbstractExpression:
    """Extract the common powers, leaving numerical coefficients to add exactly."""
    powers = reduce(lambda a, b: a & b, products)
    common = Counter(
        {x: n for x, n in powers.items() if not isinstance(x, nodes.Float | nodes.Integer)}
    )

    coefficient = reduce(add, (_product(product - common) for product in products))
    return coefficient * _product(common)


def _collect(node: nodes.Sum, boundaries: set[nodes.Sum]) -> nodes.AbstractExpression:
    """Collect products in a scalar sum, keeping products of sums factored."""
    folded = _fold_pair(node)
    if folded is not node:
        return folded

    terms = _additive_terms(node, boundaries)
    factors: dict[nodes.AbstractExpression, Counter[nodes.AbstractExpression]] = {}
    products = [_factors(term, factors) for term in terms]
    groups = _factor_groups(products)
    if len(groups) == 0:
        return node

    # Keep each group at its first occurrence and unrelated terms in place.
    removed: set[int] = set()
    for group in groups:
        terms[group[0]] = _factor_group([products[k] for k in group])
        removed.update(group[1:])

    return reduce(add, (term for k, term in enumerate(terms) if k not in removed))


def _optimise(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    match node:
        case nodes.Restriction(operator=op):
            # Within algebra, a constant field contributes its value.
            (x,) = op.bound()
            return node if occurs(x, op.opened.body) else op.opened.body

        case nodes.Application(operator=field, point=nodes.AbstractExpression()) if (
            field.domain is None
        ):
            return field

        case nodes.Inverse(nodes.Inverse(A)):
            return A
        case nodes.Application(
            nodes.Inverse(A), (nodes.Application(B, (nodes.AbstractExpression() as x,)),)
        ) | nodes.Application(
            A, (nodes.Application(nodes.Inverse(B), (nodes.AbstractExpression() as x,)),)
        ) if A == B and node.domain == x.domain and node.scalar_type == x.scalar_type:
            return x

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

        case nodes.IndexSum(canonical=view) if view.repetitions == () and not is_zero(view.body):
            factors = _factors(view.body, {})
        case _:
            return _simplify(node)

    for rule in (
        contract_inverse,
        contract_symmetric,
        contract_identity,
        contract_constants,
        separate_sum,
    ):
        result = rule(node, factors)
        if result is not None:
            return result

    return node


def _scalarisation_rule(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    if isinstance(node, nodes.Inverse) and node.target is None:
        x = node.operand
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

    >>> from uflx.forms import variable
    >>> from uflx.spaces import euclidean_space
    >>> from uflx.optimisation import reduce_tensors
    >>> from uflx.tensors import component_tensor, index, index_sum
    >>> A = variable("A", euclidean_space(2, 3))
    >>> i, j = index("i"), index("j")
    >>> rows = component_tensor(index_sum(A[i, j], j), i)
    >>> reduce_tensors(rows[1]) == index_sum(A[1, j], j)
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

    >>> from uflx.forms import variable
    >>> from uflx.spaces import euclidean_space
    >>> from uflx.optimisation import simplify
    >>> from uflx.tensors import identity, index, index_sum
    >>> v = variable("v", euclidean_space(3))
    >>> i = index("i")
    >>> expr = index_sum(identity(3)[1, i] * v[i], i)
    >>> simplify(expr) == v[1]
    True
    """
    return _local(expression, _simplify)


def optimise(expression: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Simplify an expression and reduce repeated arithmetic.

    Factor common terms, exploit symmetry and evaluate small constant
    tensor sums. Collect shared scalar sums separately so that their
    consumers can reuse the result. Cancel inverse products assuming full column rank.
    Like ``simplify``, assume finite, defined operands and nonzero divisors.
    Reordering operations can change rounding.

    **Simple** — Combine two copies of a scalar.

    >>> from uflx.arithmetic import num
    >>> from uflx.forms import variable
    >>> from uflx.spaces import euclidean_space
    >>> from uflx.optimisation import optimise
    >>> x = variable("x", euclidean_space())
    >>> optimise(x + x) == num(2.0) * x
    True

    **Advanced** — Evaluate the squared length of a constant vector.

    >>> from uflx.arithmetic import num
    >>> from uflx.optimisation import optimise
    >>> from uflx.tensors import index, index_sum, tensor
    >>> i = index("i")
    >>> v = tensor((num(2), num(-3)))
    >>> optimise(index_sum(v[i] * v[i], i)) == num(13)
    True
    """
    normal = "uflx.normal._optimise"
    if normal in expression.__dict__:
        return expression

    # Analyse and rebuild each binder with the same fresh declarations.
    opening = cache(fresh_operands)
    shared = _shared_sums(expression, lambda node: opening(node)[0])

    def operands(
        node: nodes.AbstractExpression,
        done: dict[nodes.AbstractExpression, nodes.AbstractExpression],
    ) -> Generator[nodes.AbstractExpression, None, nodes.AbstractExpression]:
        if isinstance(node, nodes.Sum) and node.value_shape == () and node.argument_spaces == ():
            return (yield from _sum_operands(node, done, shared))

        children, arguments = opening(node)
        yield from children
        return rebuild_values(node, done, arguments)

    # A sum collected around a shared prefix may factor differently on its own.
    marker = None if len(shared) > 0 else normal
    return value_rewriter(_optimise, operands=operands, normal=marker)(expression)

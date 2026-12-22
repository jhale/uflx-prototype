"""Local algebraic simplification of symbolic expressions."""

from collections import Counter
from collections.abc import Callable
from fractions import Fraction
from functools import reduce
from itertools import product
from math import prod
from operator import add, mul

from .. import nodes
from ..nodes.static import free_indices
from ..tensors import component, identity, index_sum, indexed, inverse, transpose
from .alpha_equivalence import alpha_equivalent
from .rewriting import rewrite, zero_like
from .substitution import substitute_values
from .traversal import resolve_requests, walk


def _zero(value: nodes.AbstractExpression) -> bool:
    return isinstance(value, nodes.Zero) or (
        isinstance(value, (nodes.Integer, nodes.Float)) and value.value == 0
    )


def _contracted_pair(
    node: nodes.IndexSum, factors: Counter[nodes.AbstractExpression]
) -> tuple[nodes.AbstractExpression, nodes.AbstractExpression] | None:
    """Find two contracted factors up to index-independent scalar multiples."""
    bound = set(node.indices)

    def independent(x: nodes.AbstractExpression) -> bool:
        # Moving form arguments could permute slots.
        return x.argument_spaces == () and bound.isdisjoint(dict(x.free_indices))

    pair = []
    for x, count in factors.items():
        if independent(x):
            continue
        # A shared product can encode a large power. Never expand it.
        if len(pair) + count > 2:
            return None
        while isinstance(x, nodes.Division) and independent(x.denominator):
            x = x.numerator
        pair.extend([x] * count)
    return (pair[0], pair[1]) if len(pair) == 2 else None


def _symmetric_part(
    expr: nodes.AbstractExpression, indices: tuple[nodes.Index, ...]
) -> nodes.Indexed | None:
    """Return one term of X[i,j] + X[j,i] when X is independent of i and j."""
    match expr:
        case nodes.Sum(nodes.Indexed(x, ij) as term, nodes.Indexed(y, ji)) if (
            x == y
            and ij == ji[::-1]
            and ij in (indices, indices[::-1])
            and set(indices).isdisjoint(dict(x.free_indices))
        ):
            return term
        case _:
            return None


def _nonempty(node: nodes.IndexSum) -> bool:
    dims = dict(node.expression.free_indices)
    return all(isinstance(dims[i], int) and dims[i] != 0 for i in node.indices)


def _contract_symmetric(
    node: nodes.IndexSum, factors: Counter[nodes.AbstractExpression]
) -> nodes.AbstractExpression:
    """Use (X + Xᵀ) : (Y + Yᵀ) = 2 X : (Y + Yᵀ)."""
    if len(node.indices) != 2 or node.scalar_type != "real" or node.value_shape != ():
        return node
    pair = _contracted_pair(node, factors)
    if pair is None:
        return node
    left, right = pair
    term = _symmetric_part(left, node.indices)
    if term is None or _symmetric_part(right, node.indices) is None:
        return node

    # An empty sum must not evaluate a coefficient outside the sum.
    if not _nonempty(node):
        return node
    scale = substitute_values(node.expression, dict.fromkeys(pair, nodes.Integer(1)))
    return (nodes.Float(2.0) * scale) * index_sum(term * right, node.indices)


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
            and all(isinstance(v, nodes.Tensor | nodes.Integer) for v in walk(x.expression))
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
        case nodes.Indexed(nodes.ComponentTensor(body, axes) as tensor, selectors) if (
            axes == tensor.indices
        ):
            return substitute_values(body, dict(zip(tensor.indices, selectors, strict=True)))
        case nodes.ComponentTensor(nodes.Indexed(a, selectors), axes) as tensor if (
            selectors == axes == tensor.indices and set(axes).isdisjoint(dict(a.free_indices))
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
            nodes.Indexed(a)
            | nodes.ComponentTensor(a)
            | nodes.IndexSum(a)
            | nodes.Gradient(a)
            | nodes.PullBack(a)
            | nodes.ReferenceValue(a)
        ) if _zero(a):
            return zero_like(node, node.argument_spaces)
        case nodes.IndexSum():
            return _contract_identity(node, resolve_requests(_factors)(node.expression))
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
    """Split a product containing ``|d|`` into a numerator and a common scale.

    Collect divisions by the same real d through products, sums with equal
    weights and nonempty contractions. With no cancellation
    return the original product and None.
    """
    for k, measure in enumerate(factors):
        if not isinstance(measure, nodes.Absolute) or measure.operand.scalar_type != "real":
            continue
        rest = factors[:k] + factors[k + 1 :]
        if len(rest) == 0:
            break
        value = reduce(mul, rest)
        numerator, n = resolve_requests(_remove_divisor)(value, measure.operand)
        if n > 0:
            return numerator, _measure_scale(measure, n)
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
        case nodes.IndexSum(a, indices) if set(indices).isdisjoint(dict(d.free_indices)):
            dims = dict(a.free_indices)
            if all(isinstance(dims[i], int) and dims[i] != 0 for i in indices):
                x, n = read(a, d)
                return index_sum(x, indices), n
        case _:
            pass
    return e, 0


def _power(x: nodes.AbstractExpression, n: int) -> nodes.AbstractExpression:
    """Rebuild repeated factors without expanding shared powers."""
    result = None
    while n > 0:
        if n % 2 == 1:
            result = x if result is None else result * x
        n //= 2
        if n > 0:
            x = x * x
    assert result is not None
    return result


def _measure_scale(measure: nodes.Absolute, n: int) -> nodes.AbstractExpression:
    """|d| / d^n = sign(d)^n / |d|^(n-1)."""
    sign = measure / measure.operand
    if n == 1:
        return sign
    magnitude = _power(nodes.Integer(1) / measure, n - 1)
    return sign * magnitude if n % 2 == 1 else magnitude


def _product(factors: Counter[nodes.AbstractExpression]) -> nodes.AbstractExpression:
    if len(factors) == 0:
        return nodes.Integer(1)
    return reduce(mul, (_power(x, n) for x, n in factors.items()))


def _collect(node: nodes.Sum) -> nodes.AbstractExpression:
    """Collect scalar products without distributing over sums or permuting argument slots."""
    if node.value_shape != () or node.argument_spaces != ():
        return node
    a, b = node.first, node.second
    if isinstance(a, nodes.Integer | nodes.Float) and isinstance(b, nodes.Integer | nodes.Float):
        return _exact_float(Fraction(a.value) + Fraction(b.value), node)
    if a == b:
        return nodes.Float(2.0) * a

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

    frequency = Counter(
        x for _, fs in products for x in fs if not isinstance(x, nodes.Float | nodes.Integer)
    )
    x = max(frequency, key=frequency.__getitem__, default=None)
    if x is None or frequency[x] < 2:
        return node
    group = [fs for _, fs in products if x in fs]
    common = reduce(lambda left, right: left & right, group)
    # Leave numerical coefficients in the sum so they can be added exactly.
    common = Counter({f: n for f, n in common.items() if f in frequency})
    coefficient = reduce(add, (_product(fs - common) for fs in group))
    # Keep unrelated terms in place, including the first use of input fields.
    first = next(k for k, (_, fs) in enumerate(products) if x in fs)
    result = [term for term, fs in products if x not in fs]
    result.insert(first, coefficient * _product(common))
    return reduce(add, result)


def _extract_scale(node: nodes.IndexSum) -> nodes.AbstractExpression:
    """Hoist a scalar independent of the bound indices of a nonempty sum."""
    body = node.expression
    if not isinstance(body, nodes.Product) or not _nonempty(node):
        return node
    for scale, value in ((body.first, body.second), (body.second, body.first)):
        if (
            scale.value_shape == ()
            and scale.argument_spaces == ()
            and set(node.indices).isdisjoint(dict(scale.free_indices))
        ):
            return scale * index_sum(value, node.indices)
    return node


def _optimise(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    match node:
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
        case nodes.Product(x, nodes.Absolute() as m) | nodes.Product(nodes.Absolute() as m, x):
            numerator, scale = factor_measure(x, m)
            return numerator * scale if scale is not None else _simplify(node)
        case nodes.IndexSum() if not _zero(node.expression):
            factors = resolve_requests(_factors)(node.expression)
        case _:
            return _simplify(node)

    result = _contract_symmetric(node, factors)
    if result is not node:
        return result
    result = _contract_identity(node, factors)
    if result is node:
        result = _contract_constants(node, factors)
    return _extract_scale(node) if result is node else result


def expand_pseudoinverses(expression: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Express full-column-rank pseudoinverses using square Gram matrices.

    This is optional because forming the Gram matrix squares the condition
    number. Numerical backends can instead solve the least-squares problem.
    """

    def expand(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
        match node:
            case nodes.Inverse(x) if x.value_shape[0] != x.value_shape[1]:
                xt = transpose(x)
                return inverse(xt @ x) @ xt
            case _:
                return node

    return rewrite(expression, expand)


def reduce_tensors(expression: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Remove redundant tensor construction and indexing.

    Select entries, substitute component indices and recover tensors from
    their ordered components. Scalar arithmetic stays as written.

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
    return rewrite(expression, _reduce_tensors)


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
    return rewrite(expression, _simplify)


def optimise(expression: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Simplify an expression and reduce repeated arithmetic.

    Factor common terms, exploit symmetry and evaluate small constant
    tensor sums. Like ``simplify``, assume finite, defined operands and
    nonzero divisors. Reordering operations can change rounding.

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
    return rewrite(expression, _optimise)


def lower_optimised(f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Expand an expression into checked core operations with algebraic optimisation.

    Optimise after differentiation and again after expansion to the reference
    cell. This assumes finite, defined operands and nonzero divisors and can
    change rounding. Use ``uflx.passes.lower`` to preserve explicit arithmetic.

    **Simple** — Differentiate a square in the unit direction.

    >>> from uflx.arithmetic import num
    >>> from uflx.calculus import directional_derivative
    >>> from uflx.forms import function
    >>> from uflx.geometry import euclidean_space
    >>> from uflx.optimisation import lower_optimised
    >>> x = function(euclidean_space(), "x")
    >>> lower_optimised(directional_derivative(x * x, x, num(1))) == num(2.0) * x
    True

    **Advanced** — Differentiate a quadratic energy twice to get a dot product.

    >>> from uflx.arithmetic import num
    >>> from uflx.calculus import directional_derivative
    >>> from uflx.forms import function
    >>> from uflx.geometry import euclidean_space
    >>> from uflx.optimisation import lower_optimised
    >>> from uflx.tensors import index, index_sum
    >>> V = euclidean_space((3,))
    >>> u, v, h = (function(V, name) for name in "uvh")
    >>> i = index("i")
    >>> energy = num(0.5) * index_sum(u[i] * u[i], (i,))
    >>> residual = directional_derivative(energy, u, v)
    >>> tangent = directional_derivative(residual, u, h)
    >>> lower_optimised(tangent) == index_sum(v[i] * h[i], (i,))
    True
    """
    from ..passes.derivatives import apply_derivatives
    from ..passes.lowering import checked_core, expand_to_core

    physical = optimise(apply_derivatives(f))
    return checked_core(optimise(expand_to_core(physical)))

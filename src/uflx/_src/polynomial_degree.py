# SPDX-License-Identifier: MIT
"""Polynomial degree bounds on a Cartesian domain."""

from collections.abc import Generator, Iterable, Mapping
from math import inf

from . import nodes
from .algorithms.scheduler import resolve
from .binding.substitution import value_substitution
from .calculus import coordinate
from .linearity import linear_operands, structural_zero
from .nodes.domains import ambient_dimension, factor_coordinate_range
from .passes.applications import expand_applications

_Degrees = tuple[int | float, ...]


def _validate(n: int | tuple[int, ...], dimension: int) -> None:
    if type(n) is int and n >= 0:
        return

    if isinstance(n, tuple) and len(n) == dimension and all(type(k) is int and k >= 0 for k in n):
        return

    raise ValueError("Expected a nonnegative P degree or one Q bound per axis")


def _degrees(total: int | float, axes: Iterable[int | float]) -> _Degrees:
    bounds = tuple(axes)
    if total < 0 or any(n < 0 for n in bounds):
        return (-inf,) * (len(bounds) + 1)

    return (min(total, sum(bounds)), *(min(total, n) for n in bounds))


def _sum(items: Iterable[_Degrees]) -> _Degrees:
    return tuple(map(max, zip(*items, strict=True)))


def _product(a: _Degrees, b: _Degrees) -> _Degrees:
    if a[0] == -inf or b[0] == -inf:
        return (-inf,) * len(a)

    return tuple(x + y for x, y in zip(a, b, strict=True))


def _power(p: _Degrees, k: int) -> _Degrees:
    if k == 0:
        return (0,) * len(p)

    return tuple(k * n for n in p)


def _nonlinear(p: _Degrees) -> _Degrees:
    """Only directions in which the input is constant remain bounded."""
    return tuple(inf if n > 0 else 0 for n in p)


def _derivative(p: _Degrees, axis: int | None) -> _Degrees:
    return _degrees(p[0] - 1, (n - (j == axis) for j, n in enumerate(p[1:])))


def _integral(e: nodes.Integral, p: _Degrees) -> _Degrees:
    """Integration removes the axes of the integrated factor."""
    if e.domain is None:
        return (-inf,) if p[0] == -inf else (0,)

    source = e.expression.domain
    assert source is not None
    removed = factor_coordinate_range(source, e.integration_domain)
    return _degrees(p[0], (n for j, n in enumerate(p[1:]) if j not in removed))


def _composition(n: int | tuple[int, ...], components: list[_Degrees]) -> _Degrees:
    # A polynomial can have a constant term even at the zero point.
    _validate(n, len(components))
    constant = (0,) * len(components[0])
    if isinstance(n, int):
        return _power(_sum([constant, *components]), n)

    result = constant
    for k, p in zip(n, components, strict=True):
        result = _product(result, _power(_sum((constant, p)), k))

    return result


def degree(
    expression: nodes.AbstractExpression,
    bounds: Mapping[nodes.Variable, int | tuple[int, ...]],
) -> _Degrees:
    """Bound the total and directional polynomial degrees of a Cartesian expression.

    The result is a tuple of the total degree followed by one degree per
    ambient coordinate axis of the expression domain. Domainless values
    have only a total degree.
    For each field, supply a total degree (P) or a tuple of independent
    per-axis degrees (Q). For a composed field these describe its own
    coordinates before composition.

    Positive infinity means no finite bound is known in that direction.
    Negative infinity denotes a known zero. Bounds can overestimate the
    degree after cancellation. Assume defined expressions and coordinate-
    independent index ranges. Integration removes the integrated axes.
    To estimate quadrature order, analyse the integrand before integration.

    **Simple** — The monomial x²y has total degree three.

    >>> from uflx import analysis, calculus, spaces
    >>> x = calculus.coordinate(spaces.euclidean_space(2))
    >>> analysis.degree(x[0] * x[0] * x[1], {})
    (3, 2, 1)

    **Advanced** — Compare cubic P and Q fields in a Poisson integrand.

    >>> from uflx import analysis, calculus, domains, forms, spaces
    >>> D = domains.domain("D", 2, spaces.euclidean_space(2))
    >>> V = spaces.function_space("V", D, spaces.euclidean_space())
    >>> u, v = (forms.variable(name, V) for name in "uv")
    >>> energy = calculus.gradient(u) @ calculus.gradient(v)
    >>> analysis.degree(energy, {u: 3, v: 3})
    (4, 4, 4)
    >>> analysis.degree(energy, {u: (3, 3), v: (3, 3)})
    (10, 6, 6)
    """
    done: dict[nodes.AbstractExpression, _Degrees] = {}

    def visit(e: nodes.AbstractExpression) -> Generator[nodes.AbstractExpression, None, _Degrees]:
        domain = e.domain
        dimension = 0 if domain is None else ambient_dimension(domain)
        constant = (0,) * (dimension + 1)
        unknown = (inf,) * len(constant)
        if structural_zero(e):
            return (-inf,) * len(constant)

        def operand(x: nodes.AbstractExpression) -> _Degrees:
            if x.domain is None:
                return done[x] * len(constant)

            return done[x] if x.domain == domain else unknown

        match e:
            case nodes.Integer() | nodes.Float() | nodes.Complex():
                return constant
            case nodes.Variable():
                if e in bounds:
                    n = bounds[e]
                    _validate(n, dimension)
                    return (n,) * len(constant) if isinstance(n, int) else (sum(n), *n)

                return constant if domain is None and e.argument_spaces == () else unknown
            case nodes.Integral(x):
                yield x
                return _integral(e, done[x])
            case nodes.Application(
                nodes.Variable() as field, point=nodes.AbstractExpression() as point
            ) if field in bounds:
                match point.value_shape:
                    case (int(size),) if size > 0:
                        components = [point[i] for i in range(size)]
                    case ():
                        components = [point]
                    case _:
                        return unknown

                yield from components
                return _composition(bounds[field], [operand(x) for x in components])
            case nodes.Restriction(is_identity=True):
                return (1,) * len(constant)
            case nodes.Restriction(op):
                body, (point,) = op.opened
                assert isinstance(point, nodes.Variable)

                try:
                    field_body = value_substitution({point: coordinate(e.domain)})(body)
                except ValueError:
                    return unknown

                yield field_body
                return operand(field_body)
            case nodes.Indexed(x, indices):
                if any(isinstance(i, nodes.AbstractExpression) for i in indices):
                    return unknown

                match x, indices:
                    case nodes.Gradient(f), (*_, axis) if (
                        len(x.value_shape) == len(f.value_shape) + 1
                    ):
                        yield f
                        return _derivative(operand(f), axis if isinstance(axis, int) else None)
                    case nodes.Restriction(is_identity=True), (int(i),):
                        return (1, *(int(i == j) for j in range(dimension)))
                    case nodes.Tensor(entries), (int(i),):
                        x = entries[i]

                yield x
                return operand(x)
            case nodes.Gradient(x) | nodes.Divergence(x) | nodes.Curl(x):
                yield x
                return _derivative(operand(x), None)
            case nodes.Power(x, nodes.Integer(k)) if k >= 0:
                yield x
                return _power(operand(x), k)
            case nodes.Determinant(A) if not isinstance(A, nodes.Tensor):
                size = A.value_shape[0]
                if not isinstance(size, int):
                    return unknown

                yield A
                return _power(operand(A), size)
            case nodes.Division(_, y) if structural_zero(y):
                return unknown
            case (
                nodes.Sum()
                | nodes.Product()
                | nodes.Tensor()
                | nodes.ComponentTensor()
                | nodes.IndexSum()
                | nodes.Determinant()
                | nodes.Conjugate()
                | nodes.RealPart()
                | nodes.ImaginaryPart()
                | nodes.Division()
                | nodes.Power()
                | nodes.Absolute()
                | nodes.Logarithm()
                | nodes.SquareRoot()
            ):
                groups, fixed = linear_operands(e)
                if groups == () and fixed == ():
                    return unknown

                result = constant
                for group in groups:
                    yield from group
                    result = _product(result, _sum(operand(x) for x in group))

                yield from fixed
                for x in fixed:
                    result = _product(result, _nonlinear(operand(x)))

                return result
            case _:
                return unknown

    return resolve(expand_applications(expression), visit, done)

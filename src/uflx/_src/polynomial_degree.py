# SPDX-License-Identifier: MIT
"""Polynomial degree bounds on a Cartesian domain."""

from collections.abc import Generator, Iterable, Mapping
from math import inf

from . import nodes
from .algorithms.scheduler import resolve
from .linearity import linear_operands, structural_zero
from .nodes.domains import ambient_dimension
from .passes.applications import expand_applications

_Degrees = tuple[int | float, ...]


def _validate(n: int | tuple[int, ...], dimension: int) -> None:
    if type(n) is int and n >= 0:
        return

    if isinstance(n, tuple) and len(n) == dimension and all(type(k) is int and k >= 0 for k in n):
        return

    raise ValueError("Expected a nonnegative P degree or one Q bound per axis")


def _maximum(items: Iterable[_Degrees | None]) -> _Degrees | None:
    known = []
    for item in items:
        if item is None:
            return None

        known.append(item)

    if len(known) == 0:
        return None

    return tuple(map(max, zip(*known, strict=True)))


def _derivative(p: _Degrees | None, axis: int | None) -> _Degrees | None:
    if p is None:
        return None

    # A symbolic component can differentiate along any axis.
    total = p[0] - 1
    axes = tuple(min(total, n - (j == axis)) for j, n in enumerate(p[1:]))
    if min(axes) < 0:
        return (-inf,) * len(p)

    return (min(total, sum(axes)), *axes)


def _composition(n: int | tuple[int, ...], components: list[_Degrees]) -> _Degrees:
    # A total degree can all fall on the highest-degree component. A tensor
    # product can use each component up to its own bound.
    _validate(n, len(components))
    axes = range(len(components[0]))
    if isinstance(n, int):
        return tuple(n * max(0, max(p[i] for p in components)) for i in axes)

    return tuple(sum(k * max(0, p[i]) for k, p in zip(n, components, strict=True)) for i in axes)


def degree(
    expression: nodes.AbstractExpression,
    bounds: Mapping[nodes.Variable, int | tuple[int, ...]],
) -> _Degrees | None:
    """Bound the total and directional polynomial degrees of a Cartesian integrand.

    The result is a tuple of the total degree followed by one degree per
    ambient coordinate axis of the expression domain. Domainless values
    have only a total degree.
    For each field, supply a total degree (P) or a tuple of independent
    per-axis degrees (Q). For a composed field these describe its own
    coordinates before composition.

    Return ``None`` when no bound can be established. A tuple of negative
    infinities denotes a known zero. Bounds can overestimate the degree
    after cancellations. Assume defined expressions and coordinate-independent
    index ranges. Pass the integrand of an integral, before integration.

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
    dimension = 0 if expression.domain is None else ambient_dimension(expression.domain)

    constant = (0,) * (dimension + 1)
    zero = (-inf,) * (dimension + 1)
    done: dict[nodes.AbstractExpression, _Degrees | None] = {}

    def visit(
        e: nodes.AbstractExpression,
    ) -> Generator[nodes.AbstractExpression, None, _Degrees | None]:
        if structural_zero(e):
            return zero

        match e:
            case nodes.Integer() | nodes.Float() | nodes.Complex():
                return constant
            case nodes.Variable():
                if e in bounds:
                    n = bounds[e]
                    _validate(n, dimension)
                    return (n,) * (dimension + 1) if isinstance(n, int) else (sum(n), *n)

                return constant if e.domain is None and e.argument_spaces == () else None
            case nodes.Absolute(x):
                yield x
                return done[x] if done[x] in (zero, constant) else None
            case nodes.Application(
                nodes.Variable() as field, point=nodes.AbstractExpression() as point
            ) if field in bounds:
                if len(point.value_shape) != 1 or not isinstance(point.value_shape[0], int):
                    return None

                components = []
                for i in range(point.value_shape[0]):
                    component = point[i]
                    yield component
                    p = done[component]
                    if p is None:
                        return None

                    components.append(p)

                return _composition(bounds[field], components) if len(components) > 0 else None
            case nodes.Restriction(is_identity=True):
                return (1,) * (dimension + 1)
            case nodes.Indexed(x, indices):
                if any(isinstance(i, nodes.AbstractExpression) for i in indices):
                    return None

                if isinstance(x, nodes.Gradient):
                    yield x.expression
                    axis = indices[-1]
                    return _derivative(done[x.expression], axis if isinstance(axis, int) else None)

                if (
                    isinstance(x, nodes.Restriction)
                    and x.is_identity
                    and isinstance(indices[0], int)
                ):
                    return (1, *(int(indices[0] == j) for j in range(dimension)))

                if (
                    isinstance(x, nodes.Tensor)
                    and len(indices) == 1
                    and isinstance(indices[0], int)
                ):
                    x = x.entries[indices[0]]

                yield x
                return done[x]
            case nodes.Gradient(x) | nodes.Divergence(x) | nodes.Curl(x):
                yield x
                return _derivative(done[x], None)
            case nodes.Division(x, y):
                yield y
                if done[y] != constant:
                    return None

                yield x
                return done[x]
            case nodes.Power(x, nodes.Integer(k)) if k >= 0:
                if k == 0:
                    return constant

                yield x
                p = done[x]
                return None if p is None else tuple(k * n for n in p)
            case nodes.Determinant(A) if not isinstance(A, nodes.Tensor):
                size = A.value_shape[0]
                if not isinstance(size, int):
                    return None

                if size == 0:
                    return constant

                yield A
                p = done[A]
                return None if p is None else tuple(size * n for n in p)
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
            ):
                # Take maxima within linear groups and add across independent slots.
                groups, _ = linear_operands(e)
                result: _Degrees | None = constant
                for group in groups:
                    yield from group
                    p = _maximum(done[x] for x in group)
                    if p == zero:
                        return zero

                    if p is None or result is None:
                        result = None
                    else:
                        result = tuple(a + b for a, b in zip(result, p, strict=True))

                return result if groups != () else None
            case _:
                return None

    return resolve(expand_applications(expression), visit, done)

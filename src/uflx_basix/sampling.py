# SPDX-License-Identifier: MIT
"""Sample reference fields on quadrature grids while preserving operator arguments."""

from collections.abc import Callable, Iterator, Mapping

import numpy as np
from basix.finite_element import FiniteElement
from numpy.typing import NDArray

from uflx import algorithms, calculus, nodes, passes, tensors
from uflx._src.extension import (
    allowed_in_core_normal_form,
    explicit_operator,
    is_statically_empty_sum,
    map_values,
)
from uflx.arithmetic import zero
from uflx.binding import free_variables, open_scope, value_substitution
from uflx.forms import operator, variable
from uflx.optimisation import group_reductions, optimise
from uflx.spaces import euclidean_space
from uflx_extensions import literals

from ._sampling import ProductEvaluation, TableSource, factor_tables, sample_products, sample_sum
from .bindings import Tables, _cell_arguments
from .cells import BasixCell
from .discretisation import (
    _arrays,
    _check_coefficients,
    _coefficient,
    _has_coefficients,
    _lower_form,
    _point_map,
    discretise,
)
from .spaces import cell_fields


def _point_maps(body: nodes.AbstractExpression) -> Iterator[nodes.DomainMap]:
    for node in algorithms.walk(body):
        if not isinstance(node, nodes.PullBack) or (mapping := _point_map(node)) is None:
            continue

        # Check the integrand, excluding the sampling maps of nested measures.
        if any(
            not allowed_in_core_normal_form(e) and _point_map(e) is None
            for e in algorithms.walk(node.expression)
        ):
            raise ValueError("Expected a reference integrand in core normal form")

        yield mapping


def _cellwise_terms(e: nodes.AbstractExpression) -> tuple[nodes.AbstractExpression, ...]:
    """Expose additive integrands under common factors such as the cell measure."""
    match e:
        case nodes.Sum(left, right):
            return (*_cellwise_terms(left), *_cellwise_terms(right))
        case nodes.Product(left, right):
            terms = _cellwise_terms(left)
            if len(terms) > 1:
                return tuple(t * right for t in terms)

            return tuple(left * t for t in _cellwise_terms(right))
        case _:
            return (e,)


def _orientations(
    a: nodes.Operator,
    factorise: bool,
    coefficients: Mapping[nodes.Variable, nodes.AbstractExpression] | None,
) -> tuple[nodes.AbstractExpression, ...]:
    """The sign of a regular square map's Jacobian is constant on the cell."""
    denominators = {
        e.denominator
        for e in algorithms.walk(a.opened.body)
        if isinstance(e, nodes.Division) and isinstance(e.denominator, nodes.Determinant)
    }
    if not bool(denominators):
        return ()

    domains = dict.fromkeys(
        f.domain
        for f in (*a.bound(), *a.free_variables)
        if isinstance(f.domain, nodes.ParametrisedDomain)
    )
    signs = []

    for domain in domains:
        x = domain.expression
        if not isinstance(x.domain, BasixCell) or x.value_shape != (x.domain.dimension,):
            continue

        det = tensors.determinant(calculus.gradient(x, x.domain))
        if det in denominators:
            sign = operator(abs(det) / det)
            local = discretise(sign, factorise=factorise, coefficients=coefficients)
            signs.append(local.opened.body)

    return tuple(signs)


def _table_binder(
    tables: dict[nodes.Variable, literals.ArrayLiteral],
    reserved: set[nodes.Variable],
) -> Callable[[NDArray[np.float64], str], nodes.Variable]:
    """Name tables in first-use order without capturing user inputs."""

    def bind(data: NDArray[np.float64], name: str) -> nodes.Variable:
        space = euclidean_space(*data.shape)
        i = len(tables)
        t = variable(space, f"{name}{i}" if i > 0 or name == "basis" else name)
        while t in reserved or t in tables:
            i += 1
            t = variable(space, f"{name}{i}")

        tables[t] = literals.array(data)
        return t

    return bind


def sample(
    a: nodes.Operator | nodes.Application,
    bases: Mapping[nodes.Variable, FiniteElement] | None = None,
    *,
    factorise: bool = False,
    coefficients: Mapping[nodes.Variable, nodes.AbstractExpression] | None = None,
    cellwise: tuple[nodes.AbstractExpression, ...] | None = None,
    transform: ProductEvaluation | None = None,
) -> tuple[nodes.Operator, Tables]:
    """Evaluate reference fields at the points of a quadrature form.

    The result retains the original argument groups with fields replaced
    by coefficient arrays. Use optimisation.extract_blocks for individual
    tensor blocks. Each grid shares its tables across all arguments.

    A binding bases={B: element} supplies a free reference field B and its
    derivatives from the element's tables. B has one leading DOF axis,
    followed by the element value shape. Other fields retain their usual
    coefficient arrays, even when they belong to the same function space.

    Supply a quadrature functional with ``apply`` or use ``apply_quadrature``
    on reference integrals. Sampling also accepts nonlinear forms. Only
    block extraction requires multilinearity in the remaining arguments.

    Free fields become ``dofs(field, factorise=factorise)`` unless overridden
    by ``coefficients``. For product bases, ``transform`` can represent a
    separable evaluation with fixed factor matrices. By default, evaluate
    regular square maps' orientation once per cell. Supply ``cellwise`` to
    choose the invariants explicitly.

    tables.sources maps each table to its basis request or weights.
    Apply ``value_substitution(tables)`` to fix weights and basis tables,
    or bind their keys as inputs and supply each literal's ``values`` at runtime.
    """
    a = explicit_operator(a)
    if bool(a.free_indices) or a.scalar_type != "real":
        raise ValueError("Expected a real form with no free indices")

    if bases is None:
        bases = {}

    for field, element in bases.items():
        if field not in a.free_variables:
            raise ValueError("Expected a free basis field")

        if coefficients is not None and field in coefficients:
            raise ValueError("A basis field cannot also have coefficient data")

        if not isinstance(field.domain, BasixCell) or field.domain.cell_type != element.cell_type:
            raise ValueError("Basis and element must share a reference cell")

        if field.scalar_type != "real" or field.value_shape != (element.dim, *element.value_shape):
            raise ValueError("Expected a real basis with a leading DOF axis")

    _check_coefficients(a, factorise, coefficients)
    body, arguments = open_scope(a)
    body = passes.expand_applications(body)
    arrays = _arrays(_cell_arguments(arguments, cell_fields), factorise)
    if isinstance(body, nodes.Zero):
        return operator(body, *arrays), Tables({}, {})

    terms = group_reductions(body)
    has_fields = any(f.domain is not None for f in (*a.bound(), *a.free_variables))
    if any(is_statically_empty_sum(term) for term in terms):
        raise ValueError("Expected nonempty quadrature arrays")

    if cellwise is None:
        cellwise = _orientations(a, factorise, coefficients) if has_fields else ()

    reserved = set(free_variables(body))
    if coefficients is not None:
        for data in coefficients.values():
            reserved.update(free_variables(data))

    tables: dict[nodes.Variable, literals.ArrayLiteral] = {}
    sources: dict[nodes.Variable, TableSource] = {}
    bind = _table_binder(tables, reserved)
    inputs: dict[nodes.Variable, nodes.AbstractExpression] = {}
    if factorise and transform is not None:
        inputs = {
            field: _coefficient(field, factorise, coefficients)
            for field in a.free_variables
            if field not in bases and _has_coefficients(field)
        }

    result = None
    for term in terms:
        factor = None
        if has_fields:
            points = set(_point_maps(term))
            if bool(inputs) and transform is not None and len(points) == 1:
                (point,) = points
                factor = factor_tables(term, bases)
                term = sample_products(term, point, inputs, transform, factor)

            term = _lower_form(term, factorise, coefficients, sampled=True, bases=bases)
            assert isinstance(term, nodes.IndexSum)

        sampled, constants = sample_sum(term, cellwise, factor, bind, sources, bases)
        if constants:
            fix = value_substitution(constants)
            first, *rest = _cellwise_terms(sampled)
            sampled = fix(optimise(first))
            for part in rest:
                sampled = sampled + fix(optimise(part))

        value = map_values(term, lambda _: sampled)
        result = value if result is None else result + value

    if result is None:
        result = zero(body.value_shape, (), (), body.scalar_type)

    return operator(result, *arrays), Tables(tables, sources)

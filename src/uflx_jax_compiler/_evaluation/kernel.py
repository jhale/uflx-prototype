# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Bind declared inputs and build ordinary JAX evaluation kernels."""

from functools import partial
from operator import index

import jax
import jax.numpy as jnp
import numpy as np

from uflx.algorithms import expression_operands, is_statically_empty_sum, memoized, operands
from uflx.nodes import (
    Absolute,
    AbstractDomain,
    AbstractExpression,
    AbstractExtent,
    AbstractTopology,
    Determinant,
    Division,
    Gradient,
    Integral,
    Inverse,
    Mesh,
)
from uflx_extensions.runtime_arrays import RuntimeArray

from .context import ReferenceEvaluator, Sample
from .finite_elements.fields import local_basis
from .finite_elements.tables import BasisTable, basis_tables, fixed_basis_tables
from .semantics import evaluate
from .tensors import require_backend_dtype


def _tabulate_slot(action, position, dim, basis):
    def tabulated(*values):
        def entry(i):
            return action(*values[:position], basis(i), *values[position:])

        return jax.vmap(entry)(jnp.arange(dim))

    return tabulated


def _check_array_dtype(array, value):
    dtype = getattr(value, "dtype", None)
    if (
        not isinstance(dtype, np.dtype)
        or dtype != array.dtype
        or getattr(value, "weak_type", False)
    ):
        raise TypeError(f"input {array.label!r} requires dtype {array.dtype}, got {dtype}")
    require_backend_dtype(array.dtype, array.label)


def check_inputs(expression, inputs):
    """Validate the declared inputs before selecting or building a kernel."""
    keys = set(inputs)
    if len(keys) != len(inputs):
        raise ValueError("each input must be declared once")
    declared_tables = {key for key in keys if isinstance(key, BasisTable)}
    tabulated = {table.point_source for table in declared_tables}

    @memoized
    def visit(walk, node):
        if isinstance(node, AbstractExpression) and node.dtype is not None:
            require_backend_dtype(node.dtype, getattr(node, "label", type(node).__name__))
        if is_statically_empty_sum(node):
            return
        if (
            isinstance(node, Integral)
            and node not in keys
            and (node.integration_domain.dimension or node in tabulated)
        ):
            domain = node.integration_domain
            cells = domain.topology.cell_types if isinstance(domain, Mesh) else (domain,)
            if any((node, cell) not in keys for cell in cells):
                raise ValueError("supply an explicit quadrature rule for each integral", node)
        # Derived index labels can name the integral that quadrature already expanded.
        fields = [name for name in node.argument_names if name not in node.labels]
        for child in operands(node, fields):
            walk(child)

    visit(expression)
    if declared_tables and not declared_tables.issubset(basis_tables(expression)):
        raise ValueError("basis table is not requested by this expression")


def _shared_jacobians(expression):
    # Find the pair before reference-tensor specialization separates the cell factors.
    densities, inverse_factors = set(), set()
    pending, seen = [expression], set()
    while pending:
        node = pending.pop()
        if node in seen or is_statically_empty_sum(node):
            continue
        seen.add(node)
        pending.extend(expression_operands(node))
        match node:
            case Absolute(Determinant(Gradient() as J)) if (
                J.value_shape in ((2, 2), (3, 3)) and J.scalar_type == "real"
            ):
                densities.add(J)
            case Inverse(J) | Division(_, Determinant(J)):
                inverse_factors.add(J)
    return frozenset(densities & inverse_factors)


def ordinary_kernel_builder(expression, inputs):
    """Validate the form and preserve shared geometry when building its kernels."""
    check_inputs(expression, inputs)
    return partial(build_kernel, shared_jacobians=_shared_jacobians(expression))


def build_kernel(
    expression, inputs, *, reference: ReferenceEvaluator | None = None, shared_jacobians=frozenset()
):
    """Build the evaluator for an expression with validated inputs."""
    # Runtime extents are structural types. Bind them from array shapes while
    # tracing, so array lengths do not become additional scalar JIT arguments.
    array_inputs = [
        (position, key)
        for position, key in enumerate(inputs)
        if isinstance(key, RuntimeArray)
        or (
            isinstance(key, AbstractExpression)
            and key.domain is None
            and any(isinstance(extent, AbstractExtent) for extent in key.value_shape)
            and not key.argument_spaces
            and not key.free_indices
            and not isinstance(key, Integral)
        )
    ]

    constants = {} if reference is not None else fixed_basis_tables(expression, inputs)

    runtime_table_elements = frozenset(
        key._element_data for key in inputs if isinstance(key, BasisTable)
    )

    def action(*values):
        environment = constants.copy()
        points = {}
        for key, value in zip(inputs, values[: len(inputs)], strict=True):
            if isinstance(key, (AbstractDomain, AbstractTopology)):
                points[key] = jnp.asarray(value, dtype=float)
            else:
                environment[key] = value
        inferred = {}
        for position, key in array_inputs:
            data = values[position]
            if isinstance(key, RuntimeArray):
                _check_array_dtype(key, data)
                shape = data.shape
            elif callable(data) or isinstance(data, (AbstractExpression, dict)):
                continue
            else:
                shape = jnp.asarray(data).shape
            if len(shape) != len(key.value_shape) or any(
                isinstance(extent, int) and extent != length
                for extent, length in zip(key.value_shape, shape)
            ):
                raise ValueError(f"expected array shape {key.value_shape}, got {shape}")
            for extent, length in zip(key.value_shape, shape, strict=True):
                if isinstance(extent, AbstractExtent):
                    expected = inferred.setdefault(extent, length)
                    if length != expected:
                        raise ValueError(
                            f"inconsistent array extent: expected {expected}, got {length}"
                        )
        for extent, length in inferred.items():
            if extent in environment and index(environment[extent]) != length:
                raise ValueError(
                    f"inconsistent array extent: expected {length}, got {environment[extent]}"
                )
            environment[extent] = length
        sample = Sample(
            points,
            {},
            reference=reference,
            shared_jacobians=shared_jacobians,
            runtime_table_elements=runtime_table_elements,
        )
        return jnp.asarray(evaluate(expression, environment, sample, values[len(inputs) :]))

    arity = len(inputs) + len(expression.argument_spaces)
    # Wrap the last slot first so the first declared basis is the outermost axis.
    for i, space in reversed(tuple(enumerate(expression.argument_spaces))):
        basis = local_basis(space)
        if basis is not None:
            action = _tabulate_slot(action, len(inputs) + i, *basis)
            arity -= 1

    def kernel(*values):
        if len(values) != arity:
            raise TypeError(f"expected {arity} positional values, got {len(values)}")
        return action(*values)

    return kernel

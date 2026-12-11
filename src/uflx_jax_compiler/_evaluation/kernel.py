# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Bind declared inputs and build ordinary JAX evaluation kernels."""

from math import prod
from operator import index

import jax.numpy as jnp
import numpy as np

from uflx._src.algorithms.traversal import walk
from uflx._src.nodes.domains import dimension
from uflx.algorithms import is_statically_empty_sum, operands_without_labels
from uflx.nodes import (
    AbstractDomain,
    AbstractExpression,
    AbstractExtent,
    AbstractTopology,
    Integral,
    Mesh,
)
from uflx_extensions.runtime_arrays import RuntimeArray

from . import product_domains
from .context import Sample
from .finite_elements.fields import local_basis
from .finite_elements.tables import BasisTable, fixed_basis_tables
from .semantics import evaluate
from .tensors import map_axes, require_backend_dtype


def _tabulate_slot(action, position, dims, basis):
    def tabulated(*values):
        def entry(*indices):
            return action(*values[:position], basis(*indices), *values[position:])

        # Iterate each independent basis axis, then pack the public DOF axis.
        table = map_axes(entry, dims)
        return table.reshape(prod(dims), *table.shape[len(dims) :])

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

    tabulated = {key.point_source for key in keys if isinstance(key, BasisTable)}

    def children(node):
        # Derived index labels can name the integral that quadrature already expanded.
        return () if is_statically_empty_sum(node) else operands_without_labels(node)

    for node in walk((expression,), children):
        if isinstance(node, AbstractExpression) and node.dtype is not None:
            require_backend_dtype(node.dtype, getattr(node, "label", type(node).__name__))
        if (
            isinstance(node, Integral)
            and node not in keys
            and (dimension(node.integration_domain) or node in tabulated)
        ):
            domain = node.integration_domain
            cells = domain.topology.cell_types if isinstance(domain, Mesh) else (domain,)
            if isinstance(domain, tuple):
                cells = map(product_domains.sources, product_domains.cell_choices(domain))
            if any((node, cell) not in keys for cell in cells):
                raise ValueError("supply an explicit quadrature rule for each integral", node)


def trace(expression: AbstractExpression, *inputs):
    """Return a JAX-traceable function for an expression or a lowered form.

    Matrix inverses and determinants carry their UFLx operation names into
    StableHLO so a backend can specialize them or use their JAX decompositions.
    """
    check_inputs(expression, inputs)

    # Runtime extents are structural types. Bind them from array shapes while
    # tracing, so array lengths do not become additional scalar JIT arguments.
    array_inputs = [
        key
        for key in inputs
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

    constants = fixed_basis_tables(expression, inputs)

    def action(*values):
        environment = constants.copy()
        points = {}
        product_points = {}
        for key, value in zip(inputs, values[: len(inputs)], strict=True):
            if isinstance(key, (AbstractDomain, AbstractTopology)):
                points[key] = jnp.asarray(value, dtype=float)
            elif isinstance(key, tuple) and product_domains.is_product_location(key):
                product_points[key] = product_domains.flat_point(
                    value, product_domains.sources(key)
                )
            else:
                environment[key] = value

        for key in array_inputs:
            data = environment[key]
            if isinstance(key, RuntimeArray):
                _check_array_dtype(key, data)
                shape = data.shape
            elif callable(data) or isinstance(data, (AbstractExpression, dict)):
                continue
            else:
                shape = jnp.asarray(data).shape

            if len(shape) != len(key.value_shape):
                raise ValueError(f"expected array shape {key.value_shape}, got {shape}")
            for extent, length in zip(key.value_shape, shape, strict=True):
                if isinstance(extent, int) and extent != length:
                    raise ValueError(f"expected array shape {key.value_shape}, got {shape}")
                if isinstance(extent, AbstractExtent):
                    expected = index(environment.get(extent, length))
                    if length != expected:
                        raise ValueError(
                            f"inconsistent array extent: expected {expected}, got {length}"
                        )
                    environment[extent] = length

        sample = Sample(points, {})

        def read(expr, *, at):
            return evaluate(expr, environment, at)

        for location, point in product_points.items():
            sample, _ = product_domains.sample_product(location, point, sample, read)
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

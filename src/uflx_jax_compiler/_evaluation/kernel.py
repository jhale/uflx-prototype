# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Bind declared inputs and build ordinary JAX evaluation kernels."""

from operator import index

import jax
import jax.numpy as jnp
import numpy as np

from uflx import nodes
from uflx._src.algorithms.traversal import walk_graph
from uflx._src.extension import is_coordinate_domain, is_statically_empty_sum
from uflx._src.nodes.structure import nodes_in
from uflx.geometry import intrinsic_dimension
from uflx_extensions.runtime_arrays import RuntimeArray

from . import product_domains
from .context import Sample
from .finite_elements.fields import local_basis
from .finite_elements.tables import BasisTable, fixed_basis_tables
from .semantics import evaluate
from .tensors import require_backend_dtype


def _tabulate_slot(action, position, size, basis):
    def tabulated(*values):
        def entry(dof):
            return action(*values[:position], basis(dof), *values[position:])

        return jax.vmap(entry)(jnp.arange(size, dtype=jnp.int32))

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

    # Binding changes an integral's operands. Reject a rule keyed by its old
    # value even when there is a default rule for the bound integral.
    sources = set()

    for key in keys:
        source = key[0] if isinstance(key, tuple) and len(key) == 2 else key
        if isinstance(source, nodes.Integral):
            sources.add(source)

    def children(node):
        # Derived index labels can name the integral that quadrature already expanded.
        return () if is_statically_empty_sum(node) else nodes_in(node, node.lexical_fields)

    for node in walk_graph((expression,), children):
        sources.discard(node)
        if isinstance(node, nodes.AbstractExpression) and node.dtype is not None:
            require_backend_dtype(node.dtype, getattr(node, "label", type(node).__name__))

        if (
            isinstance(node, nodes.Integral)
            and node not in keys
            and (intrinsic_dimension(node.integration_domain) or node in tabulated)
        ):
            domain = node.integration_domain
            cells = domain.topology.cell_types if isinstance(domain, nodes.DomainMap) else (domain,)

            if isinstance(domain, tuple):
                cells = map(product_domains.sources, product_domains.cell_choices(domain))

            if any((node, cell) not in keys for cell in cells):
                raise ValueError("supply an explicit quadrature rule for each integral", node)

    if sources:
        raise ValueError("use quadrature keys from the bound expression", sources.pop())


def trace(expression: nodes.AbstractExpression, *inputs):
    """Return a JAX-traceable function for an expression or a lowered form.

    Take integral keys from the expression being traced. For a single integral
    bound by a form f, pass trace(f, f.opened.body) to supply a runtime rule.
    """
    check_inputs(expression, inputs)

    # Runtime extents are structural types. Bind them from array shapes while
    # tracing, so array lengths do not become additional scalar JIT arguments.
    array_inputs = [
        key
        for key in inputs
        if isinstance(key, RuntimeArray)
        or (
            isinstance(key, nodes.AbstractExpression)
            and key.domain is None
            and any(isinstance(extent, nodes.AbstractExtent) for extent in key.value_shape)
            and not key.argument_spaces
            and not key.free_indices
            and not isinstance(key, nodes.Integral)
        )
    ]

    constants = fixed_basis_tables(expression, inputs)

    def action(*values):
        environment = constants.copy()
        points = {}
        product_points = {}

        for key, value in zip(inputs, values[: len(inputs)], strict=True):
            if isinstance(key, (nodes.DomainMap, nodes.AbstractTopology)) or is_coordinate_domain(
                key
            ):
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
            elif callable(data) or isinstance(data, (nodes.AbstractExpression, dict)):
                continue
            else:
                shape = jnp.asarray(data).shape

            if len(shape) != len(key.value_shape):
                raise ValueError(f"expected array shape {key.value_shape}, got {shape}")

            for extent, length in zip(key.value_shape, shape, strict=True):
                if isinstance(extent, int) and extent != length:
                    raise ValueError(f"expected array shape {key.value_shape}, got {shape}")

                if isinstance(extent, nodes.AbstractExtent):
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

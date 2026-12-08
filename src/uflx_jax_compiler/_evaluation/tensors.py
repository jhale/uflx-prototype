# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Tensor operations, runtime extents and index assignments."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.xla_metadata import set_xla_metadata

from uflx._src.nodes.structure import dtype_operands
from uflx._src.rules.structural import expand_application
from uflx.algorithms import resolve
from uflx.nodes import (
    AbstractExpression,
    AbstractExtent,
    Apply,
    ComponentTensor,
    Division,
    Gradient,
    Index,
    Indexed,
    IndexSum,
    Integer,
    Product,
    Sum,
)
from uflx_extensions.quadrature import weighted_quadrature_sample

from . import components
from .context import lookup
from .finite_elements.fields import has_vector_basis


def size(extent, bindings):
    return lookup(bindings, extent) if isinstance(extent, AbstractExtent) else extent


def axes(node, bindings):
    """Leading axes in the numerical array. An explicitly selected index has no axis."""
    return tuple(i for i, _ in node.free_indices if i not in bindings)


def shape(node, bindings):
    free = (n for i, n in node.free_indices if i not in bindings)
    return tuple(size(n, bindings) for n in (*free, *node.value_shape))


def dtype(node):
    """Resolve the dtype even when an empty result has no numerical operands to inspect."""

    inferred = {}

    def infer(expr):
        if (declared := expr.dtype) is not None:
            require_backend_dtype(declared, type(expr).__name__)
            return declared
        if isinstance(expr, Integer):
            return int
        if isinstance(expr, Apply):
            # Use the operands that contribute to the output, including slot substitutions.
            expanded = expand_application(expr)
            source = expr.form if expanded is expr else expanded
            yield source
            return inferred[source]

        operands = dtype_operands(expr)
        yield from operands
        types = [inferred[x] for x in operands]
        if not any(isinstance(t, np.dtype) for t in types):
            if isinstance(expr, (Sum, Product)) and types == [int, int]:
                return int
            return {"boolean": bool, "complex": complex, "real": float}[expr.scalar_type]

        result = jnp.result_type(*types)
        if isinstance(expr, Division) and jnp.issubdtype(result, jnp.integer):
            scalar = jax.ShapeDtypeStruct((), result)
            return jax.eval_shape(jnp.divide, scalar, scalar).dtype
        if expr.scalar_type == "real" and jnp.issubdtype(result, jnp.complexfloating):
            return jnp.finfo(result).dtype
        return result

    return resolve(node, infer, inferred)


def require_backend_dtype(dtype, label):
    if jax.dtypes.canonicalize_dtype(dtype) != dtype:
        raise TypeError(f"{label} requires {dtype}, unavailable with the current JAX x64 setting")


def check_dtype(data, expected, node):
    """Check a numerical operand whose representation is only known at evaluation."""
    if expected is not None:
        actual = jnp.asarray(data).dtype
        if actual != expected:
            raise TypeError(f"{type(node).__name__} requires {expected}, got {actual}")


def align(data, source, target, padding=0):
    """Put free axes in target order and insert singleton axes for broadcasting."""
    if source == target and not padding:
        return data

    data = jnp.asarray(data)
    present = [source.index(i) for i in target if i in source]
    data = jnp.transpose(data, (*present, *range(len(source), data.ndim)))

    missing = tuple(k for k, i in enumerate(target) if i not in source)
    return jnp.expand_dims(data, (*missing, *range(len(target), len(target) + padding)))


def indexed(node, array, bindings, read):
    """Gather from value axes, broadcasting index tables over the free axes."""
    order = axes(node, bindings)
    source = axes(node.expression, bindings)
    if not source and node.indices == order:
        return array

    extents = dict(node.free_indices)

    def entry(i):
        if isinstance(i, AbstractExpression):
            return align(read(i), axes(i, bindings), order)
        if isinstance(i, Index):
            if i in bindings:
                return bindings[i]
            values = jnp.arange(size(extents[i], bindings))
            return align(values, (i,), order)
        return i

    key = tuple(map(entry, (*source, *node.indices)))
    return jnp.asarray(array)[key]


def _contraction_operand(expr, slots, labels, other_axes, bindings, read):
    # A component selector independent of the other operand commutes with the dot.
    if isinstance(expr, Indexed) and isinstance(grad := expr.expression, Gradient):
        component_axes = labels[: len(grad.expression.value_shape)]
        if (
            expr not in bindings
            and grad not in bindings
            and not grad.free_indices
            and expr.indices == labels
            and component_axes
            and set(component_axes).isdisjoint(other_axes)
        ):
            value = yield read(grad, slots, separate_components=True)
            if isinstance(value, tuple):
                selector, derivatives = value
                n = selector.mask.ndim
                return derivatives, labels[n:], (selector, labels[:n])
            return value, labels, None

    return (yield read(expr, slots)), labels, None


def bind_indices(node, bindings, read, arguments, *, separate_components=False):
    """A tensor binder reorders axes or sums them out of its scalar body."""
    body = node.expression
    bound = node.indices
    output = axes(node, bindings)
    order = axes(body, bindings)
    extents = dict(body.free_indices)
    if any(size(extents[i], bindings) == 0 for i in bound):
        return jnp.zeros(shape(node, bindings), dtype=dtype(node))

    sample = weighted_quadrature_sample(node, bindings)
    if sample is not None:
        data = jnp.asarray((yield read(sample)))
        data = align(data, axes(sample, bindings), order)
        axis = order.index(bound[0])
        if data.shape[axis] == 1:
            return jnp.squeeze(data, axis=axis)
        return jnp.sum(data, axis=axis, dtype=data.dtype)

    if (
        not output
        and isinstance(node, ComponentTensor)
        and separate_components
        and len(bound) == 2
        and isinstance(body, IndexSum)
    ):
        row = yield read(body, separate_components=True)
        if isinstance(row, components.SelectedRow):
            return components.SelectedRow(bound.index(order[row.axis]), row.component, row.values)
        return align(row, order, bound)

    if isinstance(node, IndexSum) and not output and has_vector_basis(bindings):
        selected = yield from components.contract_sum(node, bindings, read, arguments)
        if selected is not None:
            return selected

    if (
        not isinstance(node, ComponentTensor)
        and isinstance(body, Product)
        and body not in bindings
        and not body.value_shape
        and body.first.scalar_type == body.second.scalar_type == "real"
    ):
        left, right = body.first, body.second
        lhs, rhs = axes(left, bindings), axes(right, bindings)
        if all(i in lhs and i in rhs for i in bound):
            split = len(left.argument_spaces)
            a, a_axes, left_factor = yield from _contraction_operand(
                left, arguments[:split], lhs, rhs, bindings, read
            )
            b, rhs, right_factor = yield from _contraction_operand(
                right, arguments[split:], rhs, lhs, bindings, read
            )
            lhs = a_axes
            # Keep the contracted and batch axes explicit through vmap and export.
            batch = tuple(i for i in output if i in lhs and i in rhs)
            free = (
                batch
                + tuple(i for i in lhs if i not in rhs)
                + tuple(i for i in rhs if i not in lhs)
            )
            dims = (
                (tuple(lhs.index(i) for i in bound), tuple(rhs.index(i) for i in bound)),
                (tuple(lhs.index(i) for i in batch), tuple(rhs.index(i) for i in batch)),
            )
            ty = jnp.result_type(a, b)
            with set_xla_metadata(uflx_contraction="true"):
                product = jax.lax.dot_general(
                    jnp.asarray(a, ty),
                    jnp.asarray(b, ty),
                    dims,
                    precision=jax.lax.Precision.HIGHEST,
                )
            if separate_components and len(output) == 2 and len(free) == 1:
                factor = left_factor if left_factor is not None else right_factor
                if factor is not None:
                    basis, labels = factor
                    if basis.component is not None and len(labels) == 1:
                        return components.SelectedRow(
                            output.index(labels[0]), basis.component, product
                        )
            result = align(product, free, output)
            for factor in (left_factor, right_factor):
                if factor is not None:
                    selector, component_axes = factor
                    result = result * align(selector.mask, component_axes, output)
            return result

    data = jnp.asarray((yield read(body)))
    if isinstance(node, ComponentTensor):
        data = align(data, order, output + bound)
        return jnp.real(data) if node.scalar_type == "real" else data

    reduction_axes = tuple(order.index(i) for i in bound)
    return jnp.sum(data, axis=reduction_axes, dtype=data.dtype)


def map_axes(entry, extents):
    """Map over independent axes so JAX can batch each operand only where it varies."""
    for axis in reversed(range(len(extents))):
        in_axes = tuple(0 if i == axis else None for i in range(len(extents)))
        entry = jax.vmap(entry, in_axes=in_axes)
    return entry(*(jnp.arange(n) for n in extents))


def pointwise(node, bindings, evaluate, *, batch=False):
    """Evaluate one scalar-index rule over the Cartesian product of its free axes."""
    order = axes(node, bindings)
    result_shape = shape(node, bindings)
    extents = result_shape[: len(order)]

    def entry(*key):
        return evaluate(dict(zip(order, key, strict=True)))

    if batch:
        return map_axes(entry, extents)
    return jnp.stack([entry(*key) for key in np.ndindex(extents)]).reshape(result_shape)


def solve(matrix, rhs):
    """Solve a full-column-rank system, in the least-squares sense if rectangular."""
    if matrix.shape[0] != matrix.shape[1]:
        Q, R = jnp.linalg.qr(matrix)
        return jnp.linalg.solve(R, Q.T @ rhs)
    return jnp.linalg.solve(matrix, rhs)


def _small_inverse(matrix):
    """Invert a 2x2 or 3x3 matrix with pivoted row operations unrolled by JAX."""
    n = matrix.shape[0]
    matrix = matrix.astype(jnp.result_type(matrix, 0.0))
    rows = list(jnp.concatenate((matrix, jnp.eye(n, dtype=matrix.dtype)), axis=1))

    # Eliminate below each pivot in [A | I]. Pivoting avoids division by a
    # small leading entry and does not require forming a determinant.
    for k in range(n - 1):
        for i in range(k + 1, n):
            pivot, row = rows[k], rows[i]
            swap = jnp.abs(row[k]) > jnp.abs(pivot[k])
            rows[k] = jnp.where(swap, row, pivot)
            rows[i] = jnp.where(swap, pivot, row)

        for i in range(k + 1, n):
            rows[i] = rows[i] - (rows[i][k] / rows[k][k]) * rows[k]

    result = [row[n:] for row in rows]
    for k in reversed(range(n)):
        for j in range(k + 1, n):
            result[k] = result[k] - rows[k][j] * result[j]
        result[k] = result[k] / rows[k][k]
    return jnp.stack(result)


def inverse(matrix):
    if matrix.shape in ((2, 2), (3, 3)):
        return _small_inverse(matrix)
    return solve(matrix, jnp.eye(matrix.shape[0], dtype=matrix.dtype))


@jax.custom_jvp
def determinant(matrix):
    return jnp.linalg.det(matrix)


@determinant.defjvp
def _determinant_jvp(primals, tangents):
    (matrix,), (direction,) = primals, tangents
    value = determinant(matrix)
    tangent = jnp.zeros_like(value)
    # Cofactors depend only on the primal, so JAX can transpose this linear map.
    for i in range(len(matrix)):
        rows = jnp.delete(matrix, i, axis=0)
        for j in range(len(matrix)):
            minor = jnp.delete(rows, j, axis=1)
            minor_det = minor[0, 0] if minor.shape == (1, 1) else determinant(minor)
            cofactor = (-1) ** (i + j) * minor_det
            tangent = tangent + cofactor * direction[i, j]
    return value, tangent

# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Numerical semantics of the expression nodes, evaluated with lexical bindings."""

from dataclasses import replace

import jax
import jax.numpy as jnp

from uflx import nodes
from uflx._src.extension import is_statically_empty_sum
from uflx_extensions.external_operators import ExternalOperator
from uflx_extensions.literals import ArrayLiteral
from uflx_extensions.precision import Convert
from uflx_extensions.quadrature import keeps_quadrature_point

from . import forms, product_domains, pullbacks, tensors
from .context import BoundExpression, lookup, operand_value, run
from .external import evaluate_external
from .finite_elements import as_basix_space, fields, is_basix_basis, products
from .integration import integrate, needs_eager_samples


@jax.custom_jvp
def _complex_power(base, exponent):
    # A unit exponent preserves each component exactly, including signed zeros.
    return jnp.where(exponent == 1, base, jnp.power(base, exponent))


@_complex_power.defjvp
def _complex_power_jvp(primals, tangents):
    # A variable exponent still varies as it passes through one.
    _, tangent = jax.jvp(jnp.power, primals, tangents)
    return _complex_power(*primals), tangent


def _complex_sqrt(z):
    # G.6.5.2: evaluate above the real axis and reflect by conjugation, even for -0i.
    lower_half = jnp.signbit(z.imag)
    root = jnp.sqrt(jnp.where(lower_half, jnp.conj(z), z))
    # An infinite component can determine part of the root even when the other is NaN.
    infinite_imag = jnp.isinf(z.imag)
    real = jnp.where(infinite_imag | jnp.isposinf(z.real), jnp.inf, root.real)
    imag = jnp.where(infinite_imag | jnp.isneginf(z.real), jnp.inf, root.imag)
    root = jax.lax.complex(real, imag)
    return jnp.where(lower_half, jnp.conj(root), root)


def evaluate(node, bindings, site, arguments=()):
    """Evaluate a UFLx expression under lexical bindings at a local sample."""
    return run(_evaluate(node, bindings, site, arguments, {}, inputs=bindings))


def _evaluate(node, bindings, site, arguments, memo, *, inputs):
    if (
        site.tabulations
        and node.value_fields
        and not isinstance(node, nodes.ReferenceValue)
        and not keeps_quadrature_point(node)
    ):
        # A whole-field operation can sample its operands anywhere, even if the
        # same field also has tabulated uses elsewhere in the integrand.
        site = replace(site, tabulations={})
        memo = {}

    def read(expr, slots=arguments, *, at=None, bind=None):
        # Reuse a child only within the same sample, bindings and form slots.
        # An explicit sample starts a fresh evaluation, including inside JAX callbacks.
        if at is not None or bind is not None or slots is not arguments:
            local = bindings if bind is None else bindings | bind
            return (
                yield _evaluate(
                    expr,
                    local,
                    site if at is None else at,
                    slots,
                    {},
                    inputs=inputs,
                )
            )

        if expr not in memo:
            memo[expr] = yield _evaluate(expr, bindings, site, slots, memo, inputs=inputs)
        return memo[expr]

    def sample_value(expr, slots=(), *, at=site, bind=None):
        return run(read(expr, slots, at=at, bind=bind))

    def read_input(expr, slots=()):
        # A caller-supplied expression uses the current sample and the caller's names.
        return evaluate(expr, inputs, site, slots)

    order = tensors.axes(node, bindings)

    def operand(expr, slots=arguments, *, at=None, rank=len(node.value_shape)):
        if isinstance(expr, nodes.Integer) and isinstance(
            node, (nodes.Sum, nodes.Product, nodes.Division, nodes.Power, nodes.LessThan)
        ):
            data = expr.value
        elif (
            isinstance(node, (nodes.Tensor, nodes.Conditional))
            and isinstance(expr, nodes.Zero)
            and node.dtype is not None
        ):
            data = jnp.zeros(tensors.shape(expr, bindings), dtype=node.dtype)
        else:
            data = yield read(expr, slots, at=at)

        padding = rank - len(expr.value_shape)
        # Untyped fields and literals get their numerical representation at evaluation.
        if isinstance(node, (nodes.Tensor, nodes.Conditional)):
            tensors.check_dtype(data, node.dtype, node)
        return tensors.align(data, tensors.axes(expr, bindings), order, padding)

    if order:
        shape = tensors.shape(node, bindings)
        if 0 in shape[: len(order)]:
            return jnp.empty(shape, dtype=tensors.dtype(node))

    binding = bindings.get(node)
    if isinstance(binding, BoundExpression) and not (
        isinstance(node, nodes.Function)
        and node.mapped_space is not None
        and binding.is_basis_field
    ):
        return (yield binding.request(site, arguments))

    def pointwise(*, batch=False):
        return tensors.pointwise(
            node, bindings, lambda indices: sample_value(node, arguments, bind=indices), batch=batch
        )

    match node:
        case Convert(x, _):
            return jnp.asarray((yield read(x)), dtype=tensors.dtype(node))
        case ArrayLiteral():
            return jnp.asarray(node.values)
        case nodes.Boolean(v) | nodes.Float(v):
            return v
        case nodes.Integer(v):
            # UFLx integer literals are real scalars, including in coefficient fractions.
            return float(v)
        case nodes.Complex(a, b):
            return complex(a.value, b.value)

        case nodes.LessThan(a, b):
            # Use the primal inputs for the comparison. A derivative written
            # inside an operand still has its ordinary mathematical meaning.
            at = product_domains.stop_point_gradients(site)

            def compare():
                with jax.ensure_compile_time_eval():
                    return jnp.real(run(operand(a, (), at=at))) < jnp.real(
                        run(operand(b, (), at=at))
                    )

            # Make captured coefficient values explicit so outer AD stops at the predicate.
            predicate, captures = jax.closure_convert(compare)
            return predicate(*map(jax.lax.stop_gradient, captures))

        case nodes.Conditional(predicate, left, right):
            if tensors.axes(predicate, bindings):
                return pointwise()
            condition = yield read(predicate, ())

            def branch(expr):
                data = yield from operand(expr, at=site)
                result = jnp.asarray(data, dtype=tensors.dtype(node))
                return jnp.broadcast_to(result, tensors.shape(node, bindings))

            if not isinstance(condition, jax.core.Tracer):
                return (yield from branch(left if condition else right))
            return jax.lax.cond(condition, lambda: run(branch(left)), lambda: run(branch(right)))

        case nodes.Zero():
            return jnp.zeros(tensors.shape(node, bindings), dtype=tensors.dtype(node))
        case nodes.Sum(a, b):
            left = yield from operand(a)
            right = yield from operand(b)
            return jnp.add(left, right)

        case nodes.Product(a, b):
            n = len(a.argument_spaces)
            left = yield from operand(a, arguments[:n])
            right = yield from operand(b, arguments[n:])
            if a.scalar_type == b.scalar_type:
                return jnp.multiply(left, right)

            z, scale = (left, right) if a.scalar_type == "complex" else (right, left)
            real, imag = jnp.real(z), jnp.imag(z)
            # Complex numbers have at least float32 components in JAX.
            if jnp.result_type(real, scale).itemsize < 4:
                scale = jnp.asarray(scale, dtype=jnp.float32)
            # Scaling the components preserves the imaginary zero on the branch cut.
            return jax.lax.complex(real * scale, imag * scale)

        case nodes.Division(a, b):
            numerator = yield from operand(a)
            denominator = yield from operand(b, ())
            return jnp.divide(numerator, denominator)

        case nodes.Conjugate(a):
            return jnp.conj((yield read(a, tuple(forms.conjugated(v) for v in arguments))))
        case nodes.RealPart(a):
            return jnp.real((yield read(a)))
        case nodes.ImaginaryPart(a):
            return jnp.imag((yield read(a)))
        case nodes.Absolute(a):
            return jnp.abs((yield read(a)))

        case nodes.Power(nodes.Integer() as a, nodes.Integer(n)):
            # The UFLx real constant 2**-1 has value 0.5.
            return jnp.asarray((yield from operand(a)), dtype=float) ** n
        case nodes.Power(a, exponent_node):
            base = yield from operand(a)
            exponent = yield from operand(exponent_node, ())
            if node.scalar_type == "complex":
                target = jnp.result_type(base, exponent, 0j)
            else:
                base, exponent = jnp.real(base), jnp.real(exponent)
                target = jnp.result_type(base, exponent)
            base = jnp.asarray(base, dtype=target)

            match exponent_node:
                case nodes.Integer(n):
                    return base**n
                case nodes.Float(1.0) | nodes.Complex(
                    nodes.Integer(1) | nodes.Float(1.0), nodes.Integer(0) | nodes.Float(0.0)
                ):
                    return base
                case (
                    nodes.Float(0.0)
                    | nodes.Complex(
                        nodes.Integer(0) | nodes.Float(0.0), nodes.Integer(0) | nodes.Float(0.0)
                    )
                    | nodes.Zero()
                ):
                    shape = jnp.broadcast_shapes(base.shape, jnp.shape(exponent))
                    return jnp.ones_like(base, shape=shape)
                case _ if node.scalar_type == "complex":
                    return _complex_power(base, exponent)
                case _:
                    return jnp.power(base, exponent)

        case nodes.SquareRoot(a) | nodes.Logarithm(a):
            base = yield from operand(a)
            if node.scalar_type == "complex":
                target = jnp.result_type(base, 0j)
            else:
                base = jnp.real(base)
                target = jnp.result_type(base, 0.0)
            base = jnp.asarray(base, dtype=target)
            match node:
                case nodes.Logarithm():
                    return jnp.log(base)
                case nodes.SquareRoot() if node.scalar_type == "complex":
                    return _complex_sqrt(base)
                case nodes.SquareRoot():
                    return jnp.sqrt(base)

        case nodes.Determinant(a) | nodes.Inverse(a):
            matrix_op = (
                tensors.determinant if isinstance(node, nodes.Determinant) else tensors.inverse
            )
            for _ in order:
                matrix_op = jax.vmap(matrix_op)
            return matrix_op(jnp.asarray((yield read(a, ()))))

        case nodes.Tensor(entries):
            parts = []
            for x in entries:
                parts.append((yield from operand(x, rank=len(x.value_shape))))
            return jnp.stack(jnp.broadcast_arrays(*parts), axis=len(order))

        case nodes.Indexed(x, _):
            array = yield read(x)
            return tensors.indexed(node, array, bindings, lambda i: run(read(i, ())))
        case nodes.IndexSum() if is_statically_empty_sum(node):
            return jnp.zeros(tensors.shape(node, bindings), dtype=tensors.dtype(node))
        case nodes.ComponentTensor() | nodes.IndexSum():
            indices = node.opened.indices
            if any(i in bindings for i in indices):
                # Cached values may depend on the caller's selection of a bound index.
                bindings = {k: v for k, v in bindings.items() if k not in indices}
                memo = {}

            return (yield from tensors.bind_indices(node, bindings, read))

        case nodes.ReferenceValue(nodes.Function() as f, V) if f.mapped_space == V:
            data = lookup(bindings, f, f"coefficients:{f.label}")
            if isinstance(data, BoundExpression):
                return (
                    yield data.request(
                        site, arguments, lambda operand: nodes.ReferenceValue(operand, V)
                    )
                )
            if isinstance(products.reference_space(V), nodes.TensorProductSpace):
                value = products.cell_value(node, data, site, bindings, sample_value)
                return operand_value(node, value)
            reference = as_basix_space(V.reference_space) or V.reference_space
            return operand_value(node, fields.field_value(reference, data, site, read_input))

        case nodes.ReferenceValue(domain=topology):
            # CC11 converts the supplied physical expression on the selected cell.
            from uflx._src.passes.lowering import lower_spatial

            cell = topology[site.slot(topology)]
            local = lower_spatial(nodes.PullBack(node, cell))
            if local.domain is None:
                return (yield read(local))
            at = site.same_point(topology, cell.source)
            return (yield read(local, arguments, at=at))

        case nodes.Function(mapped_space=V) if V is not None:
            return (
                yield read(nodes.PushForward(nodes.ReferenceValue(node, V), V.domain, V.law), ())
            )
        case nodes.Function():
            return operand_value(
                node, forms.function_value(node, bindings, site, arguments, read_input)
            )

        case nodes.Form():
            body, declarations = node.opened
            n = len(body.argument_spaces)
            return (
                yield read(
                    body, arguments[:n], bind=forms.form_bindings(declarations, arguments[n:])
                )
            )

        case nodes.Partial(operator, operands):
            if order:
                return pointwise()
            remaining = iter(arguments)
            slots = tuple(
                next(remaining) if x == () else forms.supplied(x, s, read)
                for x, s in zip(operands, operator.argument_spaces, strict=True)
            )
            return (yield read(operator, slots))

        case ExternalOperator():
            if order:
                return pointwise()
            return evaluate_external(node, bindings, site, sample_value, memo)
        case nodes.DirectionalDerivative():
            raise ValueError("DirectionalDerivative requires lowering before tracing")

        case nodes.Coordinate(domain):
            return jnp.asarray(site.points[domain])
        case nodes.Gradient(
            nodes.Function(space=nodes.TensorProductSpace() as space) as field, _
        ) if space.domain is not None and products.basis_size(space) is not None:
            data = lookup(bindings, field, f"coefficients:{field.label}")
            if isinstance(data, BoundExpression) and data.is_basis_field:
                return (yield from fields.tabulated_gradient(node, bindings, site, sample_value))
            if isinstance(data, BoundExpression):
                return (
                    yield data.request(
                        site, (), lambda operand: nodes.Gradient(operand, node.domain)
                    )
                )
            if callable(data) or isinstance(data, nodes.AbstractExpression):
                raise ValueError(
                    "Spatial derivative of a supplied field requires an explicit derivative"
                )
            return products.coefficient_value(space, data, site, bindings, gradient=True)
        case nodes.Gradient(_, nodes.Mesh()):
            raise ValueError("Physical mesh gradients require lowering before tracing")
        case nodes.Gradient(_, domain):
            point = jnp.asarray(site.points[domain])
            if not point.size:
                return jnp.empty(tensors.shape(node, bindings), dtype=tensors.dtype(node))
            return (yield from fields.tabulated_gradient(node, bindings, site, sample_value))

        case nodes.Divergence(x, domain):
            grad = yield read(nodes.Gradient(x, domain))
            return jnp.trace(grad, axis1=-2, axis2=-1)
        case nodes.Curl(x, domain):
            g = yield read(nodes.Gradient(x, domain))
            if g.shape[-1] == 2:
                return g[..., 1, 0] - g[..., 0, 1]
            return jnp.stack(
                (
                    g[..., 2, 1] - g[..., 1, 2],
                    g[..., 0, 2] - g[..., 2, 0],
                    g[..., 1, 0] - g[..., 0, 1],
                ),
                axis=-1,
            )

        case nodes.Integral():
            return integrate(node, bindings, sample_value, arguments, site)
        case nodes.PullBack(x, mapping):
            if tensors.axes(mapping, bindings):
                return pointwise(batch=not needs_eager_samples(node, bindings))

            def mapped(local):
                return pullbacks.pullback_site(mapping, bindings, local, sample_value)

            if isinstance(x.domain, tuple) and x.domain != mapping.target:
                at = product_domains.map_factor_site(
                    x.domain, mapping.target, node.domain, site, mapped
                )
            else:
                at = mapped(site)
            return (yield read(x, arguments, at=at))
        case nodes.PushForward() | nodes.Conormal():
            raise ValueError(f"{type(node).__name__} requires lowering before tracing")

        case _ if is_basix_basis(node):
            return fields.basis_value(node, site)
        case nodes.AbstractExpression(
            is_terminal=True, domain=None, argument_spaces=(), free_indices=()
        ):
            return jnp.asarray(lookup(bindings, node))

    raise TypeError(f"the interpreter has no evaluation rule for {type(node).__name__}")

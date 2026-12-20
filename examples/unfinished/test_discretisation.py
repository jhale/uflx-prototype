# SPDX-License-Identifier: MIT
"""Run with python -m pytest -n 0 examples/unfinished/test_discretisation.py."""

import runpy
from pathlib import Path

import basix
import jax
import numpy as np

from uflx import nodes
from uflx.algorithms import alpha_equivalent, lower_optimised
from uflx.arithmetic import num
from uflx.calculus import gradient, integral
from uflx.forms import apply, form, function, partial
from uflx.geometry import euclidean_space
from uflx.passes import expand_applications
from uflx.tensors import broadcast_to, component_tensor, index
from uflx_basix.discretisation import discretise, dofs, tabulate
from uflx_basix.tabulation import basis_table_requests
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace


def block(a, row, col):
    """Select one test and trial member, in either field or array coordinates."""
    test, trial = a.arguments

    def select(pair, active):
        return tuple(
            f if i == active else broadcast_to(num(0), f.value_shape) for i, f in enumerate(pair)
        )

    value = apply(a, (select(test, row), select(trial, col)))
    return form(value, (test[row], trial[col]))


def matrix(a):
    """Apply a two-slot array form to canonical test and trial bases."""
    V, U = a.argument_spaces
    i, j = index("row"), index("column")
    entry = apply(a, (V.basis[i], U.basis[j]))
    return expand_applications(component_tensor(entry, (i, j)))


def test_select_before_or_after_discretising():
    with jax.enable_x64(True):
        # Use the existing curved RT2/DG1 example, including its independent
        # whole-form assembly and its flux-test, scalar-trial calculation.
        m = runpy.run_path(str(Path(__file__).parents[1] / "mixed_poisson.py"))
        a, rule = m["mixed_form"], m["matrix_rule"]
        X = function(euclidean_space(m["coordinates"].shape), "X")
        data = {m["x"]: X}
        A = apply_quadrature(discretise(a, coefficients=data), rule)
        flux = euclidean_space((m["RT"].dim,))
        scalar = euclidean_space((m["P1_DG"].dim,))
        assert A.argument_spaces == ((flux, scalar), (flux, scalar))

        def evaluate(expr):
            return trace(expr, X, m["kappa"])(m["coordinates"], m["diffusivity"])

        ranges = (slice(0, flux.dimension), slice(flux.dimension, None))
        for i, rows in enumerate(ranges):
            for j, cols in enumerate(ranges):
                before = apply_quadrature(discretise(block(a, i, j), coefficients=data), rule)
                after = block(A, i, j)
                assert alpha_equivalent(lower_optimised(before), lower_optimised(after))
                expected = m["A"][rows, cols]
                for selected in (before, after):
                    if not np.any(expected):
                        continue
                    expr, tables = tabulate(selected)
                    compiled = trace(expr, X, m["kappa"], *tables)
                    actual = compiled(m["coordinates"], m["diffusivity"], *tables.values())
                    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
                for selected in (before, after):
                    actual = evaluate(matrix(selected))
                    assert actual.shape == expected.shape
                    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
                    if (i, j) == (0, 1):
                        np.testing.assert_allclose(actual, m["block"], rtol=1e-12, atol=1e-12)

        # Also apply the intact tuple slots, with all four members nonzero.
        rng = np.random.default_rng(42)
        test, trial = rng.normal(size=(2, m["A"].shape[0]))
        actual = trace(A, X, m["kappa"])(
            m["coordinates"],
            m["diffusivity"],
            tuple(test[r] for r in ranges),
            tuple(trial[r] for r in ranges),
        )
        np.testing.assert_allclose(actual, test @ m["A"] @ trial, rtol=1e-12, atol=1e-12)


def test_q2_from_physical_form_to_action():
    with jax.enable_x64(True):
        from examples.unfinished import poisson_from_form as p

        s, t = p.Q2.points.T
        coords = np.column_stack((s + 0.12 * s * t, t + 0.08 * s**2))
        rule = p.points, p.weights
        A = apply_quadrature(discretise(p.a, coefficients={p.x: p.coords}), rule)
        direct = form(apply_quadrature(p.reference, *rule), p.a.arguments)
        expected = trace(direct, p.x)(coords)
        for actual in (
            trace(expand_applications(p.sampled), p.x)(coords),
            trace(matrix(p.cell_form), p.coords)(coords),
            trace(matrix(A), p.coords)(coords),
        ):
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        u = np.arange(p.Q2.dim, dtype=float)
        y = trace(expand_applications(p.action), p.coords, p.state)(coords, u)
        np.testing.assert_allclose(y, expected @ u, rtol=1e-12, atol=1e-12)


def test_nonsymmetric_value_and_gradient(monkeypatch):
    with jax.enable_x64(True):
        from examples.unfinished import poisson_from_form as p

        x, mesh, u, v = p.x, p.mesh, p.u, p.v
        X = function(euclidean_space((p.Q2.dim, 2)), "X")
        s, t = p.Q2.points.T
        coords = np.column_stack((s + 0.12 * s * t, t + 0.08 * s**2))
        rule = p.points, p.weights
        reaction = u * v
        diffusion = gradient(u, mesh) @ gradient(v, mesh)
        transport = gradient(u, mesh)[0] * v
        native_tabulate = basix.finite_element.FiniteElement.tabulate
        calls = []

        def record(element, order, points):
            calls.append((element, order))
            return native_tabulate(element, order, points)

        monkeypatch.setattr(basix.finite_element.FiniteElement, "tabulate", record)
        for terms in (reaction + diffusion, diffusion + reaction):
            calls.clear()
            a = form(integral(terms + transport, mesh), (v, u))
            A = apply_quadrature(discretise(a, coefficients={x: X}), rule)
            requests = basis_table_requests(A)
            assert [(r.element, r.order) for r in requests] == [(p.Q2, 1)]
            actual = trace(matrix(A), X)(coords)
            assert calls == [(p.Q2, 1)]
            calls.clear()
            expr, tables = tabulate(A)
            assert calls == [(p.Q2, 1)]
            dense = trace(expr, X, *tables)(coords, *tables.values())
            np.testing.assert_allclose(dense, actual, rtol=1e-12, atol=1e-12)
            direct = form(apply_quadrature(lower_optimised(a.expression), *rule), (v, u))
            expected = trace(direct, x)(coords)
            assert not np.allclose(expected, expected.T)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_partial_commutes_with_discretisation():
    from examples.unfinished import poisson_from_form as p

    rule = p.points, p.weights
    w = function(p.V, "w")
    # Include transport so exchanging the test and trial axes changes the action.
    transport = form(integral(gradient(p.u, p.mesh)[0] * p.v, p.mesh), (p.v, p.u))
    for a in (p.a, transport):
        L = partial(a, {p.u: w})
        before = discretise(L)
        A = discretise(a)
        after = partial(A, {A.arguments[1]: dofs(w)})
        assert isinstance(before.expression, nodes.Integral)
        assert alpha_equivalent(before, after)
        before = apply_quadrature(before, rule)
        after = apply_quadrature(after, rule)
        assert alpha_equivalent(before, after)
        left, left_tables = tabulate(before)
        right, right_tables = tabulate(after)
        assert alpha_equivalent(left, right)
        assert left_tables.keys() == right_tables.keys()
        for table in left_tables:
            np.testing.assert_array_equal(left_tables[table], right_tables[table])


def test_reuse_exact_form_with_different_rules():
    from examples.unfinished import poisson_from_form as p

    local = discretise(p.a)
    explicit = discretise(p.a, coefficients={p.x: dofs(p.x)})
    assert alpha_equivalent(local, explicit)
    for degree in (2, 6):
        rule = basix.make_quadrature(p.cell, degree)
        sampled = apply_quadrature(local, rule)
        assert sampled.arguments == local.arguments
        expr, tables = tabulate(sampled)
        assert expr.value_shape == (9, 9)
        assert {array.shape for array in tables.values()} == {
            rule[1].shape,
            (3, len(rule[1]), 9, 1),
        }
    assert isinstance(local.expression, nodes.Integral)

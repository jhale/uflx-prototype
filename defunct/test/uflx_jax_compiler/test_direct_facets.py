# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Oriented facet quadrature with ordinary reference fields."""

import runpy
from functools import Placeholder
from pathlib import Path

import basix
import numpy as np
import pytest

from uflx.calculus import integral
from uflx.forms import form, function, partial, tensor_product, value_space
from uflx.passes import expand_applications
from uflx.tensors import component_tensor, index
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, dofs, tabulate, tabulate_blocks
from uflx_basix.facets import facet_trace, facet_values, reference_facet_area_vector
from uflx_basix.spaces import function_space
from uflx_extensions.reference_geometry import conormal_density
from uflx_extensions.runtime_arrays import runtime_array
from uflx_jax_compiler.interpreter import trace

from ..testutil import assert_reference_only


@pytest.mark.parametrize(
    "example", ["reference_dg_poisson", "deferred_dg_poisson", "continuous_dg_poisson"]
)
def test_interior_penalty(example):
    demo = runpy.run_path(str(Path(__file__).parents[2] / "examples" / f"{example}.py"))

    assert_reference_only(demo["a"], *demo["blocks"].values())
    if "local" in demo:
        assert_reference_only(demo["local"])

    if example == "continuous_dg_poisson":
        # The nested edge measure should share the quadrature weights.
        direct, tables = tabulate_blocks(demo["local"], rule=demo["rule"])
        assert tuple(direct.values()) == tuple(demo["blocks"].values())
        assert tables.keys() == demo["tables"].keys()
        for key, data in tables.items():
            np.testing.assert_array_equal(data, demo["tables"][key])

    # Jump of the two linear traces, in order along the physical diagonal.
    jump = np.array([[0, 1, 0, 0, 0, -1], [0, 0, 1, 0, -1, 0]])
    mass = np.array([[2, 1], [1, 2]]) / 6
    # Mean normal derivative times the edge length.
    flux = np.array([-2, 1, 1, 2, -1, -1]) / 2
    consistency = np.outer(jump.mean(axis=0), flux)
    expected = 10 * jump.T @ mass @ jump - consistency - consistency.T
    np.testing.assert_allclose(demo["A"], expected, atol=2e-6)

    # Rotate the minus cell's local numbering. Its shared edge is now facet 2.
    order = [0, 1, 2, 4, 5, 3]
    rotated = demo["matrix"](
        demo["plus"],
        demo["minus"][[1, 2, 0]],
        np.array([0, 2], np.int32),
        np.array([1, 0], np.uint8),
    )
    np.testing.assert_allclose(rotated, expected[np.ix_(order, order)], atol=2e-6)


@pytest.mark.parametrize("ambient", [2, 3])
def test_curved_exterior(ambient):
    K = cell(basix.CellType.triangle)
    P = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    X = tensor_product(function_space(K, P), value_space((ambient,)))
    x = function(X, "x")
    q, i = index("q"), index("i")
    points, _ = basix.make_quadrature(basix.CellType.interval, 4)
    f = runtime_array("f", shape=(1,), dtype=np.int32)
    n, ds = conormal_density(x, reference_facet_area_vector(K, f[0]))
    area = facet_values(n * ds, points, q, local_facet=f[0])
    evaluate = trace(component_tensor(area[i], q, i), dofs(x), f)

    s, t = P.points.T
    data = np.column_stack((-s, t + 0.3 * s * t, 0.2 * s * t))[:, :ambient]
    for facet, (a, b) in enumerate(basix.cell.topology(K.cell_type)[1]):
        start, end = basix.cell.geometry(K.cell_type)[[a, b]]
        s, t = (start + points * (end - start)).T
        dx = np.stack((-np.ones_like(t), 0.3 * t, 0.2 * t), axis=1)[:, :ambient]
        dy = np.stack((np.zeros_like(s), 1 + 0.3 * s, 0.2 * s), axis=1)[:, :ambient]
        tangent = (end - start)[0] * dx + (end - start)[1] * dy
        inward = (1 / 3 - s[:, None]) * dx + (1 / 3 - t[:, None]) * dy
        unit = tangent / np.linalg.norm(tangent, axis=1, keepdims=True)
        outward = unit * (unit * inward).sum(axis=1, keepdims=True) - inward
        expected = (
            outward * (np.linalg.norm(tangent, axis=1) / np.linalg.norm(outward, axis=1))[:, None]
        )
        np.testing.assert_allclose(evaluate(data, np.array([facet], np.int32)), expected, atol=2e-6)


def test_deferred_facet_action():
    """A fixed trace admits partial application before any rule has been chosen."""
    triangle = basix.CellType.triangle
    K = cell(triangle)
    edge = cell(basix.CellType.interval)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, triangle, 1))
    u, v, w = (function(V, name) for name in "uvw")

    def restrict(f):
        return facet_trace(f, local_facet=0, permutation=1)

    a = form(integral(restrict(u * v), edge), v, u)
    action = expand_applications(partial(a, Placeholder, w))
    assert action is form(integral(restrict(w * v), edge), v)

    local = discretise(action)
    data = np.array([4.0, 2.0, 5.0])

    for degree in (2, 6):
        rule = basix.make_quadrature(edge.cell_type, degree)
        result, tables = tabulate(local, rule=rule)
        actual = trace(result, dofs(w), *tables)(data, *tables.values())
        np.testing.assert_allclose(actual, [0.0, 1.5, 2.0], atol=1e-6)


def test_trace_uses_matching_facet():
    K = cell(basix.CellType.tetrahedron)
    P = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    v = function(function_space(K, P), "v")
    face = cell(basix.CellType.triangle)
    f = facet_trace(v, local_facet=0)
    local = discretise(form(integral(f, face), v))
    result, tables = tabulate(local, rule=basix.make_quadrature(face.cell_type, 2))
    actual = trace(result, *tables)(*tables.values())
    np.testing.assert_allclose(actual, [0.0, 1 / 6, 1 / 6, 1 / 6], atol=1e-6)

    wrong = cell(basix.CellType.quadrilateral)
    local = discretise(form(integral(f, wrong), v))
    with pytest.raises(ValueError, match="same reference facet"):
        tabulate(local, rule=basix.make_quadrature(wrong.cell_type, 2))

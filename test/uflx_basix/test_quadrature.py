# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import basix
import pytest

from uflx.arithmetic import num
from uflx.calculus import coordinate, gradient, integral
from uflx.forms import form, function
from uflx.geometry import domain_map, euclidean_space
from uflx.nodes import EuclideanSpace
from uflx.tensors import index
from uflx_basix.cells import cell
from uflx_basix.spaces import function_space
from uflx_basix.tabulation import basis_table_requests
from uflx_extensions.literals import table
from uflx_extensions.quadrature import apply_quadrature, evaluate_at_points, weighted_sum


def test_quadrature_requires_one_reference_integral():
    K = cell(basix.CellType.interval)
    a = integral(coordinate(K)[0], K)
    points, weights = basix.make_quadrature(K.cell_type, 2)
    with pytest.raises(TypeError, match="single Integral"):
        apply_quadrature(a + a, points, weights)
    with pytest.raises(TypeError, match="single Integral"):
        apply_quadrature(form(a, ()), points, weights)
    with pytest.raises(ValueError, match="reference cell"):
        apply_quadrature(integral(num(1), EuclideanSpace((1,), "real")), points, weights)


def test_rule_shape_must_match_the_cell():
    expr = integral(num(1), cell(basix.CellType.triangle))
    with pytest.raises(ValueError, match="shape"):
        apply_quadrature(expr, [[0.5]], [1.0])


def test_factor_rules_follow_reference_cell_order():
    prism = cell(basix.CellType.prism)
    a = integral(num(1), prism)
    triangle, interval = (basix.make_quadrature(K.cell_type, 2) for K in prism.factors)
    with pytest.raises(ValueError, match="per reference factor"):
        apply_quadrature(a, (triangle,))
    with pytest.raises(ValueError, match="shape"):
        apply_quadrature(a, (interval, triangle))
    with pytest.raises(ValueError, match="point index"):
        apply_quadrature(a, (triangle, (interval[0], [1.0])))
    with pytest.raises(ValueError, match="product cell"):
        apply_quadrature(integral(num(1), prism.factors[0]), (triangle, interval))


def test_weights_must_match_the_sample_index():
    K = cell(basix.CellType.interval)
    q = index("q")
    samples = evaluate_at_points(coordinate(K), [[0.5]], q)
    with pytest.raises(ValueError, match="point index"):
        weighted_sum(samples, [1.0, 2.0], q)
    with pytest.raises(ValueError, match="point index"):
        weighted_sum(samples, [1.0], index("another point index"))
    with pytest.raises(ValueError, match="real arrays"):
        weighted_sum(samples, [1j], q)


def test_point_map_selects_the_cell_and_carries_its_row_index():
    K = cell(basix.CellType.interval)
    q = index("q")
    rows = table([[0.2], [0.8]])
    mapping = domain_map(euclidean_space((0,)), rows[q], K)
    x = coordinate(K)
    assert evaluate_at_points(x, mapping) is evaluate_at_points(x, rows, q)
    with pytest.raises(ValueError, match="point map"):
        evaluate_at_points(x, domain_map(K, x, K))
    with pytest.raises(ValueError, match="already free"):
        apply_quadrature(integral(x[0] * rows[q, 0], K), mapping, [0.5, 0.5])


def test_product_grid_basis_requests():
    K = cell(basix.CellType.quadrilateral)
    element = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    u = function(function_space(K, element), "u")
    rule = basix.make_quadrature(basix.CellType.interval, 4)
    a = apply_quadrature(integral(u + gradient(u, K)[0], K), (rule, rule))
    (request,) = basis_table_requests(a)
    assert request.element == element
    assert request.order == 1
    assert len(request.point_source.free_indices) == 2

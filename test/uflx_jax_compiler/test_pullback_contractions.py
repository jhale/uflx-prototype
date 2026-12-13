# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Shared transformation laws preserve canonical cell geometry and gradient values."""

import numpy as np
import pytest

from uflx._src.nodes import Gradient, TransformationLaw
from uflx._src.rules.coordinates import transformed
from uflx.arithmetic import num
from uflx.calculus import coordinate, gradient
from uflx.forms import function
from uflx.geometry import (
    cell_map,
    create_mesh,
    domain_map,
    euclidean_space,
    pull_back,
    push_forward,
    transformation_law,
)
from uflx.passes import expand_pull_backs
from uflx.tensors import tensor
from uflx_jax_compiler.interpreter import trace

from ..uflx.spaces import space
from ..uflx_basix.test_pullback_contractions import geometry
from .quadrature import lower_with_bindings


@pytest.mark.parametrize("ambient_dim", [1, 2])
def test_gradient_differentiates_the_mapped_components_on_a_nonlinear_cell(ambient_dim):
    topology, _, _, _ = geometry()
    X = function(space("chart", topology, (ambient_dim,), "real"), "X")
    mesh = create_mesh(X, euclidean_space((ambient_dim,)))
    cell = mesh[0]
    s = coordinate(cell.source)[0]
    chart = tensor((s + s * s,) + (num(0),) * (ambient_dim - 1))

    # The reference component is one. The physical component is 1 / (1 + 2s),
    # whose derivative with respect to x = s + s² is -2 / (1 + 2s)³.
    field = push_forward(tensor((num(1),)), mesh, transformation_law(("covariant",), 0))
    slope = expand_pull_backs(pull_back(gradient(field, mesh), cell))
    out = lower_with_bindings(slope, {X: {0: chart}})
    expected = np.zeros((ambient_dim, ambient_dim))
    expected[0, 0] = -0.25
    np.testing.assert_allclose(trace(out, cell.source)([0.5]), expected, atol=1e-6)


def test_gradient_sampled_on_a_line_and_gradient_intrinsic_to_the_line():
    _, X, _, line = geometry()
    cell = line[0]
    plane = line.ambient_domain
    chart = tensor((coordinate(cell.source)[0], num(0)))
    inclusion = domain_map(cell.source, chart, plane)

    # The normal derivative of y survives restriction of the plane gradient.
    # The function y on the line itself is identically zero.
    sampled = pull_back(gradient(coordinate(plane)[1], plane), inclusion)
    intrinsic = pull_back(gradient(coordinate(line)[1], line), cell)
    for expression, expected in ((sampled, [0, 1]), (intrinsic, [0, 0])):
        out = lower_with_bindings(expression, {X: {0: chart}})
        np.testing.assert_allclose(trace(out, cell.source)([0.5]), expected, atol=1e-6)


@pytest.mark.parametrize("vector", [False, True])
def test_gradient_pullback_uses_covariant_law_for_scalar_and_vector_fields(vector):
    _, x, _, D = geometry()
    u = function(space("physical-field", D, value_shape=(2,) if vector else ()), "u")
    C = cell_map(D, 0)
    original = pull_back(gradient(u, D), C)
    actual = expand_pull_backs(original)
    expected = transformed(
        Gradient(expand_pull_backs(pull_back(u, C)), C.source),
        TransformationLaw(("covariant",), 0),
        C,
    )
    assert actual is expected
    assert actual.value_shape == original.value_shape
    assert actual.free_indices == original.free_indices
    assert actual.argument_spaces == original.argument_spaces
    assert actual.domain is original.domain
    # Straight curve (t, 2t) in R^2: the tangent projection of (1,0) is (1,2)/5.
    # Component two, for a vector field, has ambient gradient (0,1).
    t = coordinate(C.source)[0]
    env = {x: {0: tensor((t, num(2) * t))}}
    env[u] = coordinate(D) if vector else coordinate(D)[0]
    out = lower_with_bindings(actual, env)
    value = trace(out, C.source)([0.3])
    desired = np.array([[1, 2], [2, 4]]) / 5 if vector else np.array([1, 2]) / 5
    np.testing.assert_allclose(value, desired, atol=1e-6)

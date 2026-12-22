"""Run with python -m pytest -n0 examples/unfinished/test_geometry_preparation.py."""

import basix
import jax
import numpy as np
import pytest

from examples.unfinished.language_probes import (
    P2,
    K,
    moving_observation,
    pair_interaction,
    surface,
    surface_adjoint,
)
from uflx._src.binding.occurrence import occurs_in_metadata
from uflx.algorithms import walk
from uflx.arithmetic import num
from uflx.binding import alpha_equivalent, occurs_in_values, substitute_values
from uflx.calculus import coordinate, directional_derivative, gradient, integral
from uflx.forms import apply, form, function, tensor_product
from uflx.geometry import create_mesh, domain_map, euclidean_space, pull_back
from uflx.nodes import Integral
from uflx.passes import apply_derivatives, lower
from uflx.tensors import tensor
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space
from uflx_jax_compiler.interpreter import trace


@pytest.fixture(autouse=True)
def precision():
    with jax.enable_x64(True):
        yield


def evaluate(expr, values, rule=None):
    integrals = [i for i in walk(expr) if isinstance(i, Integral)]
    return float(trace(expr, *values, *integrals)(*values.values(), *(rule for _ in integrals)))


def curved_patch():
    r, s = P2.points.T
    return np.column_stack((r, s, r * s))


def test_surface_adjoint():
    action = surface_adjoint()()
    staged = apply(apply_derivatives(action.form), action.arguments)
    assert alpha_equivalent(lower(action), lower(staged))


def test_argument_scope_under_dilation():
    # On a surface, uniform dilation leaves the Dirichlet form invariant
    # and scales area quadratically. Putting area inside D changes the answer.
    M, x, h = surface()
    V = function_space(M, P2)
    u, v, p = (function(V, name) for name in "uvp")
    R = form(integral(gradient(u, M) @ gradient(v, M), M), (v,))
    area = integral(num(1), M)
    outside = apply(directional_derivative(R, x, h), (area * p,))
    inside = directional_derivative(apply(R, (area * p,)), x, h)
    data = {x: curved_patch(), h: curved_patch(), u: P2.points[:, 1], p: P2.points[:, 1]}
    rule = np.array([[0.25, 0.25], [0.1, 0.4]]), np.array([0.25, 0.25])

    def value(e):
        return evaluate(lower(e), data, rule)

    expected = 2 * value(area) * value(apply(R, (p,)))
    assert expected > 0
    assert value(outside) == pytest.approx(0, abs=1e-12)
    assert value(inside) == pytest.approx(expected)


def test_pair_interaction():
    _, x, h = surface()
    derivative = pair_interaction()()
    view = derivative.opened
    original = lower(view.expression)
    X = curved_patch()
    H = np.random.default_rng(42).normal(size=X.shape) * 0.2
    # Deliberately asymmetric samples distinguish the two copies of one cell.
    rule = np.array([[0.15, 0.22, 0.21, 0.53], [0.5, 0.4, 0.03, 0.1]]), np.array([0.1, 0.15])

    def energy(t):
        return evaluate(original, {view.variable: X + t * H}, rule)

    actual = evaluate(lower(derivative), {x: X, h: H}, rule)
    assert actual == pytest.approx((energy(1e-5) - energy(-1e-5)) / 2e-5, rel=1e-8)


def test_all_ordered_cell_pairs():
    interval = basix.CellType.interval
    topology = create_topology(interval, interval)
    p1 = basix.create_element(basix.ElementFamily.P, interval, 1)
    line = euclidean_space((1,))
    X = tensor_product(function_space(topology, p1, p1), line)
    x, h = function(X, "x"), function(X, "h")
    M = create_mesh(x, line)
    area = integral(num(1), (M, M))
    variation = lower(directional_derivative(area, x, h))
    # Lengths 1 and 2, only the second length varies. D[(1 + 2)^2] = 6.
    values = {x: [0.0, 1.0, 1.0, 3.0], h: [0.0, 0.0, 0.0, 1.0]}
    assert evaluate(variation, values, ([[0.5, 0.5]], [1.0])) == pytest.approx(6)


def test_unknown_product_transport_is_rejected():
    M, x, h = surface()
    V = function_space(M, P2)
    field = function(tensor_product(V, V), "field")
    with pytest.raises(ValueError, match="reference representation"):
        lower(directional_derivative(integral(field, (M, M)), x, h))


def test_sensor_variations():
    d = moving_observation()()
    a, h = d.point, d.direction
    u = function(function_space(K, P2), "u")
    q, b = function(u.space, "q"), function(a.space, "b")
    r, s = P2.points.T
    # At (0.3, 0.4), u = r(r+s) = 0.21, Du[h] = 0.17 and D²u[h,h] = 0.04.
    data = {u: r * (r + s), a: np.array([0.3, 0.4]), h: np.array([0.2, -0.1])}
    assert evaluate(lower(d), data) == pytest.approx(0.21 * 0.17)
    second = directional_derivative(d, a, h)
    assert evaluate(lower(second), data) == pytest.approx(0.17**2 + 0.21 * 0.04)

    # Move the observation and vary the field simultaneously at an explicit point.
    view = d.opened
    joint = directional_derivative(view.expression, (view.variable, u), (b, u), (h, q))
    data[b] = data.pop(a)
    data[q] = np.ones(6)
    assert evaluate(lower(joint), data) == pytest.approx(0.21 * (1 + 0.17))


def test_one_parameter_moves_both_a_mesh_and_an_observation():
    line, point = euclidean_space((1,)), euclidean_space((0,))
    interval = basix.CellType.interval
    p1 = basix.create_element(basix.ElementFamily.P, interval, 1)
    X = tensor_product(function_space(create_topology(interval), p1), line)
    x = function(X, "x")
    a = function(euclidean_space(), "scale")
    length = integral(num(1), create_mesh(a * x, line))
    sensor = pull_back(coordinate(line)[0], domain_map(point, tensor((a,)), line))
    energy = length * sensor

    assert occurs_in_values(a, energy) and occurs_in_metadata(a, energy)
    assert substitute_values(energy, {a: num(3)}) is length * substitute_values(sensor, {a: num(3)})

    # With endpoints 0 and 2, E(a) = 2 a² for positive a. Each contribution is 6.
    d = directional_derivative(energy, a, num(3), num(1))
    assert evaluate(lower(d), {x: [0.0, 2.0]}, ([[0.5]], [1.0])) == pytest.approx(12)

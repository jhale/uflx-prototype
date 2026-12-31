"""Finite element formulations that exercise symbolic UFLx rules together.

Run with python examples/unfinished/language_probes.py. Each case first lowers
a working formulation, then tries the more direct spelling. No assembly or
numerical backend is involved. Successful lowering checks representability only.
"""

import basix

from uflx import forms
from uflx.arithmetic import logarithm, num
from uflx.binding import occurs_in_values
from uflx.calculus import coordinate, directional_derivative, gradient, integral, linearize
from uflx.forms import form, function, partial, tensor_product, value_space
from uflx.geometry import cell_coordinates, coordinate_chart, density, domain_map, pull_back
from uflx.passes import apply_derivatives, lower
from uflx.tensors import determinant, identity, index, index_sum, tensor
from uflx_basix.cells import cell
from uflx_basix.spaces import function_space

triangle = basix.CellType.triangle
K = cell(triangle)
P1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
P2 = basix.create_element(basix.ElementFamily.P, triangle, 2)


def surface():
    K = cell(triangle)
    ambient = value_space((3,))
    X = tensor_product(function_space(K, P2), ambient)
    x, h = function(X, "x"), function(X, "h")
    return coordinate_chart(x), x, h


def surface_adjoint():
    """Contract the shape derivative of a surface diffusion residual with an adjoint."""
    M, x, h = surface()
    V = function_space(M, P2)
    u, v, p = (function(V, label) for label in ("u", "v", "p"))
    integrands = forms.function_space("W", M, ())
    dx = integral(forms.dual_space(integrands))
    residual = form(forms.partial(dx, gradient(u, M) @ gradient(v, M)), v)
    variation = directional_derivative(residual, x, h)

    # Hold the reference coefficients of the mapped adjoint fixed.
    staged = lower(partial(apply_derivatives(variation), p))
    contracted = lower(directional_derivative(partial(residual, p), x, h))
    assert staged is contracted
    assert all(occurs_in_values(f, staged) for f in (u, p, h))
    return lambda: partial(variation, p)


def pair_interaction():
    """Differentiate a smooth self-interaction energy on a moving surface."""
    M, x, h = surface()
    pair = (M, M)
    z = coordinate(pair)
    separation = tensor(tuple(z[i] - z[i + 3] for i in range(3)))
    integrands = forms.function_space("W", pair, ())
    dx = integral(forms.dual_space(integrands))
    energy = forms.partial(dx, num(1) / (num(1) + separation @ separation))
    lower(energy)

    # On this one-cell mesh, write both factors on the fixed reference
    # triangle. Each has its own integration point and surface Jacobian.
    chart = M[0]
    reference = (chart.source, chart.source)
    points = coordinate(reference)

    def projection(i):
        return domain_map(reference, tensor((points[i], points[i + 1])), chart.source)

    left, right = projection(0), projection(2)
    position = cell_coordinates(chart)
    delta = pull_back(position, left) - pull_back(position, right)
    measure = pull_back(density(chart), left) * pull_back(density(chart), right)
    integrands = forms.function_space("W", reference, ())
    dx = integral(forms.dual_space(integrands))
    fixed = forms.partial(dx, measure / (num(1) + delta @ delta))
    assert occurs_in_values(h, lower(directional_derivative(fixed, x, h)))
    return lambda: directional_derivative(energy, x, h)


def moving_observation():
    """Differentiate a squared point observation as the sensor moves inside K."""
    u = function(function_space(K, P2), "u")
    point = value_space((0,))
    plane = value_space((2,))
    a, h = function(plane, "a"), function(plane, "h")
    location = domain_map(point, a, K)
    value = pull_back(u, location)
    integrands = forms.function_space("W", point, ())
    dx = integral(forms.dual_space(integrands))
    objective = forms.partial(dx, value * value / num(2))

    # Chain rule within this cell, away from cell crossings.
    explicit = forms.partial(dx, value * (pull_back(gradient(u, K), location) @ h))
    assert occurs_in_values(h, lower(explicit))
    return lambda: directional_derivative(objective, a, h)


def mixed_newton():
    """Linearise incompressible neo-Hookean elasticity with a P2/P1 pair."""
    V = tensor_product(function_space(K, P2), value_space((2,)))
    Q = function_space(K, P1)
    u, v, du = (function(V, name) for name in ("u", "v", "du"))
    p, q, dp = (function(Q, name) for name in ("p", "q", "dp"))
    F = identity(2) + gradient(u, K)
    J = determinant(F)
    i, j = index("i"), index("j")
    shear = index_sum(F[i, j] * F[i, j], i, j) / num(2) - logarithm(J)
    integrands = forms.function_space("W", K, ())
    dx = integral(forms.dual_space(integrands))
    energy = forms.partial(dx, shear - p * (J - num(1)))
    residual = form(directional_derivative(energy, (u, p), (v, q)), (v, q))

    # The existing derivative has the test slot first. Apply it before binding
    # the two product slots in the order used by linearize.
    action = partial(directional_derivative(residual, (u, p), (du, dp)), (v, q))
    tangent = form(action, (du, dp), (v, q))
    assert lower(tangent).argument_spaces == ((V, Q), (V, Q))
    return lambda: linearize(residual, (u, p))


if __name__ == "__main__":
    for case in (surface_adjoint, pair_interaction, moving_observation, mixed_newton):
        direct = case()
        try:
            expression = direct()
        except (ValueError, TypeError, AttributeError) as error:
            print(case.__name__, "construction", type(error).__name__, error.args[0])
            continue
        try:
            lower(expression)
        except (ValueError, TypeError) as error:
            print(case.__name__, "lowering", type(error).__name__, error.args[0])
        else:
            print(case.__name__, "lowered")

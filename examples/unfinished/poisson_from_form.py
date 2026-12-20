# SPDX-License-Identifier: MIT
"""From a physical Poisson form to a cell matrix and action on a curved Q2 cell."""

import basix

from uflx import nodes
from uflx.algorithms import expression_operands, lower_optimised, substitute_values
from uflx.calculus import gradient, integral
from uflx.forms import apply, form, function, partial, tensor_product
from uflx.geometry import create_mesh, euclidean_space
from uflx.passes import expand_applications
from uflx.tensors import component_tensor, index, index_sum, tensor
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space
from uflx_extensions.literals import table
from uflx_extensions.quadrature import apply_quadrature, evaluate_at_points

# %% The user form. Both the geometry and the solution use Q2.
cell = basix.CellType.quadrilateral
Q2 = basix.create_element(basix.ElementFamily.P, cell, 2, basix.LagrangeVariant.gll_warped)
plane = euclidean_space((2,))
X = tensor_product(function_space(create_topology(cell), Q2), plane)
x = function(X, "x")
mesh = create_mesh(x, plane)
V = function_space(mesh, Q2)
u, v = function(V, "u"), function(V, "v")
a = form(integral(gradient(u, mesh) @ gradient(v, mesh), mesh), (v, u))

# %% Lower just the integral. The reference integrand includes the change of measure.
reference = lower_optimised(a.expression)
body = reference.expression


def pointwise_operands(expr):
    """Stop at each distinct spatial operand of this pointwise expression."""
    seen = set()

    def visit(e):
        if e in seen or e.domain is None:
            return
        seen.add(e)
        if e.is_pointwise:
            for child in expression_operands(e):
                yield from visit(child)
        else:
            yield e

    return tuple(visit(expr))


def source(e):
    """Identify the field under a first reference gradient on this cell."""
    match e:
        case nodes.Gradient(nodes.PullBack(nodes.ReferenceValue(f), nodes.CellMap())):
            return f
        case nodes.Gradient(nodes.PullBack(nodes.Function() as f, nodes.CellMap())):
            return f
        case _:
            raise ValueError(f"Expected a reference gradient, got {type(e).__name__}")


# Name the arguments by field, independently of traversal order.
gradients = {source(e): e for e in pointwise_operands(body)}
operands = gradients[x], gradients[u], gradients[v]
J = function(euclidean_space((2, 2)), "J")
g, h = function(plane, "g"), function(plane, "h")
physics = form(substitute_values(body, dict(zip(operands, (J, g, h), strict=True))), (J, g, h))

# %% Sample the reference fields. One free index represents all quadrature points.
points, weights = basix.make_quadrature(cell, 4)
q = index("q")
w = table(weights)


def sample(e):
    return evaluate_at_points(e, points, q)


values = tuple(map(sample, operands))
sampled = form(index_sum(w[q] * apply(physics, values), (q,)), (v, u))

# %% Supply the same point arguments from coefficient arrays instead.
# G is a family of linear maps from nine coefficients to two gradient components.
C = euclidean_space((Q2.dim,))
z = function(C, "z")
_, dx, dy = map(table, Q2.tabulate(1, points)[..., 0])
i = index("i")
G = form(tensor((index_sum(dx[q, i] * z[i], (i,)), index_sum(dy[q, i] * z[i], (i,)))), (z,))

coords = function(euclidean_space((Q2.dim, 2)), "coords")
U, W = function(C, "U"), function(C, "W")
jacobian = tensor((apply(G, (coords[..., 0],)), apply(G, (coords[..., 1],))))
point_value = apply(physics, (jacobian, apply(G, (U,)), apply(G, (W,))))
cell_form = form(index_sum(w[q] * point_value, (q,)), (W, U))

# %% Matrix and action. Rows are tests and columns are trials.
row, col = index("row"), index("col")
entry = apply(cell_form, (C.basis[row], C.basis[col]))
matrix = component_tensor(entry, (row, col))
state = function(C, "state")
residual = partial(cell_form, {U: state})
action = component_tensor(apply(residual, (C.basis[row],)), (row,))

if __name__ == "__main__":
    import jax
    import numpy as np

    from uflx_jax_compiler.interpreter import trace

    jax.config.update("jax_enable_x64", True)
    s, t = Q2.points.T
    vertices = np.column_stack((s + 0.12 * s * t, t + 0.08 * s**2))
    data = np.arange(Q2.dim, dtype=float)
    direct = form(apply_quadrature(reference, points, weights), (v, u))
    expected = trace(direct, x)(vertices)
    sampled_matrix = trace(expand_applications(sampled), x)(vertices)
    A = trace(expand_applications(matrix), coords)(vertices)
    y = trace(expand_applications(action), coords, state)(vertices, data)
    np.testing.assert_allclose(sampled_matrix, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(A, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(y, expected @ data, rtol=1e-12, atol=1e-12)
    print("Point argument shapes", tuple(s.value_shape for s in physics.argument_spaces))
    print("Matrix shape", A.shape)
    print("Max action error", np.max(np.abs(y - expected @ data)))

# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Open a mass form, add a density, then assemble it on the reference triangle."""

import basix
import jax
import numpy as np

from uflx.binding import open_scope
from uflx.calculus import integral
from uflx.forms import form, function, partial
from uflx.nodes import Integral
from uflx.passes import expand_applications
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space
from uflx_jax_compiler.interpreter import trace

# One scalar P1 space on the triangle with vertices (0, 0), (1, 0), (0, 1).
triangle = basix.CellType.triangle
topology = create_topology(triangle)
(cell,) = topology.cell_types
p1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
(V,) = function_space(topology, p1)
u, v, rho, g = (function(V, name) for name in ("u", "v", "rho", "g"))

# Both constructors give the same interned form. Slot 0 is the trial function.
mass = form(integral(u * v, cell), (u, v))
assert mass is form((V, V), lambda a, b: integral(a * b, cell))

# Open once to get the integral and the variables that actually occur in it.
body, (trial, test) = open_scope(mass)
assert isinstance(body, Integral)
assert body.expression is trial * test
assert form(body, (trial, test)) is mass

# Keep the integration domain. Binding trial and test leaves rho free.
weighted_body = integral(rho * body.expression, body.integration_domain)
weighted = form(weighted_body, (trial, test))
assert weighted is form(integral(rho * (u * v), cell), (u, v))
assert weighted.free_functions == (rho,)

# Supply one slot. The remaining test function now occupies position 0.
load = expand_applications(partial(weighted, g))
assert load is form(integral(rho * (g * v), cell), (v,))
assert expand_applications(partial(load, u)) is integral(rho * (g * u), cell)

# The compiler uses integral identities from its traversal of the closed form.
# Its stable view is weighted.opened. Each open_scope call gives fresh variables.
with jax.enable_x64(True):
    rule = basix.make_quadrature(triangle, 3)
    assemble = trace(weighted, rho, weighted.opened.body)
    matrix = assemble(np.full(3, 2.0), rule)
    np.testing.assert_allclose(matrix, (np.ones((3, 3)) + np.eye(3)) / 12)
    print("P1 mass matrix for constant density 2")
    print(matrix)

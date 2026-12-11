# %% [markdown]
"""# Emitting C for Poisson

Emit a C99 stiffness kernel for P1 Poisson on an affine triangle.
"""

# %%

import basix
import jax
import numpy as np

from uflx.calculus import gradient, integral
from uflx.forms import form, function
from uflx.geometry import create_mesh, euclidean_space
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space, tensor_product
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.emitc import generate_c
from uflx_jax_compiler.interpreter import trace
from uflx_jax_compiler.passes import lower

jax.config.update("jax_enable_x64", True)

triangle = basix.CellType.triangle
topology = create_topology(triangle)
p1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
plane = euclidean_space((2,))
x = function(tensor_product(function_space(topology, p1), plane), "x")
mesh = create_mesh(x, plane)

V = function_space(mesh, p1)
u, v = function(V, "u"), function(V, "v")
gu, gv = (gradient(f, mesh) for f in (u, v))
a_ref = lower(integral(gv @ gu, mesh))
rule = basix.make_quadrature(triangle, 0)
a = form(apply_quadrature(a_ref, *rule), (v, u))

stiffness = jax.jit(trace(a, x))
vertices = jax.ShapeDtypeStruct((topology.dimension + 1, topology.dimension), np.float64)
exported = jax.export.export(stiffness)(vertices)
stiffness_c = generate_c(exported, "stiffness")
# stiffness_c is the C99 source, ready to compile.

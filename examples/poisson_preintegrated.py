# %% [markdown]
"""# Preintegrated P4 Poisson on an affine triangle

The affine cell metric is constant over the triangle. Explicitly contract
the reference gradients and quadrature weights during tracing, then combine
three reference matrices per cell. Run this file to emit the C99 UFCx kernel.
"""

# %%
import basix
import jax
import jax.numpy as jnp
import numpy as np

from uflx_jax_compiler._evaluation.tensors import determinant, inverse
from uflx_jax_compiler.emitc import generate_c
from uflx_jax_compiler.mlir import DEFAULT_LOOP_PASSES

cell = basix.CellType.triangle
p4 = basix.create_element(basix.ElementFamily.P, cell, 4, basix.LagrangeVariant.gll_warped)
points, weights = basix.make_quadrature(cell, degree=6)
dx, dy = p4.tabulate(1, points)[1:3, :, :, 0]


def cell_metric(coordinates):
    # UFCx stores three coordinates per vertex, including for a planar triangle.
    J = (coordinates[1:, :2] - coordinates[0, :2]).T
    K = inverse(J)
    return jnp.abs(determinant(J)) * (K @ K.T)


def accumulate(M, A):
    with jax.ensure_compile_time_eval():
        x, y = jnp.asarray(dx), jnp.asarray(dy)
        wx, wy = weights[:, None] * x, weights[:, None] * y
        xx = x.T @ wx
        xy = x.T @ wy
        yy = y.T @ wy
        cross = xy + xy.T
    return A + (M[0, 0] * xx + M[0, 1] * cross + M[1, 1] * yy)


def generate_kernel():
    """Emit the geometry calculation and the entrywise accumulation loop."""
    coordinates = jax.ShapeDtypeStruct((3, 3), np.float64)
    metric = jax.ShapeDtypeStruct((2, 2), np.float64)
    matrix = jax.ShapeDtypeStruct((p4.dim, p4.dim), np.float64)
    with jax.enable_x64(True):
        geometry = jax.export.export(jax.jit(cell_metric))(coordinates)
        assembly = jax.export.export(jax.jit(accumulate))(metric, matrix)
    passes = list(DEFAULT_LOOP_PASSES)
    passes.insert(
        passes.index("linalg-inline-scalar-operands") + 1, "func.func(linalg-fuse-elementwise-ops)"
    )
    return (
        generate_c(geometry, "cell_metric")
        + generate_c(assembly, "accumulate", loop_passes=passes)
        + """
void p4_stiffness(double *restrict A, const double *restrict w, const double *restrict c,
                  const double *restrict coordinates, const int *restrict entity,
                  const uint8_t *restrict perm, void *custom_data) {
  double M[2][2];
  cell_metric((double (*)[3])coordinates, M);
  accumulate(M, (double (*)[15])A, (double (*)[15])A);
}
"""
    )


if __name__ == "__main__":
    print(generate_kernel())

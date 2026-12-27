"""Emit a real UFCx cell integral from a quadrature-lowered UFLx expression."""

from math import prod

import jax
import jax.numpy as jnp
import numpy as np
from jax import ShapeDtypeStruct, export

from uflx import nodes
from uflx_basix.spaces import element_and_value

from ._evaluation.finite_elements.products import basis_size
from .emitc import generate_c
from .interpreter import trace


def _coefficient_space(operand):
    return element_and_value(operand.space)[0] if isinstance(operand, nodes.Function) else None


def with_ufcx_cell_inputs(kernel, /, *inputs, dtype):
    """Return a packed cell callable and its input specs in coordinate_dofs, w, c order.

    Supply the coordinate field first, then the remaining inputs in trace order.
    """
    dtype = np.dtype(dtype)
    if dtype not in (np.float32, np.float64):
        raise ValueError("UFCx cell dtype must be float32 or float64")

    if inputs == ():
        raise ValueError("expected a single-cell coordinate field as the first input")

    coordinates, *operands = inputs
    space = _coefficient_space(coordinates)

    if space is None or len(space.cell_dofs) != 1:
        raise ValueError("expected a single-cell coordinate field")

    (gdim,) = coordinates.value_shape
    if not 1 <= gdim <= 3:
        raise ValueError("UFCx coordinate_dofs have three components per coordinate DOF")

    num_coordinate_dofs = basis_size(coordinates.space) // gdim

    if any(op.scalar_type != "real" for op in inputs):
        raise ValueError("expected real operands for the UFCx cell integral")

    sizes = {"coordinate_dofs": 3 * num_coordinate_dofs, "w": 0, "c": 0}
    layout = []

    for op in operands:
        space = _coefficient_space(op)
        if space is None:
            if op.domain is not None:
                raise ValueError(
                    "expected a Basix coefficient field or a domain-independent UFCx constant"
                )

            buffer, shape = "c", op.value_shape
        else:
            if len(space.cell_dofs) != 1:
                raise ValueError("expected a single-cell coefficient field")

            buffer, shape = "w", (basis_size(op.space),)

        start = sizes[buffer]
        sizes[buffer] += prod(shape)
        layout.append((buffer, slice(start, sizes[buffer]), shape))

    def evaluate_from_buffers(coordinate_dofs, w, c):
        buffers = {"coordinate_dofs": coordinate_dofs, "w": w, "c": c}
        for name, array in buffers.items():
            size = sizes[name]
            if array.shape != (size,):
                raise ValueError(f"expected {name} shape {(size,)}, got {array.shape}")

            if array.dtype != dtype:
                raise TypeError(f"expected {name} dtype {dtype}, got {array.dtype}")

        coordinate_dofs = coordinate_dofs.reshape(num_coordinate_dofs, 3)[:, :gdim]
        values = (buffers[name][span].reshape(shape) for name, span, shape in layout)
        result = kernel(coordinate_dofs, *values)

        if not jnp.issubdtype(result.dtype, jnp.floating):
            raise TypeError("expected a real floating-point cell tensor")

        return result.astype(dtype)

    input_specs = tuple(ShapeDtypeStruct((n,), dtype) for n in sizes.values())
    return evaluate_from_buffers, input_specs


def compile_ufcx_cell(expression, *inputs, dtype, name="tabulate_tensor"):
    """Trace a quadrature-discretised form in JAX and lower its StableHLO export to UFCx C99."""
    kernel = trace(expression, *inputs)
    packed, input_specs = with_ufcx_cell_inputs(kernel, *inputs, dtype=dtype)
    exported = export.export(jax.jit(packed))(*input_specs)
    return emit_ufcx_tabulate_tensor(exported, name)


def emit_ufcx_tabulate_tensor(exported: export.Exported, name):
    """Return C source implementing UFCx tabulate_tensor for a cell integral.

    The kernel takes three statically sized flat arrays (coordinate_dofs, w, c)
    and returns one cell tensor, all with the same float32 or float64 dtype.
    The generated tabulate_tensor function accumulates the cell tensor into A.
    A is the read-write output buffer. The callback accepts a null custom_data pointer.
    """
    if len(exported.in_avals) != 3 or len(exported.out_avals) != 1:
        raise ValueError("expected three packed inputs and one cell tensor")

    result = exported.out_avals[0]
    c_type = {np.dtype("float32"): "float", np.dtype("float64"): "double"}.get(result.dtype)

    if c_type is None or any(a.ndim != 1 or a.dtype != result.dtype for a in exported.in_avals):
        raise ValueError("expected flat inputs and a common float32 or float64 dtype")

    # An unused UFCx buffer may be null. Supply its abstract shape inside the trace.
    kept = exported.module_kept_var_idx

    def accumulate(initial, *buffers):
        supplied = dict(zip(kept, buffers, strict=True))
        inputs = [
            supplied[i] if i in supplied else jnp.zeros(spec.shape, spec.dtype)
            for i, spec in enumerate(exported.in_avals)
        ]

        args, kwargs = exported.in_tree.unflatten(inputs)
        (contribution,) = exported.out_tree.flatten_up_to(exported.call(*args, **kwargs))

        return initial + contribution

    kernel = f"{name}_cell"
    input_specs = [exported.in_avals[i] for i in kept]

    with jax.enable_x64(result.dtype == np.float64):
        accumulated = export.export(jax.jit(accumulate))(result, *input_specs)

    source = generate_c(accumulated, kernel)
    buffers = ("coordinate_dofs", "w", "c")
    trailing = "".join(f"[{n}]" for n in result.shape[1:])
    initial = f"({c_type} (*){trailing})A" if trailing else "A"
    arguments = [initial, *(f"({c_type} *){buffers[i]}" for i in kept), "result"]
    dimensions = "".join(f"[{n}]" for n in result.shape or (1,))

    return (
        source
        + f"""
void {name}(
    {c_type} *restrict A,
    const {c_type} *restrict w,
    const {c_type} *restrict c,
    const {c_type} *restrict coordinate_dofs,
    const int *restrict entity_local_index,
    const uint8_t *restrict quadrature_permutation,
    void *custom_data) {{
  {c_type} result{dimensions};
  {kernel}({", ".join(arguments)});
  memcpy(A, result, sizeof(result));
}}
"""
    )

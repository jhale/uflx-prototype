"""Direct tensor Linalg experiment for fixed-quadrature real bilinear cell forms.

Each UFLx index becomes a Linalg iterator. Axis labels on basis and coordinate
tensors determine their operand indexing maps. Only the small determinant and
inverse are expanded into scalar entries, using cofactors on nonsingular cells.
"""

import re
from dataclasses import dataclass
from functools import cached_property

import basix
import numpy as np
from jax.interpreters.mlir import make_ir_context
from jaxlib.mlir import ir

from uflx import nodes
from uflx_basix.spaces import as_basix_space
from uflx_extensions.literals import literal_values
from uflx_extensions.quadrature import measure_factors, sampled_quadrature
from uflx_jax_compiler._evaluation.finite_elements.tables import point_independent_derivative
from uflx_jax_compiler._mlir.tools import run_filter, run_passes
from uflx_jax_compiler.emitc import emit_loop_stages
from uflx_jax_compiler.mlir import DEFAULT_LOOP_PASSES, optimize_contractions
from uflx_jax_compiler.ufcx import tabulate_tensor_wrapper


def tensor_type(shape):
    return "tensor<" + "".join(f"{n}x" for n in shape) + "f64>"


@dataclass(frozen=True)
class Tensor:
    name: str
    axes: tuple
    shape: tuple

    @property
    def type(self):
        return tensor_type(self.shape)

    def rename(self, old, new):
        """Bind component indices without changing storage order or shape."""
        labels = dict(zip(old, new, strict=True))
        return Tensor(self.name, tuple(labels.get(a, a) for a in self.axes), self.shape)


class LinalgBuilder:
    def __init__(self):
        self.lines = []
        self.constants = {}

    def emit(self, expression):
        name = f"%v{len(self.lines)}"
        self.lines.append(f"    {name} = {expression}")
        return name

    def constant(self, array, axes=()):
        data = np.asarray(array, dtype=np.float64)
        key = (data.shape, data.tobytes())
        if key not in self.constants:
            attr = ir.DenseElementsAttr.get(data.copy(order="C"))
            self.constants[key] = self.emit(f"arith.constant {attr}")
        return Tensor(self.constants[key], axes, data.shape)

    def generic(self, op, operands, *, reduce=None, dest=None, output_axes=None):
        """Emit scalar arithmetic over the union of operand axes, optionally accumulating."""
        tag = ""
        if dest is None:
            extents = {axis: n for v in operands for axis, n in zip(v.axes, v.shape, strict=True)}
            out = (
                output_axes if output_axes is not None else tuple(a for a in extents if a != reduce)
            )
            shape = tuple(extents[a] for a in out)
            ty = tensor_type(shape)
            init = self.emit(f"tensor.empty() : {ty}")
            if reduce is not None:
                init = self.emit(f"linalg.fill ins(%zero : f64) outs({init} : {ty}) -> {ty}")
                tag = " attrs = {uflx.contraction}"
        else:
            out, shape, ty, init = dest.axes, dest.shape, dest.type, dest.name
        loops = (*out, reduce) if reduce is not None else out
        dims = ", ".join(f"d{i}" for i in range(len(loops)))

        def access(indices):
            result = ", ".join(f"d{loops.index(a)}" for a in indices)
            return f"affine_map<({dims}) -> ({result})>"

        maps = ", ".join(access(v.axes) for v in operands) + ", " + access(out)
        iters = ", ".join('"reduction"' if a == reduce else '"parallel"' for a in loops)
        args = ", ".join(v.name for v in operands)
        types = ", ".join(v.type for v in operands)
        params = [f"%x{i}" for i in range(len(operands))]
        block = ", ".join(f"{p}: f64" for p in [*params, "%acc"])
        body = f"%r = {op} " + ", ".join(params) + " : f64"
        if reduce is not None:
            body += "\n      %sum = arith.addf %acc, %r : f64"
        result = "%r" if reduce is None else "%sum"
        name = self.emit(
            f"linalg.generic {{indexing_maps = [{maps}], iterator_types = [{iters}]}} "
            f"ins({args} : {types}) outs({init} : {ty}){tag} {{\n    ^bb0({block}):\n"
            f"      {body}\n      linalg.yield {result} : f64\n    }} -> {ty}"
        )
        return Tensor(name, out, shape)


def components(node):
    return tuple((node, i) for i in range(len(node.value_shape)))


def matrix_slice(batch_shape, i, j):
    """Select one matrix entry across every batch dimension."""
    offsets = [0] * len(batch_shape) + [i, j]
    sizes = [*batch_shape, 1, 1]
    strides = [1] * len(sizes)
    return f"{offsets} {sizes} {strides}"


class CellLowering:
    """Translate UFLx expressions and Basix fields into labeled Linalg tensors."""

    def __init__(self, arguments, coordinates, points, cell):
        self.coordinates = coordinates
        self.points = np.asarray(points, dtype=np.float64)
        self.cell = cell
        self.dim = cell.dimension
        if not len(points) or len(set(arguments)) != len(arguments):
            raise ValueError("expected nonempty quadrature and distinct form arguments")
        if (
            coordinates.scalar_type != "real"
            or coordinates.value_shape != (self.dim,)
            or self.dim not in (2, 3)
        ):
            raise ValueError("the prototype requires a square 2D or 3D coordinate map")
        if any(f.value_shape or f.scalar_type != "real" for f in arguments):
            raise ValueError("expected scalar real form arguments")
        spaces = {f: as_basix_space(f.space) for f in (*arguments, coordinates)}
        if any(
            s is None
            or len(s.elements) != 1
            or s.element(0).dtype != np.dtype("float64")
            or s.element(0).cell_type != cell.cell_type
            or s.element(0).value_size != 1
            or s.element(0).map_type != basix.MapType.identity
            for s in spaces.values()
        ):
            raise ValueError(
                "expected single-cell Basix spaces with scalar identity-mapped elements"
            )
        self.elements = {field: space.element(0) for field, space in spaces.items()}
        self.ir = LinalgBuilder()
        self.tables = {}
        self.cache = {}

    @cached_property
    def coordinate_table(self):
        n = self.elements[self.coordinates].dim
        axes = ("node", "physical")
        ty = tensor_type((n, self.dim))
        full = f"tensor<{n}x3xf64>"
        matrix = self.ir.emit(
            f"tensor.expand_shape %coords [[0, 1]] output_shape [{n}, 3] "
            f": tensor<{3 * n}xf64> into {full}"
        )
        if self.dim != 3:
            matrix = self.ir.emit(
                f"tensor.extract_slice {matrix}[0, 0] [{n}, {self.dim}] [1, 1] : {full} to {ty}"
            )
        return Tensor(matrix, axes, (n, self.dim))

    def field(self, node, leaf, order):
        if (
            isinstance(leaf, nodes.PullBack)
            and isinstance(leaf.map, nodes.CellMap)
            and leaf.map.cell_slot == 0
        ):
            leaf = leaf.expression
        if isinstance(leaf, nodes.ReferenceValue):
            leaf = leaf.expression
        if leaf not in self.elements:
            raise ValueError(f"unsupported reference field {type(leaf).__name__}")
        element = self.elements[leaf]
        component_axes = components(node)
        axis = "node" if leaf == self.coordinates else leaf
        key = (element, order)
        if key not in self.tables:
            data = element.tabulate(order, self.points)[..., 0]
            self.tables[key] = data[0] if order == 0 else np.moveaxis(data[1:], 0, -1)
        data = self.tables[key]
        axes = (axis, component_axes[-1]) if order else (axis,)
        # A constant reference derivative has no point axis. The same geometry
        # contraction therefore produces J[a,b] or J[q,a,b] as appropriate.
        if point_independent_derivative(element, order):
            basis = self.ir.constant(data[0], axes)
        else:
            basis = self.ir.constant(data, ("q", *axes))
        if leaf != self.coordinates:
            return basis
        coords = self.coordinate_table.rename(("physical",), component_axes[:1])
        out = tuple(a for a in basis.axes if a == "q") + component_axes
        return self.ir.generic("arith.mulf", (coords, basis), reduce="node", output_axes=out)

    def entry(self, matrix, i, j):
        m = self.value(matrix)
        if m.axes[-2:] != components(matrix):
            raise ValueError("matrix operations require trailing row and column axes")
        axes = m.axes[:-2]
        shape = m.shape[:-2]
        entry = matrix_slice(shape, i, j)
        name = self.ir.emit(
            f"tensor.extract_slice {m.name}{entry} : {m.type} to {tensor_type(shape)}"
        )
        return Tensor(name, axes, shape)

    def minor(self, matrix, rows, cols):
        if len(rows) == 1:
            return self.entry(matrix, rows[0], cols[0])
        result = None
        for j, col in enumerate(cols):
            first = self.entry(matrix, rows[0], col)
            sub = self.minor(matrix, rows[1:], cols[:j] + cols[j + 1 :])
            term = self.ir.generic("arith.mulf", (first, sub))
            if result is None:
                result = term
            else:
                result = self.ir.generic("arith.subf" if j % 2 else "arith.addf", (result, term))
        return result

    def inverse(self, node, matrix):
        det = self.value(nodes.Determinant(matrix))
        reciprocal = self.ir.generic("arith.divf", (self.ir.constant(1.0), det))
        batch = det.axes
        axes = (*batch, *components(node))
        shape = (*det.shape, *node.value_shape)
        ty = tensor_type(shape)
        result = self.ir.emit(f"tensor.empty() : {ty}")
        for i in range(self.dim):
            for j in range(self.dim):
                rows = tuple(k for k in range(self.dim) if k != j)
                cols = tuple(k for k in range(self.dim) if k != i)
                numerator = self.minor(matrix, rows, cols)
                if (i + j) % 2:
                    numerator = self.ir.generic("arith.negf", (numerator,))
                entry = self.ir.generic("arith.mulf", (numerator, reciprocal))
                slot = matrix_slice(det.shape, i, j)
                result = self.ir.emit(
                    f"tensor.insert_slice {entry.name} into {result}{slot} : {entry.type} into {ty}"
                )
        return Tensor(result, axes, shape)

    def value(self, node):
        if node not in self.cache:
            self.cache[node] = self.evaluate(node)
        return self.cache[node]

    def evaluate(self, node):
        match node:
            case nodes.Indexed(expr, indices) if all(isinstance(i, nodes.Index) for i in indices):
                return self.value(expr).rename(components(expr), indices)
            case nodes.ComponentTensor(expr, indices):
                return self.value(expr).rename(indices, components(node))
            case nodes.IndexSum(nodes.Product(a, b), (index,)):
                return self.ir.generic("arith.mulf", (self.value(a), self.value(b)), reduce=index)
            case nodes.Product(a, b) | nodes.Sum(a, b):
                args = tuple(
                    self.value(x).rename(components(x), components(node))
                    if x.value_shape
                    else self.value(x)
                    for x in (a, b)
                )
                return self.ir.generic(
                    "arith.mulf" if isinstance(node, nodes.Product) else "arith.addf", args
                )
            case nodes.Absolute(expr):
                return self.ir.generic("math.absf", (self.value(expr),))
            case nodes.Integer(v) | nodes.Float(v):
                return self.ir.constant(v)
            case nodes.Determinant(matrix):
                if matrix.value_shape != (self.dim, self.dim):
                    raise ValueError("expected a square matrix of coordinate dimension")
                axes = tuple(range(self.dim))
                return self.minor(matrix, axes, axes)
            case nodes.Inverse(matrix):
                return self.inverse(node, matrix)
            case nodes.Gradient(leaf, domain) if domain == self.cell:
                return self.field(node, leaf, 1)
            case nodes.PullBack() | nodes.Function() | nodes.ReferenceValue():
                return self.field(node, node, 0)
            case _:
                raise ValueError(f"unsupported direct lowering of {type(node).__name__}")

    def cell_module(self, kernel, arguments, expr, weights):
        """Reduce the weighted integrand into the caller's cell tensor."""
        scale = self.ir.constant(literal_values(weights), ("q",))
        if (factors := measure_factors(expr)) is not None:
            expr, density = factors
            scale = self.ir.generic("arith.mulf", (scale, self.value(density)))
        matrix = self.value(expr)
        axes = tuple(arguments)
        shape = tuple(self.elements[f].dim for f in axes)
        ty = tensor_type(shape)
        mem = ty.replace("tensor", "memref")
        dest = Tensor("%initial", axes, shape)
        result = self.ir.generic("arith.mulf", (matrix, scale), reduce="q", dest=dest)
        lines = "\n".join(self.ir.lines)
        coord_type = f"tensor<{3 * self.elements[self.coordinates].dim}xf64>"
        source = f"""module {{
  func.func @{kernel}(%coords: {coord_type} {{bufferization.writable = false}}, %A: {mem}) {{
    %zero = arith.constant 0.0 : f64
    %initial = bufferization.to_tensor %A restrict writable : {mem} to {ty}
{lines}
    bufferization.materialize_in_destination {result.name} in writable %A : ({ty}, {mem}) -> ()
    return
  }}
}}"""
        return source, shape


def lowering_stages(form, coordinates, name="tabulate_tensor"):
    """Lower one real bilinear cell form with literal quadrature, accumulating into A."""
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", name):
        raise ValueError("expected a C function identifier")
    if not isinstance(form, nodes.Form) or len(form.arguments) != 2:
        raise ValueError("expected a bilinear form")
    sampled = sampled_quadrature(form.expression)
    if sampled is None:
        raise ValueError("expected a quadrature-resolved reference-cell integral")
    expr, cell, points, weights = sampled
    if expr.value_shape or expr.free_indices or expr.scalar_type != "real":
        raise ValueError("expected a real scalar integrand without free indices")
    with make_ir_context() as context, ir.Location.unknown():
        lower = CellLowering(form.arguments, coordinates, literal_values(points), cell)
        kernel = f"{name}_cell"
        source, shape = lower.cell_module(kernel, form.arguments, expr, weights)
        # The bundled Python bindings can manipulate generic Linalg IR. LLVM's
        # mlir-opt supplies the assembly parsers for Linalg and Bufferization.
        generic = run_filter(
            ("mlir-opt", "--canonicalize", "--cse", "--mlir-print-op-generic"), source
        )
        context.allow_unregistered_dialects = True
        module = ir.Module.parse(generic)
        optimize_contractions(ir.SymbolTable(module.operation)[kernel].opview)
        optimized = run_passes(str(module), ("canonicalize", "cse"))
    yield "direct.mlir", source
    yield "linalg.mlir", optimized
    loops = run_passes(optimized, DEFAULT_LOOP_PASSES)
    yield "loops.mlir", loops
    for filename, code in emit_loop_stages(loops, kernel):
        if filename.endswith(".c"):
            code += tabulate_tensor_wrapper(name, "double", ("coordinate_dofs",), shape)
        yield filename, code

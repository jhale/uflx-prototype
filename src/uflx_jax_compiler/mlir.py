# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Lower statically shaped JAX exports from StableHLO through Linalg to loops."""

import logging
from collections.abc import Generator, Sequence
from pathlib import Path

from jax.export import Exported
from jax.interpreters.mlir import make_ir_context
from jaxlib.mlir import ir, passmanager
from jaxlib.mlir.dialects import stablehlo

from ._mlir.accumulator import accumulate_result
from ._mlir.basis_layout import (
    layout_batched_rows,
    layout_contraction_tables,
    pack_result_axes,
    transpose_basis_tables,
)
from ._mlir.contractions import factor_shared_transforms
from ._mlir.fold_gathers import fold_constant_gathers
from ._mlir.matrix_lowering import import_matrix_ops, lower_matrix_ops
from ._mlir.tools import require_mlir_tools, run_passes

logger = logging.getLogger(__name__)


DEFAULT_LINALG_PASSES = ("stablehlo-legalize-to-linalg",)
_MLIR_DIR = Path(__file__).with_name("_mlir")
_SCHEDULE = _MLIR_DIR / "schedule_reductions.mlir"
_SMALL_BUFFERS = _MLIR_DIR / "small_buffers.mlir"
DEFAULT_LOOP_PASSES = (
    "inline",
    "convert-elementwise-to-linalg",
    f'transform-preload-library{{transform-library-paths="{_SCHEDULE}"}}',
    "transform-interpreter{entry-point=generalize_reductions}",
    "linalg-inline-scalar-operands",
    "canonicalize",
    "cse",
    "func.func(linalg-fold-unit-extent-dims)",
    "canonicalize",
    "transform-interpreter{entry-point=reuse_points}",
    "func.func(linalg-fuse-elementwise-ops)",
    "canonicalize",
    "cse",
    "transform-interpreter",
    "func.func(linalg-fold-unit-extent-dims)",
    "canonicalize",
    "cse",
    "eliminate-empty-tensors",
    (
        "one-shot-bufferize{bufferize-function-boundaries "
        "function-boundary-type-conversion=identity-layout-map buffer-alignment=0}"
    ),
    "func.func(promote-buffers-to-stack{max-alloc-size-in-bytes=32768})",
    f'transform-preload-library{{transform-library-paths="{_SMALL_BUFFERS}"}}',
    "transform-interpreter{entry-point=schedule_small_buffers}",
    "convert-linalg-to-loops",
    "fold-memref-alias-ops",
    "lower-affine",
    "canonicalize",
    "sroa",
    "mem2reg",
    # Promotion can leave dead loop-carried values initialized with ub.poison.
    "remove-dead-values",
    "canonicalize",
    "cse",
)


def _lower_to_linalg(source: str, name: str, passes: Sequence[str], accumulate: bool):
    with make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        entry = ir.SymbolTable(module.operation)["main"].opview
        entry.attributes["sym_name"] = ir.StringAttr.get(name)
        # One-Shot Bufferize may otherwise reuse a caller's input as writable storage.
        attrs = entry.arg_attrs if "arg_attrs" in entry.attributes else [{}] * len(entry.arguments)
        entry.arg_attrs = ir.ArrayAttr.get(
            [
                ir.DictAttr.get({**dict(arg), "bufferization.writable": ir.BoolAttr.get(False)})
                for arg in attrs
            ]
        )
        stablehlo.register_stablehlo_passes()
        stages = []
        operations = import_matrix_ops(module)
        if operations:
            stages.append(("uflx.mlir", str(module)))
            lower_matrix_ops(operations)
            passmanager.PassManager.parse("builtin.module(symbol-dce)").run(module.operation)
        fold_constant_gathers(module)

        pipeline = f"builtin.module({','.join(passes)})"
        logger.info("%s", pipeline)
        passmanager.PassManager.parse(pipeline).run(module.operation)
        passmanager.PassManager.parse("builtin.module(canonicalize,cse)").run(module.operation)
        if accumulate:
            accumulate_result(entry)
        else:
            pack_result_axes(entry)
        factor_shared_transforms(entry)
        layout_batched_rows(entry)
        transpose_basis_tables(entry)
        layout_contraction_tables(entry)
        return [*stages, ("linalg.mlir", str(module))]


def lowering_stages(
    exported: Exported,
    name: str,
    *,
    linalg_passes: Sequence[str] = DEFAULT_LINALG_PASSES,
    loop_passes: Sequence[str] = DEFAULT_LOOP_PASSES,
    accumulate: bool = False,
) -> Generator[tuple[str, str], None, str]:
    """Yield (filename, source) pairs for StableHLO, optional UFLx IR, Linalg and loops.

    Real f32/f64 2x2 and 3x3 determinants use cofactor expansion. A paired
    2x2 inverse or affine tetrahedron inverse shares the determinant.
    Intermediate products can overflow or
    lose accuracy through cancellation. Quadrature pairs the reference weight with
    the geometric density before scaling the sample. Contractions sharing a
    point-independent matrix K can be regrouped around K Kᵀ. Both operations
    change floating-point grouping.

    With accumulate=True, the entry takes a trailing writable buffer for its
    single cell tensor and returns void. Packed results update this buffer in
    their logical tensor axes. A terminal additive reduction can start
    from that buffer, changing the floating-point grouping of the accumulation.

    The generator returns the loop IR for downstream backends. Producing that
    stage requires mlir-opt from LLVM 23 or newer.
    """
    source = exported.mlir_module()
    yield "stablehlo.mlir", source

    stages = _lower_to_linalg(source, name, linalg_passes, accumulate)
    yield from stages
    linalg = stages[-1][1]

    require_mlir_tools("mlir-opt")
    loops = run_passes(linalg, loop_passes)
    yield "loops.mlir", loops
    return loops

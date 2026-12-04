# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""C source emission for statically shaped JAX kernels using MLIR EmitC."""

import logging
import re
import shlex
import subprocess
from collections.abc import Iterator, Sequence

from jax.export import Exported
from jax.interpreters.mlir import make_ir_context
from jaxlib.mlir import ir, passmanager
from jaxlib.mlir.dialects import stablehlo

logger = logging.getLogger(__name__)


DEFAULT_LINALG_PASSES = ("stablehlo-legalize-to-linalg",)
DEFAULT_LOOP_PASSES = (
    "inline",
    "linalg-inline-scalar-operands",
    "canonicalize",
    "cse",
    "func.func(linalg-fold-unit-extent-dims,linalg-fuse-elementwise-ops)",
    "canonicalize",
    "cse",
    (
        "one-shot-bufferize{bufferize-function-boundaries "
        "function-boundary-type-conversion=identity-layout-map buffer-alignment=0}"
    ),
    "convert-linalg-to-loops",
    "fold-memref-alias-ops",
    "lower-affine",
    "cse",
    "func.func(promote-buffers-to-stack{max-alloc-size-in-bytes=32768})",
)
DEFAULT_EMITC_PASSES = (
    "fold-memref-alias-ops",
    "canonicalize",
    "buffer-results-to-out-params{modify-public-functions hoist-static-allocs}",
    "buffer-deallocation-pipeline",
    "mem2reg",
    "canonicalize",
    "arith-expand",
    "convert-math-to-emitc{language-target=c99}",
    "convert-math-to-libm",
    "convert-to-emitc",
)


def _schedule_quadrature_loops(module):
    """Mark the bilinear contractions and attach their MLIR loop schedule."""
    ranks = set()

    def mark(op):
        if op.name != "linalg.generic" or "quadrature_contraction" not in str(op.location):
            return ir.WalkResult.ADVANCE
        iterators = list(op.attributes["iterator_types"])
        rank = len(iterators)
        parallel = ir.Attribute.parse("#linalg.iterator_type<parallel>")
        reduction = ir.Attribute.parse("#linalg.iterator_type<reduction>")
        if rank > 2 and iterators == [parallel] * 2 + [reduction] * (rank - 2):
            ranks.add(rank)
            op.attributes["uflx.quadrature_rank"] = ir.IntegerAttr.get(
                ir.IntegerType.get_signless(32), rank
            )
        return ir.WalkResult.ADVANCE

    module.operation.walk(mark)
    if not ranks:
        return str(module), ()

    module.operation.attributes["transform.with_named_sequence"] = ir.UnitAttr.get()
    payload, end, suffix = str(module).rpartition("}")
    schedule = [
        (
            "  transform.named_sequence private @__transform_main("
            "%root: !transform.any_op {transform.readonly}) {"
        )
    ]
    for rank in sorted(ranks):
        # Move the reductions outside the test and trial axes, in their original order.
        order = [*range(2, rank), 0, 1]
        schedule.extend(
            [
                (
                    f'    %dot{rank} = transform.structured.match ops{{["linalg.generic"]}} '
                    f"attributes{{uflx.quadrature_rank = {rank} : i32}} in %root "
                    ": (!transform.any_op) -> !transform.any_op"
                ),
                (
                    f"    %loop{rank} = transform.structured.interchange %dot{rank} "
                    f"iterator_interchange = {order} : (!transform.any_op) -> !transform.any_op"
                ),
            ]
        )
    schedule.extend(["    transform.yield", "  }", ""])
    return payload + "\n".join(schedule) + end + suffix, ("transform-interpreter", "symbol-dce")


def _lower_to_linalg(
    source: str, context: ir.Context, name: str, passes: Sequence[str]
) -> tuple[str, tuple[str, ...]]:
    with context, ir.Location.unknown():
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
        pipeline = f"builtin.module({','.join(passes)})"
        logger.info("%s", pipeline)
        passmanager.PassManager.parse(pipeline).run(module.operation)
        return _schedule_quadrature_loops(module)


def _run_filter(command: Sequence[str], source: str) -> str:
    logger.info("%s", shlex.join(command))
    return subprocess.run(
        command, input=source, text=True, stdout=subprocess.PIPE, check=True
    ).stdout


def _mlir_opt(source: str, passes: Sequence[str]) -> str:
    return _run_filter(("mlir-opt", f"--pass-pipeline=builtin.module({','.join(passes)})"), source)


def _require_mlir_tools():
    for tool in ("mlir-opt", "mlir-translate"):
        version = subprocess.check_output([tool, "--version"], text=True)
        match = re.search(r"LLVM version (\d+)", version)
        if not match or int(match[1]) < 23:
            raise RuntimeError(
                f"EmitC requires {tool} from LLVM 23 or newer. Found {version.strip()}"
            )


def lowering_stages(
    exported: Exported,
    name: str,
    *,
    linalg_passes: Sequence[str] = DEFAULT_LINALG_PASSES,
    loop_passes: Sequence[str] = DEFAULT_LOOP_PASSES,
    emitc_passes: Sequence[str] = DEFAULT_EMITC_PASSES,
) -> Iterator[tuple[str, str]]:
    """Yield (filename, source) pairs for each MLIR stage and the final C99 kernel.

    Requires mlir-opt and mlir-translate from LLVM 23 or newer, and clang-format on PATH.
    """
    _require_mlir_tools()
    source = exported.mlir_module()
    yield "stablehlo.mlir", source

    context = make_ir_context()
    linalg, scheduling_passes = _lower_to_linalg(source, context, name, linalg_passes)
    yield "linalg.mlir", linalg

    loops = _mlir_opt(linalg, (*scheduling_passes, *loop_passes))
    yield "loops.mlir", loops

    emitc = _mlir_opt(loops, emitc_passes)
    yield "emitc.mlir", emitc

    c = _run_filter(("mlir-translate", "--mlir-to-cpp"), emitc)
    source = (
        "#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n#include <math.h>\n"
        "#include <stdlib.h>\n#include <string.h>\n\n" + c
    )

    filename = f"{name}.c"
    yield filename, _run_filter(("clang-format", f"--assume-filename={filename}"), source)


def generate_c(
    exported: Exported,
    name: str,
    *,
    linalg_passes: Sequence[str] = DEFAULT_LINALG_PASSES,
    loop_passes: Sequence[str] = DEFAULT_LOOP_PASSES,
    emitc_passes: Sequence[str] = DEFAULT_EMITC_PASSES,
) -> str:
    """Return the formatted C99 source. Use lowering_stages for the intermediate MLIR."""
    stages = lowering_stages(
        exported,
        name,
        linalg_passes=linalg_passes,
        loop_passes=loop_passes,
        emitc_passes=emitc_passes,
    )
    return dict(stages)[f"{name}.c"]

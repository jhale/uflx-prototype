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
from pathlib import Path

from jax.export import Exported
from jax.interpreters.mlir import make_ir_context
from jaxlib.mlir import ir, passmanager
from jaxlib.mlir.dialects import stablehlo

from ._mlir.fold_gathers import fold_constant_gathers
from ._mlir.matrix_lowering import import_matrix_ops, lower_matrix_ops

logger = logging.getLogger(__name__)


DEFAULT_LINALG_PASSES = ("stablehlo-legalize-to-linalg",)
_MLIR_DIR = Path(__file__).with_name("_mlir")
_SCHEDULE = _MLIR_DIR / "schedule_reductions.mlir"
_SMALL_BUFFERS = _MLIR_DIR / "small_buffers.mlir"
DEFAULT_LOOP_PASSES = (
    "inline",
    "linalg-inline-scalar-operands",
    "canonicalize",
    "cse",
    "func.func(linalg-fold-unit-extent-dims,linalg-fuse-elementwise-ops)",
    "canonicalize",
    "cse",
    f'transform-preload-library{{transform-library-paths="{_SCHEDULE}"}}',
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
    "canonicalize",
    "cse",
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


def trace_for_emitc(expression, *inputs):
    """Preserve matrix semantics for experimental size-specific EmitC lowering.

    Real f32/f64 2x2 and 3x3 determinants use cofactor expansion. A paired
    2x2 inverse shares the determinant. This assumes intermediate products
    (and the reciprocal for an inverse) are representable
    and can lose accuracy when the determinant suffers cancellation.
    """
    from ._evaluation.kernel import build_kernel

    return build_kernel(expression, inputs, preserve_matrix_ops=True)


def _lower_to_linalg(source: str, context: ir.Context, name: str, passes: Sequence[str]):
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
        return [*stages, ("linalg.mlir", str(module))]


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
    stages = _lower_to_linalg(source, context, name, linalg_passes)
    yield from stages
    linalg = stages[-1][1]

    loops = _mlir_opt(linalg, loop_passes)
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

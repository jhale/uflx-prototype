# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Emit C99 from the shared MLIR loop lowering using the EmitC dialect."""

from collections.abc import Iterator, Sequence

from jax.export import Exported

from . import mlir
from ._mlir.tools import require_mlir_tools, run_filter, run_passes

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


def lowering_stages(
    exported: Exported,
    name: str,
    *,
    linalg_passes: Sequence[str] = mlir.DEFAULT_LINALG_PASSES,
    loop_passes: Sequence[str] = mlir.DEFAULT_LOOP_PASSES,
    emitc_passes: Sequence[str] = DEFAULT_EMITC_PASSES,
    accumulate: bool = False,
) -> Iterator[tuple[str, str]]:
    """Yield (filename, source) pairs for each MLIR stage and the final C99 kernel.

    With accumulate=True, the generated kernel adds into its trailing buffer.

    Requires mlir-opt and mlir-translate from LLVM 23 or newer, and clang-format on PATH.
    """
    loops = yield from mlir.lowering_stages(
        exported, name, linalg_passes=linalg_passes, loop_passes=loop_passes, accumulate=accumulate
    )

    yield from emit_loop_stages(loops, name, emitc_passes)


def emit_loop_stages(loops: str, name: str, emitc_passes=DEFAULT_EMITC_PASSES):
    """Emit C99 from an already scheduled loop module."""
    emitc = run_passes(loops, emitc_passes)
    yield "emitc.mlir", emitc

    require_mlir_tools("mlir-translate")
    c = run_filter(("mlir-translate", "--mlir-to-cpp"), emitc)
    source = (
        "#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n#include <math.h>\n"
        "#include <stdlib.h>\n#include <string.h>\n\n" + c
    )

    filename = f"{name}.c"
    yield filename, run_filter(("clang-format", f"--assume-filename={filename}"), source)


def generate_c(
    exported: Exported,
    name: str,
    *,
    linalg_passes: Sequence[str] = mlir.DEFAULT_LINALG_PASSES,
    loop_passes: Sequence[str] = mlir.DEFAULT_LOOP_PASSES,
    emitc_passes: Sequence[str] = DEFAULT_EMITC_PASSES,
    accumulate: bool = False,
) -> str:
    """Return the formatted C99 source. Use lowering_stages for the intermediate MLIR."""
    stages = lowering_stages(
        exported,
        name,
        linalg_passes=linalg_passes,
        loop_passes=loop_passes,
        emitc_passes=emitc_passes,
        accumulate=accumulate,
    )
    return dict(stages)[f"{name}.c"]

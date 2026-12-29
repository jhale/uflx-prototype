# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Lower statically shaped JAX exports from StableHLO through Linalg to loops."""

import logging
from collections.abc import Generator, Sequence

from jax.export import Exported
from jax.interpreters.mlir import make_ir_context
from jaxlib.mlir import ir, passmanager
from jaxlib.mlir.dialects import stablehlo

from ._mlir_tools import require_mlir_tools, run_passes

logger = logging.getLogger(__name__)


DEFAULT_LINALG_PASSES = ("stablehlo-legalize-to-linalg", "canonicalize", "cse")
DEFAULT_LOOP_PASSES = (
    "inline",
    "convert-elementwise-to-linalg",
    "linalg-inline-scalar-operands",
    "func.func(linalg-fold-unit-extent-dims)",
    "canonicalize",
    (
        "one-shot-bufferize{bufferize-function-boundaries "
        "function-boundary-type-conversion=identity-layout-map buffer-alignment=0}"
    ),
    "func.func(promote-buffers-to-stack{max-alloc-size-in-bytes=32768})",
    "convert-linalg-to-loops",
    "fold-memref-alias-ops",
    "lower-affine",
    "canonicalize",
    "cse",
)


def _lower_to_linalg(source: str, name: str, passes: Sequence[str]):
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
        pipeline = f"builtin.module({','.join(passes)})"
        logger.info("%s", pipeline)
        passmanager.PassManager.parse(pipeline).run(module.operation)

        return str(module)


def lowering_stages(
    exported: Exported,
    name: str,
    *,
    linalg_passes: Sequence[str] = DEFAULT_LINALG_PASSES,
    loop_passes: Sequence[str] = DEFAULT_LOOP_PASSES,
) -> Generator[tuple[str, str], None, str]:
    """Yield StableHLO, Linalg and loop IR. The loop stage requires LLVM 23 or newer."""
    source = exported.mlir_module()
    yield "stablehlo.mlir", source

    linalg = _lower_to_linalg(source, name, linalg_passes)
    yield "linalg.mlir", linalg

    require_mlir_tools("mlir-opt")
    loops = run_passes(linalg, loop_passes)
    yield "loops.mlir", loops

    return loops

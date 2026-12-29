# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Invoke the external LLVM tools used by the MLIR pipelines."""

import logging
import re
import shlex
import subprocess
from collections.abc import Sequence

logger = logging.getLogger(__name__)


def run_filter(command: Sequence[str], source: str) -> str:
    logger.info("%s", shlex.join(command))
    return subprocess.run(
        command, input=source, text=True, stdout=subprocess.PIPE, check=True
    ).stdout


def run_passes(source: str, passes: Sequence[str]) -> str:
    return run_filter(("mlir-opt", f"--pass-pipeline=builtin.module({','.join(passes)})"), source)


def require_mlir_tools(*tools: str) -> None:
    for tool in tools:
        version = subprocess.check_output([tool, "--version"], text=True)
        match = re.search(r"LLVM version (\d+)", version)

        if not match or int(match[1]) < 23:
            raise RuntimeError(
                f"MLIR lowering requires {tool} from LLVM 23 or newer. Found {version.strip()}"
            )

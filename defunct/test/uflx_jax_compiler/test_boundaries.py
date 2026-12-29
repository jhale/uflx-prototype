# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import ast
import subprocess
import sys
from importlib.util import resolve_name
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "src"
def imports_in(source, module, is_package=False, root=SOURCE):
    """Resolve static imports, including local and TYPE_CHECKING imports."""
    package = module if is_package else module.rpartition(".")[0]
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            origin = (
                resolve_name("." * node.level + (node.module or ""), package)
                if node.level
                else node.module
            )
            for name in node.names:
                candidate = f"{origin}.{name.name}"
                path = root.joinpath(*candidate.split("."))
                # `from package import submodule` imports the submodule, while
                # a function or class import belongs to its declaring module.
                yield candidate if path.is_dir() or path.with_suffix(".py").is_file() else origin


def imported(path, root=SOURCE):
    relative = path.relative_to(root).with_suffix("")
    parts = relative.parts[:-1] if path.name == "__init__.py" else relative.parts
    yield from imports_in(path.read_text(), ".".join(parts), path.name == "__init__.py", root)


def test_jax_compiler_imports_only_the_requested_backend():
    code = """
import sys
import uflx_jax_compiler

assert not any(name.startswith('uflx_jax_compiler.') for name in sys.modules)
assert 'jax' not in sys.modules

from uflx_jax_compiler.interpreter import trace

assert callable(trace)
assert 'uflx_jax_compiler.emitc' not in sys.modules
assert 'uflx_jax_compiler.ufcx' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_jax_evaluation_stays_independent_of_specializations_and_export():
    forbidden = (
        "uflx_jax_compiler._specializations",
        "uflx_jax_compiler.emitc",
        "uflx_jax_compiler.interpreter",
        "uflx_jax_compiler.ufcx",
    )
    for path in (SOURCE / "uflx_jax_compiler" / "_evaluation").rglob("*.py"):
        for module in imported(path):
            assert not any(module == m or module.startswith(m + ".") for m in forbidden), (
                path,
                module,
            )

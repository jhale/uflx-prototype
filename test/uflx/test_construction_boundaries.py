# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Keep core node construction behind its free functions.

This is a source convention check, not shape inference. It recognises imported
constructor names and module aliases, including relative imports. Dynamic
getattr, reassignment of constructors, and wildcard imports are not supported.
"""

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest

from uflx import nodes

CONCRETE = {name for name in nodes.__all__ if getattr(getattr(nodes, name), "__final__", False)}
# Each primitive constructor owns the corresponding class call. Some builders
# (e.g. gradient) instead pass a class to a shared lifting function.
BUILDERS = {
    "arithmetic": dict(
        add="Sum",
        multiply="Product",
        divide="Division",
        power="Power",
        absolute="Absolute",
        conjugate="Conjugate",
        square_root="SquareRoot",
        logarithm="Logarithm",
        less_than="LessThan",
        conditional="Conditional",
    ),
    "calculus": dict(
        coordinate="Coordinate", directional_derivative="DirectionalDerivative", integral="Integral"
    ),
    "domains": dict(
        disjoint_union="DisjointUnion",
        domain="Domain",
        facet="Domain",
        parametrised_domain="ParametrisedDomain",
    ),
    "forms": dict(variable="Variable", operator="Operator", apply_slots="Application"),
    "indices": dict(index="Index"),
    "literals": dict(boolean="Boolean", complex_literal="Complex", zero="Zero"),
    "maps": dict(
        cell_map="Inclusion",
        domain_map="DomainMap",
        pull_back="PullBack",
    ),
    "transformations": dict(
        reference_components="ReferenceValue",
        push_forward="PushForward",
    ),
    "spaces": dict(
        function_space="FunctionSpace",
        euclidean_space="EuclideanSpace",
        tensor_product_space="TensorProductSpace",
        conjugate_space="ConjugateSpace",
        linear_map_space="LinearMapSpace",
    ),
    "tensors": dict(
        tensor="Tensor",
        indexed="Indexed",
        component_tensor="ComponentTensor",
        index_sum="IndexSum",
        inverse="Inverse",
        determinant="Determinant",
    ),
}
ALLOWED = {
    (f"uflx._src.{module}", function, node)
    for module, builders in BUILDERS.items()
    for function, node in builders.items()
}
ALLOWED.add(("uflx._src.maps", "pull_back", "ReferenceValue"))
ALLOWED.update(("uflx._src.literals", "num", name) for name in ("Integer", "Float"))


def construction_calls(source, module):
    """Find direct node constructor calls, resolving import aliases."""
    calls = []

    class Visitor(ast.NodeVisitor):
        def __init__(self):
            self.imports = {}
            self.function = "<module>"

        def resolve(self, expression):
            if isinstance(expression, ast.Name):
                return self.imports.get(expression.id, expression.id)
            if isinstance(expression, ast.Attribute):
                return f"{self.resolve(expression.value)}.{expression.attr}"
            return ""

        def visit_Import(self, node):
            for name in node.names:
                self.imports[name.asname or name.name.split(".")[0]] = (
                    name.name if name.asname else name.name.split(".")[0]
                )

        def visit_ImportFrom(self, node):
            package = module.rpartition(".")[0]
            origin = (
                resolve_name("." * node.level + (node.module or ""), package)
                if node.level
                else node.module
            )
            for name in node.names:
                self.imports[name.asname or name.name] = f"{origin}.{name.name}"

        def visit_FunctionDef(self, node):
            imports, function = self.imports, self.function
            self.imports = imports.copy()
            if function == "<module>":
                self.function = node.name
            self.generic_visit(node)
            self.imports, self.function = imports, function

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Call(self, node):
            origin, _, name = self.resolve(node.func).rpartition(".")
            if name in CONCRETE and (
                origin in {"uflx.nodes", "uflx._src.nodes"}
                or origin.startswith("uflx._src.nodes.")
                or (not origin and module.startswith("uflx._src.nodes."))
            ):
                calls.append((self.function, name, node.lineno))
            self.generic_visit(node)

    Visitor().visit(ast.parse(source))
    return calls


def test_construction_boundaries():
    root = Path(__file__).resolve().parents[2]
    violations = []
    used = set()
    for folder in (root / "src", root / "examples"):
        for path in sorted(folder.rglob("*.py")):
            module = ".".join(path.relative_to(folder).with_suffix("").parts)
            for function, node, line in construction_calls(path.read_text(), module):
                key = (module, function, node)
                if key in ALLOWED:
                    used.add(key)
                else:
                    violations.append(f"{path.relative_to(root)}:{line}: direct {node}() call")
    assert not violations, "\n".join(violations)
    assert used == ALLOWED, "Remove unused construction exceptions"


@pytest.mark.parametrize(
    "source",
    [
        "from uflx.nodes import Product; Product(a, b)",
        "from uflx._src.nodes import Product as P; P(a, b)",
        "from uflx import nodes; nodes.Product(a, b)",
        "import uflx.nodes as n; n.Product(a, b)",
        "import uflx._src.nodes as n; n.Product(a, b)",
        "import uflx._src.nodes; uflx._src.nodes.Product(a, b)",
        "from ..nodes import Product; Product(a, b)",
        "from .. import nodes as n; n.Product(a, b)",
        "from ..nodes.arithmetic import Product as P; P(a, b)",
        "def f():\n    from ..nodes import Product as P\n    return P(a, b)",
    ],
)
def test_constructor_import_spellings(source):
    calls = construction_calls(source, "uflx._src.passes.example")
    assert len(calls) == 1
    assert calls[0][1] == "Product"


def test_patterns_and_free_functions_are_allowed():
    source = """
from uflx.arithmetic import multiply
from uflx.nodes import Product
match expression:
    case Product(a, b):
        result = multiply(a, b)
assert isinstance(result, Product)
"""
    assert construction_calls(source, "uflx._src.example") == []


def test_local_import_alias_does_not_leak():
    source = """
from uflx.arithmetic import multiply as operation
def f():
    from uflx.nodes import Product as operation
    return operation(a, b)
def g():
    return operation(a, b)
"""
    calls = construction_calls(source, "uflx._src.example")
    assert [(function, node) for function, node, _ in calls] == [("f", "Product")]


def test_each_concrete_node_is_checked():
    for node in CONCRETE:
        source = f"from uflx.nodes import {node}; {node}(operand)"
        assert construction_calls(source, "uflx._src.example") == [("<module>", node, 1)]

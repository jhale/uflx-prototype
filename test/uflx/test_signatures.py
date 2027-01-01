# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import ast
import inspect
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Literal, get_args, get_origin, get_overloads, get_type_hints

import pytest
from typing_extensions import Protocol

from uflx import (
    algorithms,
    arithmetic,
    binding,
    calculus,
    domains,
    extension,
    forms,
    geometry,
    nodes,
    optimisation,
    passes,
    protocols,
    spaces,
    tensors,
    types,
)
from uflx._src import extension as internal_extension

LANGUAGE_MODULES = (arithmetic, calculus, domains, forms, geometry, passes, spaces, tensors)


def specification_path() -> Path:
    if "UFLX_SPEC_PATH" in os.environ:
        return Path(os.environ["UFLX_SPEC_PATH"])
    workspace = Path(__file__).resolve().parents[3]
    for name in ("uflx-spec", "uflx"):
        path = workspace / name / "design" / "language.md"
        if path.is_file():
            return path
    pytest.skip("No sibling UFLx specification checkout found")


def spec_signatures(spec: Path):
    # Parse Python syntax so defaults, / and * survive the comparison.
    source = spec.read_text()
    chapters = re.findall(r"\]\((language/[^)]+\.md)\)", source)
    source += "\n" + "\n".join((spec.parent / chapter).read_text() for chapter in chapters)
    table = source.split("<!-- generated: free-functions", 1)[1]
    table = table.split("<!-- end generated: free-functions", 1)[0]
    rows = re.findall(r"\[`([a-z_]+)\(([^`]*)\)`", table)
    # Pass signatures have their own tables rather than the free-function appendix.
    rows += re.findall(r"^\| `((?:apply_|expand_)[a-z_]+)\(([^`]*)\)`", source, re.M)
    signatures = {}
    for name, args in rows:
        definition = ast.parse(f"def {name}({args}): pass").body[0]
        assert isinstance(definition, ast.FunctionDef)
        parameters = ast.unparse(definition.args)
        signatures.setdefault(name, set()).add(parameters)
    return signatures


def test_the_public_free_functions_take_the_parameters_of_the_specification():
    spec = spec_signatures(specification_path())
    functions = {}
    for module in LANGUAGE_MODULES:
        for name in module.__all__:
            obj = getattr(module, name)
            assert name not in functions
            functions[name] = obj
    assert set(functions) == set(spec)
    for name in spec:
        function = functions[name]
        signatures = [inspect.signature(f) for f in get_overloads(function) or [function]]
        parameters = set()
        for signature in signatures:
            params = list(signature.parameters.values())
            bare = inspect.Signature(p.replace(annotation=p.empty) for p in params)
            parameters.add(str(bare)[1:-1])
            positional = [None for p in params if p.kind == p.POSITIONAL_ONLY]
            keywords = {
                p.name: None for p in params if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
            }
            signature.bind(*positional, **keywords)
            inspect.signature(function).bind(*positional, **keywords)
        assert parameters == spec[name], name


def test_concrete_node_names_and_ordered_arguments_match_the_class_tables():
    spec = specification_path()
    chapters = re.findall(r"\]\((language/[^)]+\.md)\)", spec.read_text())
    specified = {}
    for chapter in chapters:
        if chapter == "language/extensions.md":
            continue
        source = (spec.parent / chapter).read_text()
        # A class table starts with its constructors, a separator, and its base class.
        headings = re.findall(r"^\| ([^|\n]+)\| *\|\n\|[^\n]+\n\| Extends\b", source, re.M)
        for heading in headings:
            for name, args in re.findall(r"`([A-Z]\w+)\(([^)`]*)\)`", heading):
                specified[name] = tuple(a.strip() for a in args.split(",") if a.strip())
    implemented = {
        name: cls.argument_names
        for name, cls in vars(nodes).items()
        if isinstance(cls, type) and getattr(cls, "__final__", False)
    }
    assert implemented == specified


def facade_declarations(source):
    """Read the facade's explicit imports and literal __all__ declaration."""
    tree = ast.parse(source)
    declarations = [
        n.value
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "__all__" for t in n.targets)
    ]
    assert len(declarations) == 1, "the facade needs one literal __all__ declaration"
    exports = ast.literal_eval(declarations[0])
    assert isinstance(exports, list) and all(isinstance(n, str) for n in exports)
    assert len(exports) == len(set(exports)), "duplicate __all__ entries"
    imports = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            assert all(n.name != "*" for n in node.names), "facade imports must be explicit"
            imports.extend(n.asname or n.name for n in node.names)
        elif isinstance(node, ast.Import):
            imports.extend(n.asname or n.name.split(".")[0] for n in node.names)
    public_imports = [n for n in imports if not n.startswith("_")]
    assert len(public_imports) == len(set(public_imports)), "duplicate facade bindings"
    assert set(exports) == set(public_imports), "__all__ must match the explicit public imports"
    return set(exports)


@pytest.mark.parametrize(
    "module",
    [
        *LANGUAGE_MODULES,
        algorithms,
        binding,
        optimisation,
        nodes,
        types,
        protocols,
        extension,
        internal_extension,
    ],
)
def test_facade_imports_match_its_declared_exports(module):
    path = Path(module.__file__)
    assert facade_declarations(path.read_text()) == set(module.__all__)


def test_graph_operations_have_distinct_public_and_internal_interfaces():
    assert set(algorithms.__all__) == {"walk", "analyse", "bottom_up", "rewrite", "top_down"}
    assert set(binding.__all__) == {
        "free_variables",
        "occurs",
        "open_scope",
        "occurs_in_values",
        "replace",
        "value_substitution",
    }
    assert set(optimisation.__all__) == {
        "check_multilinear",
        "extract_blocks",
        "group_reductions",
        "lower_optimised",
        "optimise",
        "reduce_tensors",
        "simplify",
    }
    modules = (algorithms, binding, optimisation, internal_extension)
    functions = [getattr(module, name) for module in modules for name in module.__all__]
    assert len(functions) == len(set(functions))


def test_nodes_types_and_protocols_have_disjoint_exports():
    names = [name for module in (nodes, types, protocols) for name in module.__all__]
    assert len(names) == len(set(names))
    for name in nodes.__all__:
        if name[0].isupper():
            assert issubclass(getattr(nodes, name), nodes.Base), name
    for name in protocols.__all__:
        assert Protocol in getattr(protocols, name).__bases__, name
        assert not name.startswith("Abstract")
    for name in types.__all__:
        obj = getattr(types, name)
        assert not inspect.isroutine(obj), name
        if inspect.isclass(obj):
            assert Protocol not in obj.__bases__, name
            assert not issubclass(obj, nodes.Base), name


def test_spaces_and_forms_have_distinct_public_interfaces():
    assert set(forms.__all__) == {
        "variable",
        "operator",
        "apply",
        "compose",
        "as_operator",
        "inverse",
    }
    assert set(spaces.__all__) == {
        "euclidean_space",
        "function_space",
        "image",
        "linear_map_space",
        "tensor_product_space",
        "dual_space",
        "conjugate_space",
        "expansion",
        "transport",
    }


def test_annotations_across_public_namespaces_resolve_at_runtime():
    assert get_type_hints(spaces.euclidean_space)["return"] is nodes.EuclideanSpace
    assert get_type_hints(spaces.function_space)["return"] is nodes.FunctionSpace
    assert get_type_hints(spaces.linear_map_space)["return"] is nodes.LinearMapSpace
    assert get_type_hints(spaces.transport)["return"] == (
        tuple[nodes.AbstractSpace, types.TransformationLaw] | None
    )
    assert get_type_hints(forms.operator)["return"] is nodes.Operator
    assert get_type_hints(get_overloads(forms.variable)[0])["return"] is nodes.Variable
    single, grouped = get_args(get_type_hints(forms.variable)["return"])
    assert single is nodes.Variable
    assert get_origin(grouped) is tuple
    assert (
        get_type_hints(nodes.AbstractExpression.scalar_type.fget)["return"]
        == types.ExpressionScalarType
    )
    assert (
        get_type_hints(domains.disjoint_union)["return"]
        == nodes.AbstractReferenceCell | nodes.DisjointUnion
    )


def test_extension_signatures_expose_callbacks_and_variance_choices():
    rule = get_type_hints(protocols.SupportsForwardDerivative.forward_derivative)
    assert rule["at"] == rule["d"] == Callable[[nodes.AbstractExpression], nodes.AbstractExpression]
    assert rule["depends"] == Callable[[nodes.AbstractExpression], bool]
    pullback = inspect.signature(protocols.SupportsPullback.expand_pullback)
    assert tuple(pullback.parameters) == ("self", "mapping")
    law = get_type_hints(geometry.transformation_law)
    assert law["variances"] == tuple[Literal["covariant", "contravariant"], ...]


def test_values_have_no_transport():
    assert spaces.transport(spaces.euclidean_space(2)) is None


@pytest.mark.parametrize(
    "source",
    [
        "from ._src.forms import operator; __all__ = ['operator', 'operator']",
        "from ._src.forms import operator; __all__ = []",
        "from ._src.forms import operator; __all__ = ['operator', 'variable']",
        "from ._src.forms import *; __all__ = ['operator']",
        (
            "from ._src.forms import operator; from ._src.forms import variable as operator; "
            "__all__ = ['operator']"
        ),
    ],
)
def test_facade_check_rejects_inconsistent_exports(source):
    with pytest.raises(AssertionError):
        facade_declarations(source)

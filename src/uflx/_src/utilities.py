# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Inspect UFLx expressions."""

from collections import Counter
from collections.abc import Callable
from functools import singledispatch
from itertools import chain, count
from typing import TypeVar

from . import nodes
from .algorithms.traversal import walk, walk_graph
from .nodes.base import construction_field
from .nodes.structure import nodes_in, value_operands


def labels(expression: nodes.AbstractExpression) -> dict[nodes.AbstractExpression, str]:
    """Return the labels used by the graph printer, including unused bound variables."""
    order = tuple(walk(expression))

    # Reserve free names before assigning names to opened binders.
    used = {
        node.label
        for node in order
        if isinstance(node, nodes.Variable) and isinstance(node.label, str)
    }
    used.update(i.label for i, _ in expression.free_indices if isinstance(i.label, str))

    bound = {variable for node in order if node.binding_fields for variable in node.bound()}
    arguments = (f"v{n}" for n in count())
    coefficients = (f"w{n}" for n in count())
    spaces = (f"V{n}" for n in count())
    constants = (f"C{n}" for n in count())
    indices = chain("ijklmn", (f"i{n}" for n in count()))
    names: dict[nodes.Base, str] = {}

    def inline(item: object) -> str:
        match item:
            case tuple():
                return "(" + ", ".join(map(inline, item)) + ")"

            case nodes.Variable(label=str(name)) | nodes.Index(label=str(name)):
                return name

            case nodes.Variable():
                candidates = arguments if item in bound else coefficients

            case nodes.Index():
                candidates = indices

            case nodes.EuclideanSpace():
                return "EuclideanSpace"

            case nodes.AbstractSpace():
                candidates = spaces

            case nodes.Conjugate():
                return f"conj({inline(item.operand)})"

            case nodes.Domain():
                return inline(item.label)

            case nodes.Base():
                return type(item).__name__

            case _:
                return str(item)

        if item not in names:
            names[item] = next(name for name in candidates if name not in used)
            used.add(names[item])

        return names[item]

    def label(node: nodes.AbstractExpression) -> str:
        if node.is_terminal:
            match node:
                case nodes.Variable():
                    return inline(node)

                case nodes.Integer() | nodes.Float() | nodes.Boolean():
                    return str(node.value)

                case nodes.Complex():
                    return str(complex(node.real.value, node.imag.value))

                case nodes.Zero():
                    return "0"

                case nodes.AbstractExpression(data=bytes() | str()):
                    constant = next(name for name in constants if name not in used)
                    shape = "\N{MULTIPLICATION SIGN}".join(map(str, node.value_shape)) or "()"
                    return f"{type(node).__name__}({constant}, {shape})"

        name = type(node).__name__
        annotations = []

        for field in node.construction_fields:
            if field in node.value_fields:
                continue

            if field in node.binding_fields:
                bindings = construction_field(node, field)
                name += inline(bindings if isinstance(bindings, tuple) else (bindings,))
                continue

            # Omit private metadata and dense literal payloads.
            if field.name.startswith("_") or field.name == "data":
                continue

            item = construction_field(node, field)
            if isinstance(node, nodes.Operator) and field.name == "target":
                if item != ():
                    name += f" → {inline(item)}"

                continue

            if field.name == "indices" and isinstance(item, tuple):
                name += f"[{', '.join(map(inline, item))}]"
            elif field not in node.labels or isinstance(item, str):
                annotations.append(inline(item))

        return name + (f"({', '.join(annotations)})" if annotations else "")

    result = {node: label(node) for node in order}
    for variable in bound:
        if isinstance(variable, nodes.Variable) and variable not in result:
            result[variable] = inline(variable)

    return result


@singledispatch
def space_label(space: nodes.AbstractSpace) -> str:
    """Label a space node. Extensions can register their own leaf labels."""
    match space:
        case nodes.EuclideanSpace():
            return f"EuclideanSpace({', '.join(map(str, space.value_shape))})"

        case nodes.Image(expansion=nodes.Operator(target=nodes.FunctionSpace(label=str(name)))):
            return f"Image({name})"

        case nodes.Image(domain=nodes.Domain(label=str(name))):
            return f"Image(on {name})"

        case nodes.FunctionSpace(label=(), domain=nodes.Domain(label=str(name))):
            return f"FunctionSpace(on {name})"

        case nodes.FunctionSpace(label=str(name) | (str(name), _)):
            return f"FunctionSpace({name})"

        case _:
            return type(space).__name__


def _subspaces(space: nodes.AbstractSpace) -> tuple[nodes.AbstractSpace, ...]:
    if isinstance(space, nodes.Image):
        from .nodes.arguments import argument_leaves

        return argument_leaves(space.expansion.argument_spaces[0])

    return tuple(
        s for s in nodes_in(space, space.construction_fields) if isinstance(s, nodes.AbstractSpace)
    )


def tree(expression: nodes.AbstractExpression | nodes.AbstractSpace) -> str:
    """Render value operands or subspaces, numbering shared subtrees on first occurrence."""
    if isinstance(expression, nodes.AbstractSpace):
        names = {s: space_label(s) for s in walk_graph((expression,), _subspaces)}
        return _render(expression, names, _subspaces)

    return _render(expression, labels(expression), value_operands)


_Node = TypeVar("_Node", bound=nodes.Base)


def _render(
    root: _Node, names: dict[_Node, str], operands: Callable[[_Node], tuple[_Node, ...]]
) -> str:
    uses = Counter(child for node in names for child in operands(node))
    references: dict[_Node, int] = {}
    lines = []
    pending = [(root, "", "")]

    while pending:
        node, prefix, branch = pending.pop()
        if node in references:
            lines.append(f"{prefix}{branch}↳ #{references[node]}")
            continue

        children = operands(node)
        label = names[node]
        if children and uses[node] > 1:
            references[node] = len(references) + 1
            label += f" #{references[node]}"

        lines.append(prefix + branch + label)

        if branch:
            prefix += "    " if branch == "└── " else "│   "

        for position, child in enumerate(reversed(children)):
            pending.append((child, prefix, "└── " if position == 0 else "├── "))

    return "\n".join(lines)

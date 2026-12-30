# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Inspect UFLx expressions."""

from itertools import chain, count

from . import nodes
from .algorithms.traversal import walk
from .nodes.base import construction_field
from .nodes.structure import value_operands


def _labels(expression: nodes.AbstractExpression) -> dict[nodes.AbstractExpression, str]:
    """Label each distinct node in declaration order."""
    order = tuple(walk(expression))

    # Reserve free names before assigning names to opened binders.
    used = {
        node.label
        for node in order
        if isinstance(node, nodes.Function) and isinstance(node.label, str)
    }
    used.update(i.label for i, _ in expression.free_indices if isinstance(i.label, str))

    functions = (f"v{n}" for n in count())
    indices = chain("ijklmn", (f"i{n}" for n in count()))
    names: dict[nodes.Base, str] = {}

    def inline(item: object) -> str:
        match item:
            case tuple():
                return "(" + ", ".join(map(inline, item)) + ")"

            case nodes.Function() | nodes.Index():
                if isinstance(item.label, str):
                    return item.label

                if item not in names:
                    candidates = indices if isinstance(item, nodes.Index) else functions
                    names[item] = next(name for name in candidates if name not in used)
                    used.add(names[item])

                return names[item]

            case nodes.Conjugate():
                return f"conj({inline(item.operand)})"

            case nodes.Domain():
                return inline(item.label)

            case nodes.Base():
                return type(item).__name__

        return str(item)

    def label(node: nodes.AbstractExpression) -> str:
        if node.is_terminal:
            match node:
                case nodes.Function():
                    return inline(node)

                case nodes.Integer() | nodes.Float() | nodes.Boolean():
                    return str(node.value)

                case nodes.Complex():
                    return str(complex(node.real.value, node.imag.value))

                case nodes.Zero():
                    return "0"

        name = type(node).__name__
        annotations = []

        for field in node.construction_fields:
            if field in node.value_fields:
                continue

            if field in node.binding_fields:
                bindings = construction_field(node, field)
                name += inline(bindings if isinstance(bindings, tuple) else (bindings,))
                continue

            # Omit private metadata, dense literal payloads and function spaces.
            if field.name.startswith("_") or field.name == "data":
                continue

            item = construction_field(node, field)
            if isinstance(item, nodes.AbstractSpace):
                continue

            if field.name == "indices" and isinstance(item, tuple):
                name += f"[{', '.join(map(inline, item))}]"
            elif field not in node.labels or isinstance(item, str):
                annotations.append(inline(item))

        return name + (f"({', '.join(annotations)})" if annotations else "")

    return {node: label(node) for node in order}


def tree(expression: nodes.AbstractExpression) -> str:
    """Render the value operands as a tree, expanding repeated occurrences."""
    labels = _labels(expression)
    lines = []
    pending = [(expression, "", "")]

    while pending:
        node, prefix, branch = pending.pop()
        lines.append(prefix + branch + labels[node])

        if branch:
            prefix += "    " if branch == "└── " else "│   "

        children = value_operands(node)
        for position, child in enumerate(reversed(children)):
            pending.append((child, prefix, "└── " if position == 0 else "├── "))

    return "\n".join(lines)

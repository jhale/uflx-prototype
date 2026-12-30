# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Inspect UFLx expressions."""

from collections import Counter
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

            case nodes.Function(label=str(name)) | nodes.Index(label=str(name)):
                return name

            case nodes.Function():
                candidates = arguments if item in bound else coefficients

            case nodes.Index():
                candidates = indices

            case nodes.ValueSpace():
                return "ValueSpace"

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
                case nodes.Function():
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
            if field.name == "indices" and isinstance(item, tuple):
                name += f"[{', '.join(map(inline, item))}]"
            elif field not in node.labels or isinstance(item, str):
                annotations.append(inline(item))

        return name + (f"({', '.join(annotations)})" if annotations else "")

    return {node: label(node) for node in order}


def tree(expression: nodes.AbstractExpression) -> str:
    """Render value operands, numbering shared subtrees on first occurrence."""
    labels = _labels(expression)
    uses = Counter(child for node in labels for child in value_operands(node))
    references: dict[nodes.AbstractExpression, int] = {}
    lines = []
    pending = [(expression, "", "")]

    while pending:
        node, prefix, branch = pending.pop()
        if node in references:
            lines.append(f"{prefix}{branch}↳ #{references[node]}")
            continue

        children = value_operands(node)
        label = labels[node]
        if children and uses[node] > 1:
            references[node] = len(references) + 1
            label += f" #{references[node]}"

        lines.append(prefix + branch + label)

        if branch:
            prefix += "    " if branch == "└── " else "│   "

        for position, child in enumerate(reversed(children)):
            pending.append((child, prefix, "└── " if position == 0 else "├── "))

    return "\n".join(lines)

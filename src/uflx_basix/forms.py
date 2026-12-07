# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Bind cell-local axes of a lowered Basix form."""

from uflx.algorithms import occurs, substitute_values
from uflx.forms import form, function
from uflx.geometry import pull_back
from uflx.nodes import (
    AbstractExpression,
    AbstractTopology,
    Conjugate,
    Form,
    Function,
    ReferenceValue,
    Zero,
)
from uflx.passes import apply_gradients

from .spaces import as_basix_space


def cell_form(
    expression: AbstractExpression, arguments: tuple[tuple[Function | Conjugate, int], ...]
) -> Form:
    """Bind (field, cell slot) pairs in axis order after lowering to reference cells.

    Each axis spans the selected cell's reference DOFs. The corresponding field
    and all its derivatives vanish on every other cell. Geometry and side maps
    are already explicit in the lowered expression.
    """
    replacements = {}
    local_arguments = []
    fields = set()
    for entry, slot in arguments:
        field = entry.operand if isinstance(entry, Conjugate) else entry
        if not isinstance(field, Function) or field in fields:
            raise ValueError("each cell argument must select a distinct function")
        fields.add(field)
        space = as_basix_space(field.space)
        if space is None or not isinstance(space.domain, AbstractTopology):
            raise TypeError("cell arguments require a Basix space on a topology or mesh")

        local = function(space[slot], ("uflx_basix.cell_argument", field, slot))
        local_arguments.append(Conjugate(local) if isinstance(entry, Conjugate) else local)
        reference = (
            ReferenceValue(field, field.mapped_space) if field.mapped_space is not None else field
        )
        zero = Zero(reference.value_shape, (), (), reference.scalar_type)
        for j in range(len(space.domain.cell_types)):
            replacements[pull_back(reference, space.domain[j])] = local if j == slot else zero

    body = substitute_values(expression, replacements)
    if any(occurs(field, body) for field in fields):
        raise ValueError("lower cell argument uses to reference-cell pullbacks before binding")
    return form(apply_gradients(body), tuple(local_arguments))

# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, final

from typing_extensions import override

from . import scalar_types
from .base import binding, bound_body, operand, template, value
from .caching import cached
from .expressions import AbstractExpression, common_operand_domain
from .indices import AbstractExtent, Index
from .scalar_types import common_scalar_type, numerical_type

if TYPE_CHECKING:
    from .. import types
    from .maps import DomainMap, Inclusion


@final
class Tensor(AbstractExpression):
    identifier = "uflx.Tensor"
    is_pointwise = True
    domain = property(common_operand_domain)

    entries: tuple[AbstractExpression, ...] = value()
    linear_in = ((entries,),)

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return (len(self.entries), *self.entries[0].value_shape)

    @property
    @cached
    def scalar_type(self) -> scalar_types.ExpressionScalarType:
        return common_scalar_type(*self.entries)

    @override
    def _validate(self) -> None:
        if self.entries == ():
            raise ValueError("tensor entries must be nonempty")

        if any(f.value_shape != self.entries[0].value_shape for f in self.entries):
            raise ValueError("tensor entry types differ")


@final
class Indexed(AbstractExpression):
    """A scalar component selected by a nonempty tuple of indices."""

    identifier = "uflx.Indexed"
    is_pointwise = True
    domain = property(common_operand_domain)

    expression: AbstractExpression = value()
    indices: tuple[types.IndexEntry, ...] = operand()
    linear_in = ((expression,),)

    @property
    def value_shape(self) -> tuple[()]:
        return ()

    @property
    @override
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        from .validation import index_entry_free_indices, merge_indices

        return merge_indices(
            self.expression.free_indices,
            index_entry_free_indices(self.expression.value_shape, self.indices),
        )

    @property
    @cached
    def scalar_type(self) -> scalar_types.ExpressionScalarType:
        return self.expression.scalar_type

    @override
    def _validate(self) -> None:
        if self.indices == ():
            raise ValueError("Indexed requires nonempty entries")

        _ = self.free_indices


@final
class ComponentTensor(AbstractExpression):
    """Build value axes from free indices or repeat a scalar along explicit extents."""

    identifier = "uflx.ComponentTensor"
    is_pointwise = True
    domain = property(common_operand_domain)

    _body: AbstractExpression = bound_body()
    _axes: tuple[Index | int | AbstractExtent, ...] = binding()
    linear_in = ((_body,),)

    @property
    @cached
    def opened(self) -> types.OpenAxes:
        from .. import types

        return types.OpenAxes._make(self._scope_values())

    @property
    @cached
    def extents(self) -> tuple[types.Extent, ...]:
        return _axis_extents(self.canonical)

    @property
    def canonical(self) -> types.OpenAxes:
        """Inspect the stored scope. Its slots are meaningful only within this binder."""
        return template(self).opened

    @override
    def bound(self) -> tuple[Index, ...]:
        return self.opened.indices

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self.extents

    @property
    @override
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return tuple((i, n) for i, n in self._body.free_indices if i not in self.opened.indices)

    @property
    @cached
    def scalar_type(self) -> scalar_types.ExpressionScalarType:
        return self._body.scalar_type

    @override
    def _validate(self) -> None:
        if self._body.value_shape != ():
            raise ValueError("component tensor requires a scalar")

        _ = self.free_indices, self.value_shape


@final
class IndexSum(AbstractExpression):
    """Sum over independent zero-based ranges, in declaration order."""

    identifier = "uflx.IndexSum"
    is_pointwise = True
    domain = property(common_operand_domain)

    _body: AbstractExpression = bound_body()
    _axes: tuple[Index | int | AbstractExtent, ...] = binding()
    linear_in = ((_body,),)

    def expand_pullback(
        self, mapping: DomainMap | Inclusion
    ) -> tuple[AbstractExpression, types.TransformationLaw] | None:
        from ..rules.coordinates import dual_pairing
        from ..transformations import is_physical_cell

        return dual_pairing(self, mapping) if is_physical_cell(mapping) else None

    @property
    @cached
    def opened(self) -> types.OpenAxes:
        from .. import types

        return types.OpenAxes._make(self._scope_values())

    @property
    @cached
    def extents(self) -> tuple[types.Extent, ...]:
        return _axis_extents(self.canonical)

    @property
    def canonical(self) -> types.OpenAxes:
        """Inspect the stored scope. Its slots are meaningful only within this binder."""
        return template(self).opened

    @override
    def bound(self) -> tuple[Index, ...]:
        return self.opened.indices

    @property
    @override
    @cached
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        return tuple((i, n) for i, n in self._body.free_indices if i not in self.opened.indices)

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return self._body.value_shape

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(self._body.scalar_type)

    @override
    def _validate(self) -> None:
        _ = self.extents, self.free_indices, self.value_shape


@final
class Inverse(AbstractExpression):
    identifier = "uflx.Inverse"
    is_pointwise = True
    domain = property(common_operand_domain)

    matrix: AbstractExpression = value()

    def forward_derivative(
        self,
        at: Callable[[AbstractExpression], AbstractExpression],
        d: Callable[[AbstractExpression], AbstractExpression],
        _depends: Callable[[AbstractExpression], bool],
    ) -> AbstractExpression:
        from ..tensors import inverse, transpose

        matrix = at(self.matrix)
        matrix_derivative = d(self.matrix)
        inv = inverse(matrix)
        inverse_derivative = -(inv @ matrix_derivative @ inv)

        if matrix.value_shape[0] == matrix.value_shape[1]:
            return inverse_derivative

        # Full-column-rank pseudoinverse.
        transposed_derivative = transpose(matrix_derivative)
        correction = transposed_derivative - transposed_derivative @ matrix @ inv

        return inverse_derivative + inv @ transpose(inv) @ correction

    @property
    @cached
    def value_shape(self) -> tuple[int | AbstractExtent, ...]:
        return tuple(reversed(self.matrix.value_shape))

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(self.matrix.scalar_type)

    @override
    def _validate(self) -> None:
        _matrix_operand(self.matrix, rectangular=True)


@final
class Determinant(AbstractExpression):
    identifier = "uflx.Determinant"
    is_pointwise = True
    domain = property(common_operand_domain)

    matrix: AbstractExpression = value()

    @property
    def value_shape(self) -> tuple[()]:
        return ()

    def forward_derivative(
        self,
        at: Callable[[AbstractExpression], AbstractExpression],
        d: Callable[[AbstractExpression], AbstractExpression],
        _depends: Callable[[AbstractExpression], bool],
    ) -> AbstractExpression:
        from ..algorithms.completion import zero_like
        from ..arithmetic import total
        from ..tensors import determinant, tensor

        n = self.matrix.value_shape[0]
        assert isinstance(n, int)

        if n == 0:
            return zero_like(self, self.argument_spaces)

        matrix_derivative = d(self.matrix)

        if n == 1:
            return matrix_derivative[0, 0]

        matrix = at(self.matrix)
        rows = tuple(matrix[r] for r in range(n))

        # Row multilinearity holds even at singular matrices.
        return total(
            determinant(tensor((*rows[:r], matrix_derivative[r], *rows[r + 1 :]))) for r in range(n)
        )

    @property
    @cached
    def scalar_type(self) -> scalar_types.NumericalScalarType:
        return numerical_type(self.matrix.scalar_type)

    @override
    def _validate(self) -> None:
        _matrix_operand(self.matrix)


def _axis_extents(view: types.OpenAxes) -> tuple[types.Extent, ...]:
    from .validation import extent

    if view.axes == () or len(set(view.indices)) != len(view.indices):
        raise ValueError("bound indices must be nonempty and distinct")

    free = dict(view.body.free_indices)
    sizes = []
    for axis in view.axes:
        if isinstance(axis, Index):
            if axis not in free:
                raise ValueError("bound index is not free")

            sizes.append(free[axis])
        else:
            if not isinstance(axis, int | AbstractExtent):
                raise TypeError("expected an index or repetition extent")

            extent(axis)
            sizes.append(axis)

    return tuple(sizes)


def _matrix_operand(f: AbstractExpression, rectangular: bool = False) -> None:
    if f.argument_spaces != ():
        raise ValueError("nonlinear operand has argument spaces")

    if len(f.value_shape) != 2:
        raise ValueError("matrix operand must have rank two")

    a, b = f.value_shape
    if type(a) is not int or type(b) is not int:
        raise ValueError("matrix dimensions must be fixed integers")

    if a != b and (not rectangular or b >= a or f.scalar_type != "real"):
        raise ValueError("matrix dimensions or scalar type are invalid")

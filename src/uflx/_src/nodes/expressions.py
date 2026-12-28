# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Expression static types, validation and Python operator syntax."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import Field
from typing import TYPE_CHECKING, ClassVar, Generic, Literal, Never, Self, cast

import numpy as np
from ml_dtypes import finfo
from typing_extensions import TypeVar, override

from . import scalar_types
from .arguments import argument_leaves, argument_members, binding_name
from .base import Base, bound_body, construction_field
from .caching import cached
from .scalar_types import dtype_kind

if TYPE_CHECKING:
    from types import EllipsisType
    from typing import TypeAlias

    from .. import types
    from .arithmetic import Absolute, Conjugate, Division, Power, Product, Sum
    from .forms import Function
    from .indices import AbstractExtent, Index
    from .spaces import AbstractSpace
    from .structure import ArgumentBlock

    BindingEntry: TypeAlias = types.Argument[Function | Conjugate] | Index


class AbstractExpression(Base, ABC):
    is_terminal: ClassVar[bool]
    # Whether the result depends only on the operands' values at the current point.
    is_pointwise: ClassVar[bool]
    requires_matching_domains: ClassVar[bool]

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)

        # A node declares its own identifier when it becomes constructible.
        if "identifier" in vars(cls):
            from .structure import validate_blocks

            if isinstance(cls.linear_in, tuple):
                validate_blocks("linear_in", cls.linear_in, cls.value_fields)

            for name in ("is_terminal", "is_pointwise", "requires_matching_domains"):
                if type(getattr(cls, name, None)) is not bool:
                    raise TypeError(
                        f"{cls.__name__} must declare or inherit {name} as True or False"
                    )

    def __post_init__(self) -> None:
        from .structure import common_operand_domain, operand_indices, validate_blocks

        super().__post_init__()
        if self.is_terminal and self.value_fields != ():
            raise ValueError("a terminal has no value operands")

        # An extension may compute its groups from the instance.
        if not isinstance(type(self).linear_in, tuple):
            validate_blocks("linear_in", self.linear_in, self.value_fields)

        _ = self.dtype
        _ = operand_indices(self)
        spaces = self.argument_spaces

        if self.scalar_type == "boolean" and spaces != ():
            raise ValueError("Boolean expressions cannot take arguments")

        if self.requires_matching_domains:
            _ = common_operand_domain(self)

    @property
    @abstractmethod
    def value_shape(self) -> tuple[int | AbstractExtent, ...]: ...

    @property
    def free_indices(self) -> tuple[tuple[Index, int | AbstractExtent], ...]:
        """Collect indices from the value operands in order of first occurrence."""
        from .structure import operand_indices

        return operand_indices(self)

    def arguments_from(self, *fields: Field[types.Construction]) -> tuple[ArgumentBlock, ...]:
        """Share one argument list across the selected value fields."""
        from .structure import ArgumentBlock, expressions_in, value_operands

        if fields == self.value_fields:
            operands = value_operands(self)
        else:
            if not set(fields) <= set(self.value_fields):
                raise ValueError("arguments_from requires value fields")

            operands = expressions_in(self, fields)

        if operands == ():
            return ()

        spaces = operands[0].argument_spaces
        if any(other.argument_spaces != spaces for other in operands[1:]):
            raise ValueError(f"{type(self).__name__} operands must have the same argument spaces")

        return (ArgumentBlock(fields, spaces),)

    def argument_blocks(self) -> tuple[ArgumentBlock, ...]:
        """Concatenate independent bindings in the order of application."""
        # validate_blocks has checked membership in value_fields.
        groups = cast("tuple[tuple[Field[types.Construction], ...], ...]", self.linear_in)
        if groups == ():
            # Sharing a signature by default makes no claim about differentiability.
            return self.arguments_from(*self.value_fields)

        return tuple(block for fields in groups for block in self.arguments_from(*fields))

    @property
    @cached
    def argument_spaces(self) -> tuple[types.Argument[AbstractSpace], ...]:
        from .structure import argument_bindings

        return tuple(space for block in argument_bindings(self) for space in block.spaces)

    @property
    @abstractmethod
    def domain(self) -> types.FieldDomain | None: ...

    @property
    @abstractmethod
    def scalar_type(self) -> scalar_types.ExpressionScalarType: ...

    @property
    @cached
    def dtype(self) -> np.dtype | None:
        """Exact element type when prescribed by an operand; otherwise backend-resolved."""
        if self.is_terminal:
            return None

        from .logic import Conditional, LessThan
        from .structure import dtype_operands

        if isinstance(self, LessThan):
            return np.dtype("bool")

        dtypes = {v.dtype for v in dtype_operands(self)}
        if dtypes == {None}:
            return None

        from .arithmetic import (
            Absolute,
            Division,
            ImaginaryPart,
            Logarithm,
            Power,
            Product,
            RealPart,
            SquareRoot,
            Sum,
        )
        from .tensors import Determinant, Inverse

        if (
            isinstance(self, Conditional)
            and self.true_value.scalar_type != self.false_value.scalar_type
        ):
            # Promote the selected real value to complex using the backend's precision rules.
            return None

        if isinstance(self, (Sum, Product, Division, Power)) and len(dtypes) > 1:
            # The backend promotes the operands, including weak numerical literals.
            return None

        dtypes.discard(None)

        if len(dtypes) > 1:
            raise TypeError(f"{type(self).__name__} requires matching dtypes, got {dtypes}")

        dtype = next(iter(dtypes), None)
        if dtype is None:
            return None

        kind = dtype_kind(dtype)
        if isinstance(self, Division) and kind in "iu":
            return None

        if isinstance(self, (RealPart, ImaginaryPart, Absolute)) and kind == "c":
            return finfo(dtype).dtype

        if kind in "iu" and isinstance(self, (SquareRoot, Logarithm, Determinant, Inverse)):
            raise TypeError(f"{type(self).__name__} requires a floating dtype")

        return dtype

    # The free functions import the nodes, so each overload imports its free function locally.
    def __add__(self, other: AbstractExpression) -> Sum:
        from ..arithmetic import add

        if not isinstance(other, AbstractExpression):
            return NotImplemented

        return add(self, other)

    def __radd__(self, other: Literal[0]) -> Self:
        """Accept Python sum's initial integer zero without adding a symbolic node."""
        if type(other) is int and other == 0:
            return self

        return NotImplemented

    def __sub__(self, other: AbstractExpression) -> Sum:
        from ..arithmetic import subtract

        if not isinstance(other, AbstractExpression):
            return NotImplemented

        return subtract(self, other)

    def __mul__(self, other: AbstractExpression) -> Product:
        from ..arithmetic import multiply

        if not isinstance(other, AbstractExpression):
            return NotImplemented

        return multiply(self, other)

    def __truediv__(self, other: AbstractExpression) -> Division:
        from ..arithmetic import divide

        if not isinstance(other, AbstractExpression):
            return NotImplemented

        return divide(self, other)

    def __pow__(self, other: AbstractExpression) -> Power:
        from ..arithmetic import power

        if not isinstance(other, AbstractExpression):
            return NotImplemented

        return power(self, other)

    def __matmul__(self, other: AbstractExpression) -> AbstractExpression:
        from ..tensors import matrix_product

        if not isinstance(other, AbstractExpression):
            return NotImplemented

        return matrix_product(self, other)

    def __neg__(self) -> Product:
        from ..arithmetic import negate

        return negate(self)

    def __abs__(self) -> Absolute:
        from ..arithmetic import absolute

        return absolute(self)

    def __getitem__(
        self, entries: types.IndexEntry | EllipsisType | tuple[types.IndexEntry | EllipsisType, ...]
    ) -> AbstractExpression:
        from ..tensors import component

        return component(self, *argument_members(entries))

    def __iter__(self) -> Never:
        raise TypeError(f"{type(self).__name__} is not iterable")

    def __bool__(self) -> Never:
        raise TypeError("symbolic expressions have no Python truth value")


class Terminal(AbstractExpression, ABC):
    """A leaf of the value traversal. Its static type is supplied explicitly."""

    is_terminal = True
    is_pointwise = False
    requires_matching_domains = False


class Pointwise(AbstractExpression, ABC):
    """A pointwise operation on values sharing a common domain."""

    is_terminal = False
    is_pointwise = True
    requires_matching_domains = True

    @property
    def domain(self) -> types.FieldDomain | None:
        from .structure import common_operand_domain

        return common_operand_domain(self)


_Name = TypeVar("_Name", bound="Function | Index", default="Function | Index")


class BindingExpression(AbstractExpression, Generic[_Name], ABC):
    """Bind the declared functions or indices in the expression body."""

    @classmethod
    @override
    def _binding_scope(cls) -> tuple[Field[types.Construction], ...]:
        bodies = tuple(f for f in cls.value_fields if bound_body in f.metadata)
        if len(bodies) != 1:
            raise ValueError(f"{cls.__name__} requires exactly one bound_body() field")

        if cls.binding_fields == ():
            raise ValueError(f"{cls.__name__} requires at least one binding() field")

        return (*bodies, *cls.binding_fields)

    @property
    @cached
    def opened(self) -> tuple[types.Construction, ...]:
        """The body and declarations shared by all reads during traversal."""
        return self._scope_values()

    def binding_entries(self) -> tuple[BindingEntry, ...]:
        """Outer declarations in order, preserving grouped form entries."""
        entries: list[BindingEntry] = []
        for field in self.binding_fields:
            value = cast(
                "BindingEntry | tuple[BindingEntry, ...]",
                construction_field(self, field),
            )
            entries.extend(value if isinstance(value, tuple) else (value,))

        return tuple(entries)

    @override
    def bound(self) -> tuple[_Name, ...]:
        names = (
            binding_name(member)
            for entry in self.binding_entries()
            for member in argument_leaves(entry)
        )

        return cast("tuple[_Name, ...]", tuple(names))

# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Expression static types, validation and Python operator syntax."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar, Generic, Never, cast

import numpy as np
from ml_dtypes import finfo
from typing_extensions import TypeVar, override

from ..typing import ExpressionScalarType
from .arguments import argument_leaves, argument_members, binding_name
from .base import Base, construction_field
from .caching import cached
from .scalar_types import ScalarType, dtype_kind

if TYPE_CHECKING:
    from types import EllipsisType

    from ..typing.nodes import ArgumentSpaces, BindingEntry, IndexEntry
    from .arithmetic import Absolute, Division, Power, Product, Sum
    from .domains import FieldDomain
    from .forms import Function
    from .indices import AbstractExtent, Index
    from .structure import ArgumentBlock


class AbstractExpression(Base, ABC):
    is_terminal: ClassVar[bool]
    # Whether the result depends only on the operands' values at the current point.
    is_pointwise: ClassVar[bool]
    requires_matching_domains: ClassVar[bool]

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        # A node declares its own identifier when it becomes constructible.
        if "identifier" in vars(cls):
            if "value_fields" not in vars(cls):
                cls.value_fields = cls.operand_fields
            else:
                cls._require_field_lists("value_fields")
                if not set(cls.value_fields) <= set(cls.operand_fields):
                    raise ValueError(f"{cls.__name__}.value_fields must select operand_fields")
            for name in ("is_terminal", "is_pointwise", "requires_matching_domains"):
                if type(vars(cls).get(name)) is not bool:
                    raise TypeError(f"{cls.__name__} must declare {name} as True or False")

    def __post_init__(self) -> None:
        from .structure import common_operand_domain, operand_indices, validate_blocks

        super().__post_init__()
        if self.is_terminal and self.value_fields != ():
            raise ValueError("a terminal has no value operands")
        # A custom form signature can bypass argument_blocks entirely.
        validate_blocks("linear_blocks", self.linear_blocks, self.value_fields)
        _ = self.dtype
        _ = operand_indices(self)
        spaces = self.argument_spaces
        if self.scalar_type == ScalarType.boolean and spaces != ():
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

    @property
    def linear_blocks(self) -> tuple[tuple[str, ...], ...]:
        """Groups of value fields in which the operation is jointly real-linear."""
        return ()

    def arguments_from(self, *fields: str) -> tuple[ArgumentBlock, ...]:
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
        groups = self.linear_blocks
        if groups == ():
            # Sharing a signature by default makes no claim about differentiability.
            return self.arguments_from(*self.value_fields)
        return tuple(block for fields in groups for block in self.arguments_from(*fields))

    @property
    @cached
    def argument_spaces(self) -> ArgumentSpaces:
        from .structure import argument_bindings

        return tuple(space for block in argument_bindings(self) for space in block.spaces)

    @property
    @abstractmethod
    def domain(self) -> FieldDomain | None: ...

    @property
    @abstractmethod
    def scalar_type(self) -> ExpressionScalarType: ...

    @property
    @cached
    def dtype(self) -> np.dtype | None:
        """Exact element type when prescribed by an operand; otherwise backend-resolved."""
        if self.is_terminal:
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
        from .logic import Conditional, LessThan
        from .structure import dtype_operands
        from .tensors import Determinant, Inverse

        types = {v.dtype for v in dtype_operands(self)}
        if isinstance(self, LessThan):
            return np.dtype("bool")
        if (
            isinstance(self, Conditional)
            and self.true_value.scalar_type != self.false_value.scalar_type
        ):
            # Promote the selected real value to complex using the backend's precision rules.
            return None
        if isinstance(self, (Sum, Product, Division, Power)) and len(types) > 1:
            # The backend promotes the operands, including weak numerical literals.
            return None
        types.discard(None)
        if len(types) > 1:
            raise TypeError(f"{type(self).__name__} requires matching dtypes, got {types}")
        dtype = next(iter(types), None)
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
        self, entries: IndexEntry | EllipsisType | tuple[IndexEntry | EllipsisType, ...]
    ) -> AbstractExpression:
        from ..tensors import component

        return component(self, argument_members(entries))

    def __iter__(self) -> Never:
        raise TypeError(f"{type(self).__name__} is not iterable")

    def __bool__(self) -> Never:
        raise TypeError("symbolic expressions have no Python truth value")


_Name = TypeVar("_Name", bound="Function | Index", default="Function | Index")


class BindingExpression(AbstractExpression, Generic[_Name], ABC):
    """Bind the declared functions or indices in the expression body."""

    expression: AbstractExpression

    @classmethod
    @override
    def _binding_scope(cls) -> tuple[str, ...]:
        cls._require_field_lists("binding_fields")
        if cls.binding_fields == () or "expression" not in cls.operand_fields:
            raise ValueError(f"{cls.__name__} requires declarations and an expression operand")
        if not set(cls.binding_fields).isdisjoint((*cls.operand_fields, *cls.labels)):
            raise ValueError(f"{cls.__name__}.binding_fields cannot be operands or labels")
        return ("expression", *cls.binding_fields)

    def binding_entries(self) -> tuple[BindingEntry, ...]:
        """Outer declarations in order, preserving grouped form entries."""
        entries: list[BindingEntry] = []
        for field in self.binding_fields:
            value = cast("BindingEntry | tuple[BindingEntry, ...]", construction_field(self, field))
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

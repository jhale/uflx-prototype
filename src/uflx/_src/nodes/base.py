# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Shared identity, immutable storage and binding metadata for nodes."""

from __future__ import annotations

import hashlib
import math
import weakref
from abc import ABCMeta
from collections.abc import Callable
from dataclasses import Field, dataclass, fields
from typing import TYPE_CHECKING, ClassVar, TypeVar, cast, dataclass_transform

from .caching import cached

if TYPE_CHECKING:
    from ..typing.nodes import Construction
    from .forms import Function
    from .indices import Index


_Node = TypeVar("_Node")
_table: weakref.WeakValueDictionary[tuple[type[Base], int], Base] = weakref.WeakValueDictionary()


class _Interned(ABCMeta):
    """Intern fully initialized, validated nodes; never reinitialize a cache hit."""

    __bases__: tuple[type[object], ...]

    def __call__(cls: type[_Node], *args: Construction) -> _Node:
        node_class = cast("type[Base]", cls)

        if "identifier" not in node_class.__dict__:
            raise TypeError(f"{node_class.__name__} states no identifier")
        if len(args) != len(node_class.argument_names):
            raise TypeError(
                f"{node_class.__name__} takes the arguments {node_class.argument_names}"
            )
        digest = _digest_of(node_class.identifier, args)
        key = (node_class, digest)
        node = _table.get(key)
        if node is None:
            node = cast("Base", super().__call__(*args))
            vars(node).update(construction_arguments=args, digest=digest)
            _table[key] = node
        return cast("_Node", node)


@dataclass_transform(frozen_default=True, eq_default=False)
class Base(metaclass=_Interned):
    # Public construction order, derived from dataclass fields.
    argument_names: ClassVar[tuple[str, ...]] = ()
    # Mathematical inputs for occurrence, substitution and differentiation.
    operand_fields: ClassVar[tuple[str, ...]]
    # Ordinary expression rewrites visit a subset of the operands.
    value_fields: ClassVar[tuple[str, ...]] = ()
    # Arguments whose nodes identify the node, which a substitution rebuilds.
    labels: ClassVar[tuple[str, ...]]
    # BindingExpression derives the scope from its declarations.
    binding_fields: ClassVar[tuple[str, ...]] = ()
    scope: ClassVar[tuple[str, ...]] = ()

    __dataclass_fields__: ClassVar[dict[str, Field[Construction]]]
    identifier: ClassVar[str]

    @property
    @cached
    def construction_arguments(self) -> tuple[Construction, ...]:
        return tuple(construction_field(self, name) for name in self.argument_names)

    @property
    @cached
    def digest(self) -> int:
        return _digest_of(self.identifier, self.construction_arguments)

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        # A concrete class of the core is final.
        for parent in cls.__bases__:
            if getattr(parent, "__final__", False):
                raise TypeError(f"{parent.__name__} is final")
        # Frozen dataclasses own storage, constructors and positional patterns.
        # Use the public name for a backing field when its accessor exists.
        node_class = dataclass(cls, frozen=True, eq=False, repr=False)
        cls.argument_names = tuple(
            field.name[1:]
            if field.name.startswith("_") and hasattr(node_class, field.name[1:])
            else field.name
            for field in fields(node_class)
        )
        if "identifier" in vars(cls):
            cls._require_field_lists("operand_fields", "labels")
            if not set(cls.operand_fields).isdisjoint(cls.labels):
                raise ValueError(f"{cls.__name__}.operand_fields cannot include labels")
            if "scope" in vars(cls):
                raise TypeError(f"{cls.__name__}.scope is derived from binding_fields")
            cls.scope = cls._binding_scope()

    @classmethod
    def _binding_scope(cls) -> tuple[str, ...]:
        if cls.binding_fields != ():
            raise TypeError(f"{cls.__name__}.binding_fields requires a BindingExpression")
        return ()

    @classmethod
    def _require_field_lists(cls, *names: str) -> None:
        for name in names:
            value: object = vars(cls).get(name)
            if not isinstance(value, tuple) or not all(
                isinstance(field, str) for field in cast("tuple[object, ...]", value)
            ):
                raise TypeError(f"{cls.__name__} must declare {name} as a tuple of field names")
            fields = cast("tuple[str, ...]", value)
            if len(set(fields)) != len(fields) or not set(fields) <= set(cls.argument_names):
                raise ValueError(f"{cls.__name__}.{name} contains a repeated or unknown field")

    def __post_init__(self) -> None:
        self._validate()

    def __hash__(self) -> int:
        return self.digest

    def __reduce__(self) -> tuple[Callable[..., Base], tuple[object, ...]]:
        """Unpickle through the interning constructor, omitting derived caches."""
        return type(self), self.construction_arguments

    def __repr__(self) -> str:
        return f"{type(self).__name__}({', '.join(map(repr, self.construction_arguments))})"

    def _validate(self) -> None:
        pass

    def bound(self) -> tuple[Index | Function, ...]:
        return ()


def construction_field(node: Base, name: str) -> Construction:
    """Read a named construction argument from a node."""
    return cast("Construction", getattr(node, name))


def construction_equal(left: Construction, right: Construction) -> bool:
    """Compare construction data exactly, treating embedded nodes as identities.

    Unlike Python tuple equality, preserve numeric types and signed floating
    zero, as the construction digest does. Traverse tuples without recursion.
    """
    pending = [(left, right)]
    while len(pending) > 0:
        a, b = pending.pop()
        if a is b:
            continue
        if type(a) is not type(b):
            return False
        if isinstance(a, tuple) and isinstance(b, tuple):
            if len(a) != len(b):
                return False
            pending.extend(zip(reversed(a), reversed(b), strict=True))
        elif isinstance(a, float) and isinstance(b, float):
            if repr(a) != repr(b):
                return False
        elif a != b:
            return False
    return True


def construction_encoding(value: Construction) -> str:
    """Validate and encode construction data with exact scalar types and opaque node identities."""
    if isinstance(value, Base):
        return f"#{value.digest:032x}"
    if type(value) is tuple:
        return "(" + ",".join(map(construction_encoding, value)) + ")"
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("construction floats must be finite")
    elif type(value) not in (bool, int, str):
        raise TypeError(f"invalid construction argument type: {type(value).__name__}")
    return f"{type(value).__name__}:{value!r}"


def _digest_of(identifier: str, values: tuple[Construction, ...]) -> int:
    data = construction_encoding((identifier, values)).encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=16).digest(), "big")

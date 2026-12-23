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
from dataclasses import Field, dataclass, field, fields
from typing import TYPE_CHECKING, ClassVar, Self, TypeVar, cast, dataclass_transform

from .caching import cached

if TYPE_CHECKING:
    from .. import types
    from .expressions import BindingExpression
    from .forms import Function
    from .indices import Index


_Node = TypeVar("_Node")
_T = TypeVar("_T")
_table: weakref.WeakValueDictionary[tuple[type[Base], int], Base] = weakref.WeakValueDictionary()


class _Interned(ABCMeta):
    """Intern fully initialized, validated nodes; never reinitialize a cache hit."""

    __bases__: tuple[type[object], ...]

    def __call__(cls: type[_Node], *args: types.Construction) -> _Node:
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
            if node.scope != ():
                node = _seal(node)
            _table[key] = node
        return cast("_Node", node)


def value() -> _T:
    """Declare a mathematical operand visited by ordinary value rewrites."""
    result: _T = field(metadata={operand: True, value: True})
    return result


def operand() -> _T:
    """Declare a mathematical operand outside ordinary value rewrites."""
    result: _T = field(metadata={operand: True})
    return result


def binding() -> _T:
    """Declare names bound in the expression body."""
    result: _T = field(metadata={binding: True})
    return result


def label() -> _T:
    """Declare a field that identifies the node."""
    result: _T = field(metadata={label: True})
    return result


@dataclass_transform(
    frozen_default=True, eq_default=False, field_specifiers=(value, operand, binding, label)
)
class Base(metaclass=_Interned):
    construction_fields: ClassVar[tuple[Field[types.Construction], ...]] = ()
    argument_names: ClassVar[tuple[str, ...]] = ()
    operand_fields: ClassVar[tuple[Field[types.Construction], ...]]
    value_fields: ClassVar[tuple[Field[types.Construction], ...]] = ()
    # A type checker sees the annotated instance values in a class body.
    # At runtime these references must be the node's own dataclass fields.
    linear_in: tuple[tuple[object, ...], ...] = ()
    labels: ClassVar[tuple[Field[types.Construction], ...]]
    binding_fields: ClassVar[tuple[Field[types.Construction], ...]] = ()
    scope: ClassVar[tuple[Field[types.Construction], ...]] = ()

    __dataclass_fields__: ClassVar[dict[str, Field[types.Construction]]]
    identifier: ClassVar[str]

    @property
    @cached
    def construction_arguments(self) -> tuple[types.Construction, ...]:
        return tuple(construction_field(self, f) for f in self.construction_fields)

    @property
    @cached
    def digest(self) -> int:
        return _digest_of(self.identifier, self.construction_arguments)

    @property
    def canonical(self) -> Self:
        """Share a graph with every consistent renaming of the bound variables.

        Public binder factories already return this graph. Rebuilding an
        expression may change the nesting depth of its declarations.
        """
        from ..binding.locally_nameless import abstract

        # Remember only the digest. The interning table can recover the
        # canonical graph while another operation still holds it.
        digest = cast("int | None", vars(self).get("canonical_digest"))
        if digest is not None:
            live = _table.get((type(self), digest))
            if live is not None:
                return cast("Self", live)
        graph = abstract(self)
        vars(self)["canonical_digest"] = vars(graph)["canonical_digest"] = graph.digest
        return graph

    @property
    @cached
    def canonical_digest(self) -> int:
        """Fingerprint the canonical graph without retaining it."""
        return self.canonical.digest

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        # A concrete class of the core is final.
        for parent in cls.__bases__:
            if getattr(parent, "__final__", False):
                raise TypeError(f"{parent.__name__} is final")
        # Frozen dataclasses own storage, constructors and positional patterns.
        # Private fields use the same public constructor names as other fields.
        node_class = dataclass(cls, frozen=True, eq=False, repr=False)
        cls.construction_fields = fields(node_class)
        cls.argument_names = tuple(f.name.removeprefix("_") for f in cls.construction_fields)
        for name in ("operand_fields", "value_fields", "binding_fields", "labels", "scope"):
            if name in vars(cls):
                raise TypeError(
                    f"{cls.__name__}.{name} is derived from "
                    "value(), operand(), binding() and label()"
                )
        cls.operand_fields = tuple(f for f in cls.construction_fields if operand in f.metadata)
        cls.value_fields = tuple(f for f in cls.construction_fields if value in f.metadata)
        cls.binding_fields = tuple(f for f in cls.construction_fields if binding in f.metadata)
        cls.labels = tuple(f for f in cls.construction_fields if label in f.metadata)
        if "identifier" in vars(cls):
            cls.scope = cls._binding_scope()

    @classmethod
    def field_named(cls, name: str) -> Field[types.Construction]:
        """Look up a construction field by its public constructor name."""
        return cls.construction_fields[cls.argument_names.index(name)]

    @classmethod
    def _binding_scope(cls) -> tuple[Field[types.Construction], ...]:
        if cls.binding_fields != ():
            raise TypeError(f"{cls.__name__}.binding_fields requires a BindingExpression")
        return ()

    def __post_init__(self) -> None:
        self._validate()

    def _scope_values(self) -> tuple[types.Construction, ...]:
        """Keep validation on the raw fields and open sealed scopes for inspection."""
        if "_template" not in vars(self):
            return tuple(cast("types.Construction", getattr(self, f.name)) for f in self.scope)
        from ..binding.scope import open_fields

        return open_fields(self)

    def fresh_arguments(self) -> tuple[types.Construction, ...]:
        """Open scoped fields together and leave external arguments untouched."""
        if self.scope == ():
            return self.construction_arguments
        from ..binding.scope import open_fields

        opened = dict(zip(self.scope, open_fields(self), strict=True))
        return tuple(
            opened[f] if f in opened else construction_field(self, f)
            for f in self.construction_fields
        )

    def __hash__(self) -> int:
        return self.digest

    def __reduce__(self) -> tuple[Callable[..., Base], tuple[object, ...]]:
        """Unpickle through the interning constructor, omitting derived caches."""
        if "_template" in vars(self):
            return _restore, (type(self), self.construction_arguments)
        return type(self), self.construction_arguments

    def __repr__(self) -> str:
        return f"{type(self).__name__}({', '.join(map(repr, self.construction_arguments))})"

    def _validate(self) -> None:
        pass

    def bound(self) -> tuple[Index | Function, ...]:
        return ()


def _seal(node: Base) -> Base:
    """Expose the validated output and external operands, keeping the template private."""
    from ..binding.locally_nameless import is_bound

    names = node.bound()
    if names == () or not all(map(is_bound, names)):
        return node

    public = object.__new__(type(node))
    data = vars(public)
    data["_template"] = node
    for f in node.construction_fields:
        if f not in node.scope:
            data[f.name] = construction_field(node, f)
    # Copy only the output type. Validation's operand caches contain private slots.
    metadata = (
        "digest",
        "dtype",
        "value_shape",
        "scalar_type",
        "domain",
        "argument_spaces",
        "argument_bindings",
        "free_indices",
        "common_operand_domain",
    )
    validated = cast("dict[str, object]", vars(node))
    data.update((k, validated[k]) for k in metadata if k in validated)
    if "free_indices" not in data:
        data["operand_indices"] = validated["operand_indices"]
    return public


def template(node: _Node) -> _Node:
    """Private lexical view. Never pass its operands to a traversal callback."""
    return cast("_Node", vars(node).get("_template", node))


def _restore(cls: type[Base], args: tuple[types.Construction, ...]) -> Base:
    return cls(*args).canonical


def construction_field(node: Base, field: Field[types.Construction]) -> types.Construction:
    """Read an argument, opening scoped fields together."""
    if field in node.scope:
        binder = cast("BindingExpression", node)
        return binder.opened[node.scope.index(field)]
    return cast("types.Construction", getattr(node, field.name))


def construction_equal(left: types.Construction, right: types.Construction) -> bool:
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


def construction_encoding(value: types.Construction) -> str:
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


def _digest_of(identifier: str, values: tuple[types.Construction, ...]) -> int:
    data = construction_encoding((identifier, values)).encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=16).digest(), "big")

# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Sampling locations and the boundary between interpreted operands and callbacks."""

from __future__ import annotations

from collections.abc import Generator, Mapping
from dataclasses import dataclass, field
from types import GeneratorType
from typing import Protocol, TypeAlias

import jax.numpy as jnp
from jax.typing import ArrayLike

from uflx.nodes import (
    AbstractExpression,
    AbstractFunctionSpace,
    AbstractTopology,
    Function,
    Mesh,
    ScalarType,
)
from uflx.typing import Transform

Evaluation: TypeAlias = Generator["Evaluation | OperandRead | ArrayLike", ArrayLike, ArrayLike]
OperandSignature: TypeAlias = AbstractExpression | AbstractFunctionSpace


def run(request):
    """Resolve nested evaluation requests on a stack. Numerical leaves are ready values."""
    frames = []
    # JAX callbacks enter through a new run, so cached tracers stay in their own trace.
    last_reads = {}

    while True:
        if isinstance(request, OperandRead):
            request = request.resolve(last_reads)
        if isinstance(request, GeneratorType):
            frames.append(request)
            request = None
        elif not frames:
            return request

        try:
            request = frames[-1].send(request)
        except StopIteration as finished:
            frames.pop()
            request = finished.value


def lookup(bindings, node, label=None):
    """Library data may be supplied by node or by its runtime label."""
    if node in bindings:
        return bindings[node]
    return bindings[getattr(node, "label", node) if label is None else label]


@dataclass(frozen=True, eq=False)
class Sample:
    """Coordinates and local cell slots supplied for each domain."""

    points: dict
    cells: dict
    tabulations: dict = field(default_factory=dict)
    runtime_table_elements: frozenset = frozenset()

    def at(self, points, *, cells=None, tabulations=None):
        # Moving to a different point invalidates the old quadrature rows for that domain.
        tables = self.tabulations
        if tables:
            tables = {d: t for d, t in tables.items() if d not in points}
        if tabulations:
            tables = tables | tabulations

        return Sample(
            self.points | points,
            self.cells if cells is None else self.cells | cells,
            tables,
            self.runtime_table_elements,
        )

    def same_point(self, source, target, *, cells=None):
        """Use the source's coordinates and tabulated basis rows on the target."""
        tables = {target: self.tabulations[source]} if source in self.tabulations else None
        return self.at({target: self.points[source]}, cells=cells, tabulations=tables)

    def slot(self, domain):
        if domain in self.cells:
            return self.cells[domain]

        topology = domain.topology if isinstance(domain, Mesh) else domain
        if isinstance(topology, AbstractTopology) and len(topology.cell_types) != 1:
            raise ValueError("select a local cell slot with a pull-back to its reference cell")
        return 0


class OperandRequest(Protocol):
    """Read the operand at a sample, optionally taking its reference value or gradient."""

    def __call__(
        self,
        site: Sample,
        slots: tuple[object, ...],
        transform: Transform | None = None,
        /,
    ) -> Evaluation | ArrayLike: ...


@dataclass(frozen=True)
class BoundExpression:
    """An operand with its lexical bindings captured in request(site, slots)."""

    signature: OperandSignature
    request: OperandRequest
    is_basis_field: bool = False


class RequestValue(Protocol):
    """Request an expression with optional form slots, sample and binding overrides."""

    def __call__(
        self,
        expr: AbstractExpression,
        slots: tuple[object, ...] = (),
        /,
        *,
        at: Sample = ...,
        bind: Mapping[Function, BoundExpression] | None = None,
    ) -> Evaluation: ...


@dataclass(frozen=True, eq=False, slots=True)
class OperandRead:
    """A read in the caller's captured scope, shared across uses of its form slot."""

    request: RequestValue
    expression: AbstractExpression
    site: Sample
    slots: tuple[object, ...]

    def resolve(self, last_reads):
        key = (self.request, self.expression)
        if key in last_reads:
            previous, result = last_reads[key]
            # Slots can contain arrays, so compare the tuple by identity.
            if previous.site is self.site and previous.slots is self.slots:
                return result

        result = yield self.request(self.expression, self.slots, at=self.site)
        last_reads[key] = self, result
        return result


def as_argument(value, site: Sample, read=None):
    """Expose a bound slot or an external operand to a numerical callback."""
    if isinstance(value, tuple):
        return tuple(as_argument(item, site, read) for item in value)

    if isinstance(value, BoundExpression):
        signature = value.signature

        def read_at(sample, slots):
            return run(value.request(sample, slots))

    elif read is not None:
        signature = value

        def read_at(sample, slots):
            return operand_value(value, read(value, slots, at=sample))

    else:
        return value

    def apply(*slots):
        domain = signature.domain
        if domain is None:
            return read_at(site, slots)
        return lambda point: read_at(site.at({domain: point}), slots)

    return apply if signature.argument_spaces else apply()


def operand_value(signature, value):
    """Honor a complex slot even when its numerical binding supplied a real value."""
    if signature.scalar_type == ScalarType.complex:
        return jnp.asarray(value, dtype=None if jnp.iscomplexobj(value) else complex)
    return value

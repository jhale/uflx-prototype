# SPDX-License-Identifier: MIT
"""Physical fields and tables associated with cell kernel arrays."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import chain, product
from textwrap import indent

from uflx import nodes
from uflx.forms import form
from uflx.passes import expand_applications
from uflx.utilities import labels
from uflx_extensions.literals import ArrayLiteral

from .reconstruction import _facet_arguments, _slots
from .tabulation import BasisTable


@dataclass(frozen=True, slots=True, eq=False)
class Tables(Mapping[nodes.Function, ArrayLiteral]):
    """Tabulated values in binding order, with the source of each array."""

    _values: Mapping[nodes.Function, ArrayLiteral]
    sources: Mapping[nodes.Function, BasisTable | nodes.AbstractExpression]

    def __getitem__(self, key: nodes.Function) -> ArrayLiteral:
        return self._values[key]

    def __iter__(self) -> Iterator[nodes.Function]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)


@dataclass(frozen=True, slots=True)
class KernelInput:
    """One array before binding, its physical source and any tabulated value."""

    array: nodes.Function
    source: nodes.AbstractExpression | BasisTable
    value: ArrayLiteral | None = None


@dataclass(frozen=True, slots=True)
class KernelBindings:
    """Physical inputs and output field selections in array calling order."""

    kernel: nodes.Form
    inputs: tuple[KernelInput, ...]
    slots: tuple[tuple[nodes.Function, ...], ...]

    @property
    def outputs(self) -> tuple[tuple[nodes.Function, ...], ...]:
        """Select one physical field from each slot, including zero blocks."""
        return tuple(product(*self.slots))

    def __str__(self) -> str:
        names = labels(self.kernel)
        lines = [names[self.kernel]]
        for variable, arg in zip(self.kernel.bound(), self.inputs, strict=True):
            name = names[variable]
            match arg.source:
                case nodes.Function() as field:
                    lines.append(f"  {name}  {field}")
                    lines.append(indent(str(field.space), "    "))

                case BasisTable(element=e, order=order):
                    lines.append(f"  {name}  {arg.array}")
                    element = f"{e.cell_type.name} {e.family.name}{e.degree}"
                    lines.append(f"    BasisTable({element}, order={order})")

                case source:
                    lines.append(f"  {name}  {arg.array}")
                    lines.append(indent(str(source), "    "))

        body = self.kernel.opened.body
        if isinstance(body, nodes.Form):
            lines.append(names[body])
            fields = chain.from_iterable(self.slots)
            for variable, field in zip(body.bound(), fields, strict=True):
                lines.append(f"  {names[variable]}")
                lines.append(indent(str(field.space), "    "))

        return "\n".join(lines)


def _output_slots(a: nodes.Form) -> tuple[tuple[nodes.Function, ...], ...]:
    """Apply the pullback's incidence rule, retaining the original field at each leaf."""
    body, arguments = a.opened
    if not arguments:
        return ()

    if not isinstance(body, nodes.Integral):
        body = expand_applications(body)

    region = body.integration_domain if isinstance(body, nodes.Integral) else body.domain
    if isinstance(region, nodes.Domain) and region.parents:
        arguments = _facet_arguments(arguments, region, lambda side, field: field)

    return _slots(arguments)


def _source(field: nodes.Function) -> nodes.Function:
    """Reference fields name their physical field, optionally on a particular side."""
    match field.label:
        case ("reference", nodes.Function() as physical) | (
            "reference",
            nodes.Function() as physical,
            int(),
        ):
            return physical

        case _:
            return field


def bind_kernel(
    a: nodes.Form,
    body: nodes.AbstractExpression,
    *inputs: nodes.Function,
    tables: Tables | None = None,
    coefficients: Mapping[nodes.Function, nodes.AbstractExpression] | None = None,
) -> KernelBindings:
    """Bind the chosen input arrays in order, and describe this particular call.

    a supplies the physical argument groups. body is its tabulated expression.
    Pass tables for live table arguments and coefficients for renamed DOF arrays.
    """
    sources = {}
    for field, data in (coefficients or {}).items():
        if isinstance(data, nodes.Function) and data in inputs:
            if data in sources and sources[data] != _source(field):
                raise ValueError("One array represents multiple physical coefficients")

            sources[data] = _source(field)

    def describe(array: nodes.Function) -> KernelInput:
        if tables is not None and array in tables:
            return KernelInput(array, tables.sources[array], tables[array])

        if array in sources:
            return KernelInput(array, sources[array])

        match array.label:
            case ("dofs", nodes.Function() as field):
                return KernelInput(array, _source(field))

            case _:
                return KernelInput(array, array)

    slots = _output_slots(a)
    if isinstance(body, nodes.Form) and tuple(map(len, slots)) != tuple(
        map(len, _slots(body.opened.arguments))
    ):
        raise ValueError("Expected the physical form's output slots")

    kernel = form(body, *inputs)
    if kernel.free_functions:
        raise ValueError("Missing a kernel input")

    return KernelBindings(kernel, tuple(map(describe, inputs)), slots)

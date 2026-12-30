# SPDX-License-Identifier: MIT
"""Physical fields and tables associated with cell kernel arrays."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import chain, product
from textwrap import indent

from uflx import nodes
from uflx.utilities import labels
from uflx_extensions.literals import ArrayLiteral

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


class Bindings:
    """Record the sources of arrays during one form's lowering.

    Pass the same object to pull_back, discretise and tabulate_form.
    Each stage records only the correspondences it creates.
    """

    def __init__(self) -> None:
        self.fields: dict[nodes.Function, nodes.Function] = {}
        self.inputs: dict[nodes.Function, KernelInput] = {}
        self.slots: tuple[tuple[nodes.Function, ...], ...] | None = None

    def for_kernel(self, kernel: nodes.Form, *inputs: nodes.Function) -> KernelBindings:
        """Select sources in the order used to construct the kernel with form."""
        if self.slots is None:
            raise ValueError("Expected bindings from lowering a form")

        if tuple(x.space for x in inputs) != tuple(x.space for x in kernel.bound()):
            raise ValueError("Expected inputs in kernel binding order")

        ordered = tuple(self.inputs.get(x, KernelInput(x, x)) for x in inputs)
        return KernelBindings(kernel, ordered, self.slots)

# SPDX-License-Identifier: MIT
"""Physical fields and tables associated with cell kernel arrays."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import chain, product
from textwrap import indent

from uflx import nodes, types
from uflx.forms import form
from uflx.passes import expand_applications
from uflx.utilities import labels
from uflx_extensions.literals import ArrayLiteral

from .reconstruction import _facet_arguments, _output_spaces
from .tabulation import BasisTable


@dataclass(frozen=True, slots=True)
class KernelInput:
    """One array, its physical source, optional table value and facet side."""

    array: nodes.Function
    source: nodes.AbstractExpression | BasisTable
    value: ArrayLiteral | None = None
    side: int | None = None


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

    def input(self, key: nodes.Function) -> KernelInput:
        """Describe one runtime table together with its source and value."""
        return KernelInput(key, self.sources[key], self[key])

    @property
    def inputs(self) -> tuple[KernelInput, ...]:
        """Return the runtime tables in tabulation order."""
        return tuple(map(self.input, self))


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


def _output_slots(
    physical: nodes.Form, result: nodes.AbstractExpression
) -> tuple[tuple[nodes.Function, ...], ...]:
    """Check mixed grouping and array spaces before flattening each slot."""
    opened = physical.opened
    body = opened.body
    if not isinstance(body, nodes.Integral):
        body = expand_applications(body)

    region = body.integration_domain if isinstance(body, nodes.Integral) else body.domain
    if isinstance(region, nodes.Domain) and region.parents:
        arguments = _facet_arguments(opened.arguments, region, lambda side, field: field)
        opened = types.OpenForm(body, arguments)

    def matches(factorise: bool) -> bool:
        groups = _output_spaces(opened.arguments, factorise=factorise)
        if isinstance(result, nodes.Form):
            return groups == result.argument_spaces and physical.value_shape == result.value_shape

        # A plain tensor can hold one unblocked result.
        if any(isinstance(g, tuple) for g in groups):
            return False

        axes = tuple(n for g in groups for n in g.value_shape)
        return not result.argument_spaces and result.value_shape == axes + physical.value_shape

    if not matches(False) and not matches(True):
        raise ValueError("Kernel output spaces do not match the physical form")

    return opened.slots


def _input(arg: nodes.Function | KernelInput) -> KernelInput:
    if isinstance(arg, KernelInput):
        return arg

    match arg.label:
        case ("dofs", nodes.Function(label=("reference", nodes.Function() as field, int() as i))):
            return KernelInput(arg, field, side=i)

        case ("dofs", nodes.Function(label=("reference", nodes.Function() as field))):
            return KernelInput(arg, field)

        case ("dofs", nodes.Function() as field):
            return KernelInput(arg, field)

        case _:
            return KernelInput(arg, arg)


def bind_kernel(
    a: nodes.Form,
    body: nodes.AbstractExpression,
    *inputs: nodes.Function | KernelInput,
) -> KernelBindings:
    """Bind the kernel inputs and check the output groups against form a.

    Explicit inputs come first, followed by the remaining free functions in
    order of first occurrence in the body. Use KernelInput(data, field) for
    a custom array and unpack tables.inputs for runtime table sources and values.
    """
    slots = _output_slots(a, body)
    explicit = tuple(map(_input, inputs))
    supplied = {arg.array for arg in explicit}
    scope = body if isinstance(body, nodes.Form) else form(body)
    args = explicit + tuple(_input(f) for f in scope.free_functions if f not in supplied)

    kernel = form(body, *(arg.array for arg in args))
    return KernelBindings(kernel, args, slots)

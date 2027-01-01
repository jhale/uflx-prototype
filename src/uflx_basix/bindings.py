# SPDX-License-Identifier: MIT
"""Physical fields and tables associated with cell kernel arrays."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import chain, product
from textwrap import indent

from uflx import nodes, types
from uflx._src.extension import argument_leaves, map_argument
from uflx.binding import replace
from uflx.forms import operator
from uflx.passes import expand_applications
from uflx.spaces import transport
from uflx.utilities import labels
from uflx_extensions.literals import ArrayLiteral

from .basis import _dof_space
from .spaces import cell_fields
from .tabulation import BasisTable


@dataclass(frozen=True, slots=True)
class KernelInput:
    """One array, its physical source, optional table value and facet side."""

    array: nodes.Variable
    source: nodes.AbstractExpression | BasisTable
    value: ArrayLiteral | None = None
    side: int | None = None


@dataclass(frozen=True, slots=True, eq=False)
class Tables(Mapping[nodes.Variable, ArrayLiteral]):
    """Tabulated values in binding order, with the source of each array."""

    _values: Mapping[nodes.Variable, ArrayLiteral]
    sources: Mapping[nodes.Variable, BasisTable | nodes.AbstractExpression]

    def __getitem__(self, key: nodes.Variable) -> ArrayLiteral:
        return self._values[key]

    def __iter__(self) -> Iterator[nodes.Variable]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def input(self, key: nodes.Variable) -> KernelInput:
        """Describe one runtime table together with its source and value."""
        return KernelInput(key, self.sources[key], self[key])

    @property
    def inputs(self) -> tuple[KernelInput, ...]:
        """Return the runtime tables in tabulation order."""
        return tuple(map(self.input, self))


@dataclass(frozen=True, slots=True)
class KernelBindings:
    """Physical inputs and output field selections in array calling order."""

    kernel: nodes.Operator
    inputs: tuple[KernelInput, ...]
    slots: tuple[tuple[nodes.Variable, ...], ...]

    @property
    def outputs(self) -> tuple[tuple[nodes.Variable, ...], ...]:
        """Select one physical field from each slot, including zero blocks."""
        return tuple(product(*self.slots))

    def __str__(self) -> str:
        names = labels(self.kernel)
        lines = [names[self.kernel]]
        for variable, arg in zip(self.kernel.bound(), self.inputs, strict=True):
            name = names[variable]
            match arg.source:
                case nodes.Variable() as field:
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
        if isinstance(body, nodes.Operator):
            lines.append(names[body])
            fields = chain.from_iterable(self.slots)
            for variable, field in zip(body.bound(), fields, strict=True):
                lines.append(f"  {names[variable]}")
                lines.append(indent(str(field.space), "    "))

        return "\n".join(lines)


def _cell_arguments(arguments, split_field):
    """Keep mixed slots together on each cell, splitting distinct domains separately."""

    def split(arg):
        fields = argument_leaves(arg)
        if len({f.domain for f in fields}) > 1:
            return tuple(split(member) for member in arg)

        per_cell = {f: split_field(f) for f in fields}
        count = len(per_cell[fields[0]])
        slots = tuple(map_argument(lambda f: per_cell[f][i], arg) for i in range(count))
        return slots[0] if count == 1 else slots

    return tuple(split(arg) for arg in arguments)


def _output_slots(
    physical: nodes.Operator, result: nodes.AbstractExpression, parents: tuple[nodes.Domain, ...]
) -> tuple[tuple[nodes.Variable, ...], ...]:
    """Check mixed grouping and array spaces before flattening each slot."""
    opened = physical.opened

    def sources(field):
        count = parents.count(field.domain)
        if count:
            return (field,) * count

        return cell_fields(field)

    arguments = _cell_arguments(opened.arguments, sources)

    def matches(factorise: bool) -> bool:
        groups = map_argument(lambda f: _dof_space(f.space, factorise), arguments)
        if isinstance(result, nodes.Operator):
            return groups == result.argument_spaces and physical.value_shape == result.value_shape

        # A plain tensor can hold one unblocked result.
        if any(isinstance(g, tuple) for g in groups):
            return False

        axes = tuple(n for g in groups for n in g.value_shape)
        return not result.argument_spaces and result.value_shape == axes + physical.value_shape

    if not matches(False) and not matches(True):
        raise ValueError("Kernel output spaces do not match the physical form")

    return types.OpenOperator(opened.body, arguments).slots


def _input(
    arg: nodes.Variable | KernelInput, coefficients: dict[nodes.Variable, int | None]
) -> KernelInput:
    if isinstance(arg, KernelInput):
        return arg

    match arg.label:
        case (
            "dofs",
            nodes.Variable(label=("cell", nodes.Variable() as field, int() as side)) as local,
        ):
            if not isinstance(field.domain, nodes.ParametrisedDomain):
                return KernelInput(arg, local)

            reference = local.space
        case ("dofs", nodes.Variable() as field):
            reference = side = None
        case _:
            return KernelInput(arg, arg)

    # Undo the parametrisation only when the complete field belongs to the original form.
    if (
        field not in coefficients
        and isinstance(field.domain, nodes.ParametrisedDomain)
        and (mapping := transport(field.space)) is not None
    ):
        substitutions: dict[nodes.Base, nodes.Base] = {field.domain: field.domain.target}
        if reference is not None:
            source, _ = mapping
            substitutions[source] = reference

        candidate = replace(field, substitutions)
        if isinstance(candidate, nodes.Variable) and candidate in coefficients:
            field = candidate

    return KernelInput(arg, field, side=side if side is not None else coefficients.get(field))


def bind_kernel(
    a: nodes.Operator,
    body: nodes.AbstractExpression,
    *inputs: nodes.Variable | KernelInput,
) -> KernelBindings:
    """Bind the kernel inputs and check the output groups against form a.

    Explicit inputs come first, followed by the remaining free variables in
    order of first occurrence in the body. Use KernelInput(data, field) for
    a custom array and unpack tables.inputs for runtime table sources and values.
    """
    integrand = a.opened.body
    if not isinstance(integrand, nodes.Integral):
        integrand = expand_applications(integrand)

    region = (
        integrand.integration_domain if isinstance(integrand, nodes.Integral) else integrand.domain
    )
    parents = region.parents if isinstance(region, nodes.Domain) else ()
    slots = _output_slots(a, body, parents)
    coefficients = {
        f: parents.index(f.domain) if parents.count(f.domain) == 1 else None
        for f in a.free_variables
    }
    explicit = tuple(_input(arg, coefficients) for arg in inputs)
    supplied = {arg.array for arg in explicit}
    scope = body if isinstance(body, nodes.Operator) else operator(body)
    args = explicit + tuple(
        _input(f, coefficients) for f in scope.free_variables if f not in supplied
    )

    kernel = operator(body, *(arg.array for arg in args))
    return KernelBindings(kernel, args, slots)

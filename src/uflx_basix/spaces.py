# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Finite-element spaces backed by native Basix elements."""

from __future__ import annotations

import basix
from basix.finite_element import FiniteElement

from uflx import domains, forms, geometry, nodes, spaces, tensors, types
from uflx.extension import unconjugated_space
from uflx.forms import variable
from uflx.geometry import (
    composition,
    contravariant_piola,
    covariant_piola,
    transformation_law,
)
from uflx.spaces import tensor_product_space

from ._elements import BuiltinElement, CustomElement, element_data
from ._layout import reference_space, split_value
from .cells import BasixCell, cell


def _native_expansion(
    domain: BasixCell, data: BuiltinElement | CustomElement, scalar_type: types.NumericalScalarType
) -> nodes.Operator:
    """Contract the native basis with a single array of local coefficients."""
    element = data.native
    values = spaces.euclidean_space(element.dim, *element.value_shape)
    W = spaces.function_space("Basis", domain, values)
    B = variable(("uflx_basix.basis", data), W)
    d = variable("d", spaces.euclidean_space(element.dim, scalar_type=scalar_type))
    i = tensors.index("dof")
    name = f"{element.cell_type.name} {element.family.name}{element.degree}"
    target = spaces.function_space(
        name, domain, spaces.euclidean_space(*element.value_shape, scalar_type=scalar_type)
    )
    return forms.operator(tensors.index_sum(d[i] * B[i], i), d, target=target)


def _basis_data(e: nodes.AbstractExpression) -> BuiltinElement | CustomElement | None:
    """Recover the native table provider of an automatically introduced field."""
    match e:
        case nodes.Variable(label=("uflx_basix.basis", BuiltinElement() | CustomElement() as data)):
            return data
        case _:
            return None


def _descriptors(space: nodes.AbstractSpace) -> tuple[BuiltinElement | CustomElement, ...]:
    """Recognise native expansions without mistaking a change of basis for the original."""
    match space:
        case nodes.Image(expansion=E, domain=BasixCell() as K):
            if len(E.free_variables) != 1:
                return ()

            data = _basis_data(E.free_variables[0])
            if data is None or E != _native_expansion(K, data, space.scalar_type):
                return ()

            if K.cell_type.value != data.cell:
                raise ValueError("element cell type must match its domain cell")

            return (data,)

        case nodes.FunctionSpace(
            domain=nodes.DisjointUnion() as topology, label=(str(), tuple() as items)
        ) if items and all(isinstance(d, BuiltinElement | CustomElement) for d in items):
            _check_elements(topology, tuple(d.native for d in items))
            return items

        case _:
            return ()


def _check_elements(domain, elements):
    if not elements or len(elements) != len(domain.cell_types):
        raise ValueError("supply one Basix element per cell slot")

    first = elements[0]
    for K, element in zip(domain.cell_types, elements, strict=True):
        if not isinstance(K, BasixCell) or K.cell_type != element.cell_type:
            raise ValueError("element cell type must match its domain cell")

        if element.value_shape != first.value_shape or element.map_type != first.map_type:
            raise ValueError("elements must have a common value shape and map type")


def elements(space: nodes.AbstractSpace) -> tuple[FiniteElement, ...]:
    """Return the native elements of a reference or mapped space in cell order."""
    data = _descriptors(reference_space(space))
    if not data:
        raise ValueError("Expected a finite element space")

    return tuple(d.native for d in data)


def _law(map_type: basix.MapType) -> types.TransformationLaw:
    match map_type:
        case basix.MapType.identity:
            return composition
        case basix.MapType.covariantPiola:
            return covariant_piola
        case basix.MapType.contravariantPiola:
            return contravariant_piola
        case basix.MapType.doubleCovariantPiola:
            return transformation_law(("covariant", "covariant"), 0)
        case basix.MapType.doubleContravariantPiola:
            return transformation_law(("contravariant", "contravariant"), 2)
        case basix.MapType.L2Piola:
            return transformation_law((), 1)

    raise ValueError(f"no transformation law for {map_type}")


def element_and_value(
    space: nodes.AbstractSpace,
) -> tuple[nodes.Image | nodes.FunctionSpace | None, nodes.EuclideanSpace | None]:
    """Separate a native basis and an optional independent value factor."""
    factors, value = split_value(space)
    if (
        len(factors) != 1
        or not isinstance(factors[0], nodes.Image | nodes.FunctionSpace)
        or not _descriptors(factors[0])
    ):
        return None, None

    base = factors[0]
    if value is not None and base.value_shape:
        return None, None

    return base, value


def _check_hermite_triangle(
    reference: nodes.Image | nodes.FunctionSpace, domain: nodes.Domain
) -> None:
    native = elements(reference)
    if (
        len(native) != 1
        or native[0].family != basix.ElementFamily.Hermite
        or native[0].cell_type != basix.CellType.triangle
        or geometry.ambient_dimension(domain) != 2
    ):
        raise NotImplementedError("physical derivative DOFs require a planar Hermite triangle")


def cell_space(space: nodes.AbstractSpace, slot: int) -> nodes.AbstractSpace:
    """Restrict a finite element space to one cell, preserving its component law."""
    if (
        isinstance(space, nodes.Image)
        and isinstance(space.domain, nodes.Domain)
        and (data := spaces.transport(space)) is not None
    ):
        reference, law = data
        domain = space.domain
        w = variable("w", cell_space(reference, slot))
        T = forms.operator(geometry.pull_back(w, geometry.inverse(domain), law), w)
        return spaces.image(T)

    base, values = element_and_value(space)
    if base is None:
        raise ValueError("Expected one Basix element per cell")

    domain = base.domain
    if not isinstance(domain, nodes.AbstractReferenceCell | nodes.DisjointUnion):
        raise ValueError("Expected a reference topology")

    local = function_space(domain[slot].source, elements(base)[slot], scalar_type=base.scalar_type)
    return local if values is None else tensor_product_space(local, values)


def _local_expansion(
    space: nodes.AbstractSpace, factorise: bool
) -> tuple[nodes.Operator, nodes.AbstractSpace] | None:
    """Follow one field expansion unless native tensor factors were requested."""
    space = unconjugated_space(space)
    match space:
        case nodes.Image(E):
            if factorise and _descriptors(space):
                return None

        case nodes.TensorProductSpace(
            factors=(nodes.Image() as field, nodes.EuclideanSpace() as values)
        ) if not field.value_shape and not _descriptors(field):
            step = _local_expansion(field, factorise)
            return None if step is None else _componentwise(*step, values)

        case _:
            return None

    (source,) = E.argument_spaces
    if isinstance(source, tuple):
        raise ValueError("Expected one coefficient space per field")

    return E, source


def _componentwise(
    E: nodes.Operator, source: nodes.AbstractSpace, values: nodes.EuclideanSpace
) -> tuple[nodes.Operator, nodes.AbstractSpace]:
    """Apply a scalar expansion independently to each value component."""
    if isinstance(source, nodes.EuclideanSpace):
        blocked = spaces.euclidean_space(
            *source.value_shape, *values.value_shape, scalar_type=source.scalar_type
        )
    else:
        blocked = tensor_product_space(source, values)

    w = variable("w", blocked)
    axes = tuple(tensors.index(("component", i)) for i in range(len(values.value_shape)))
    component = E.expand_application((w[..., *axes],))
    return forms.operator(tensors.component_tensor(component, *axes), w), blocked


def basis(
    space: nodes.AbstractSpace, *, factorise: bool = False, cell: nodes.Inclusion | None = None
) -> nodes.Operator:
    """Return the linear operator taking real local coefficients to a field.

    The first coefficient axis follows Basix DOF ordering. A trailing value
    factor supplies the remaining axes. For example, a scalar P2 triangle
    with a two-component value factor takes an array of shape (6, 2).

    Spatial products take one axis per factor. With factorise=True this
    also applies to native elements with a Basix tensor product ordering.
    For a disjoint union, select a cell before constructing the basis.

    A field defined in terms of another field inherits its coefficients.
    Compose the declared expansions until the argument is a coefficient array.

    On a parametrised cell the result includes the transformation of the reference basis.
    Cubic Hermite triangles take physical Cartesian derivatives at each
    vertex. Apply the operator before lowering to retain their geometry dependence.

    >>> import basix
    >>> from uflx import forms
    >>> from uflx_basix import cells, spaces as basix_spaces
    >>> K = cells.cell(basix.CellType.triangle)
    >>> P2 = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    >>> V = basix_spaces.function_space(K, P2)
    >>> B = basix_spaces.basis(V)
    >>> d = forms.variable("d", B.argument_spaces[0])
    >>> u = forms.apply(B, d)
    >>> d.value_shape, u.value_shape
    ((6,), ())
    """
    from .basis import _cell_expansion

    domain = space.domain
    topology = reference_space(space).domain
    if isinstance(topology, nodes.DisjointUnion):
        raise ValueError("Select a cell before constructing its basis")

    step = _local_expansion(space, factorise)
    if step is None:
        return _cell_expansion(space, factorise)

    E, source = step
    if isinstance(source, nodes.EuclideanSpace):
        return E

    B = basis(source, factorise=factorise, cell=cell)
    if isinstance(domain, nodes.Domain) and spaces.transport(space) is not None:
        base, _ = element_and_value(source)
        if base is not None and any(d.native.interpolation_nderivs for d in _descriptors(base)):
            if cell is None or cell.target != domain or cell.source != source.domain:
                raise ValueError("Derivative DOFs require the physical cell")

            B = _physical_derivatives(B, base, cell)

    return forms.compose(E, B)


def _cell_field(field: nodes.Variable, slot: int) -> nodes.Variable:
    space = cell_space(reference_space(field.space), slot)
    return variable(("cell", field, slot), space)


def cell_fields(field: nodes.Variable) -> tuple[nodes.Variable, ...]:
    """Return the separate coefficient fields of a local topology in cell order."""
    topology = reference_space(field.space).domain
    if not isinstance(topology, nodes.DisjointUnion):
        return (field,)

    return tuple(_cell_field(field, i) for i in range(len(topology.cell_types)))


def function_space(
    domain: nodes.AbstractReferenceCell | nodes.DisjointUnion | nodes.Domain,
    *elements: FiniteElement,
    scalar_type: types.NumericalScalarType = "real",
) -> nodes.Image | nodes.FunctionSpace:
    """Declare a space on a named domain, reference topology or mesh.

    On a named domain, supply one element per reference cell. The map
    determines the physical value shape. On a reference topology, supply one element per cell slot
    in slot order. These spaces retain the native reference value shape.
    """
    if isinstance(domain, nodes.AbstractReferenceCell | nodes.DisjointUnion):
        if scalar_type not in ("real", "complex"):
            raise ValueError("numerical operand required")

        _check_elements(domain, elements)
        data = tuple(element_data(element) for element in elements)
        if isinstance(domain, BasixCell):
            E = _native_expansion(domain, data[0], scalar_type)
            return spaces.image(E)

        # A union has one expansion per cell. Defer the choice to cell_space.
        name = ", ".join(f"{e.cell_type.name} {e.family.name}{e.degree}" for e in elements)
        values = spaces.euclidean_space(*elements[0].value_shape, scalar_type=scalar_type)
        return spaces.function_space((name, data), domain, values)

    topology = domains.disjoint_union(*(cell(e.cell_type) for e in elements))
    reference = function_space(topology, *elements, scalar_type=scalar_type)
    if any(e.interpolation_nderivs > 0 for e in elements):
        _check_hermite_triangle(reference, domain)

    w = variable("w", reference)
    law = _law(elements[0].map_type)
    T = forms.operator(geometry.pull_back(w, geometry.inverse(domain), law), w)
    return spaces.image(T)


def _reference_law(space: nodes.AbstractSpace) -> types.TransformationLaw:
    """Get the component law shared by the cells of a reference space."""
    factors, _ = split_value(space)
    laws = {_law(e.map_type) for factor in factors for e in elements(factor)}
    if len(laws) != 1 or (len(factors) > 1 and laws != {composition}):
        raise ValueError("Expected a common reference field transformation")

    return laws.pop()


def hermite_basis(H: nodes.AbstractSpace, cell: nodes.Inclusion) -> nodes.Operator:
    """Expand physical vertex values and gradients into a reference field."""
    if not isinstance(cell.target, nodes.Domain) or cell.source != H.domain:
        raise ValueError("Derivative DOFs require a matching physical cell")

    base, value = element_and_value(H)
    if base is None or value is not None:
        raise ValueError("Expected a scalar Hermite reference element")

    return _physical_derivatives(basis(H), base, cell)


def _physical_derivatives(
    B: nodes.Operator, base: nodes.Image | nodes.FunctionSpace, cell: nodes.Inclusion
) -> nodes.Operator:
    from .basis import _hermite_transform

    assert isinstance(cell.target, nodes.Domain)
    _check_hermite_triangle(base, cell.target)
    (coefficients,) = B.argument_spaces
    assert isinstance(coefficients, nodes.EuclideanSpace)
    C = _hermite_transform(elements(base)[0], cell, coefficients)
    return forms.compose(B, C)

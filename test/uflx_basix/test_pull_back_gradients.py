# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import basix
import pytest

from uflx._src.algorithms.traversal import everywhere
from uflx._src.nodes import Inverse
from uflx.arithmetic import num
from uflx.calculus import gradient
from uflx.geometry import pull_back
from uflx.nodes import EuclideanSpace
from uflx_basix.cells import cell

from .meshes import square

K = cell(basix.CellType.triangle)
D, _, _, GEOMETRY = square(K)


def nodes(e):
    found = []
    everywhere(e, lambda n: found.append(n) or True)
    return found


def test_optimised_lowering_contracts_symmetric_gradients_before_pullback():
    from uflx.algorithms import lower_optimised
    from uflx.calculus import integral
    from uflx.forms import function
    from uflx.passes import lower
    from uflx.tensors import index, index_sum

    from ..uflx.spaces import space

    V = space("displacement", D, (2,), "real")
    A, B = (gradient(function(V, name), D) for name in ("u", "v"))
    i, j = index("i"), index("j")
    symmetric = B[i, j] + B[j, i]
    full = index_sum((A[i, j] + A[j, i]) * symmetric, (i, j))
    reduced = num(2.0) * index_sum(A[i, j] * symmetric, (i, j))
    original, expected = integral(full, D), integral(reduced, D)
    assert lower(original) is not lower(expected)
    result = lower_optimised(original)
    assert result is lower_optimised(expected)
    assert lower_optimised(result) is result


def test_gradient_transport_uses_only_the_selected_reference_cell():
    from uflx.forms import function
    from uflx.geometry import create_mesh
    from uflx.nodes import Gradient
    from uflx.passes import expand_pull_backs

    from ..uflx.spaces import space
    from .meshes import static_topology

    cells = (K, cell(basix.CellType.quadrilateral))
    topology = static_topology(cells, ((0, 1, 2), (1, 3, 4, 2)))
    X = function(space("chart", topology, (2,), "real"), "X")
    mesh = create_mesh(X, EuclideanSpace((2,), "real"))
    u = function(space("scalar", mesh, (), "real"), "u")

    for slot, reference in enumerate(cells):
        mapping = mesh[slot]
        result = expand_pull_backs(pull_back(gradient(u, mesh), mapping))
        assert result.domain is reference
        assert Gradient(pull_back(u, mapping), reference) in nodes(result)


def test_extension_can_request_transport_only_on_the_matching_mesh_cell():
    from uflx.calculus import coordinate
    from uflx.geometry import domain_map, transformation_law
    from uflx.nodes import AbstractDomain, AbstractExpression, AbstractReferenceCell
    from uflx.passes import expand_pull_backs

    class LocalField(AbstractExpression):
        identifier = "test.LocalField"
        is_terminal = True
        is_pointwise = False
        requires_matching_domains = False
        value_shape = (2,)
        free_indices = argument_spaces = ()
        scalar_type = "real"
        support: AbstractDomain
        reference: AbstractReferenceCell

        @property
        def domain(self):
            return self.support

        def expand_pullback(self, mapping):
            return coordinate(self.reference), transformation_law((), 0)

    assert expand_pull_backs(pull_back(LocalField(D, K), D[0])) is coordinate(K)
    other = cell(basix.CellType.quadrilateral)
    with pytest.raises(ValueError, match="different cell"):
        expand_pull_backs(pull_back(LocalField(D, other), D[0]))
    identity = domain_map(other, coordinate(other), other)
    with pytest.raises(ValueError, match="requires a mesh cell"):
        expand_pull_backs(pull_back(LocalField(other, other), identity))


def test_constant_gradient_preserves_embedding_shape():
    from uflx._src.nodes import Zero
    from uflx.geometry import cell_map, create_mesh
    from uflx.passes import expand_pull_backs
    from uflx.tensors import tensor

    embedded = create_mesh(
        tensor((D.coordinate_function[0], D.coordinate_function[1], num(0))),
        EuclideanSpace((3,), "real"),
    )
    original = pull_back(gradient(num(2j), embedded), cell_map(embedded, 0))
    result = expand_pull_backs(original)
    assert isinstance(result, Zero)
    assert result.value_shape == (3,)
    assert result.free_indices == original.free_indices
    assert result.scalar_type == "complex"


def test_constant_form_gradient_preserves_free_indices_and_argument_spaces():
    from uflx.forms import form, function
    from uflx.nodes import Zero
    from uflx.passes import expand_pull_backs
    from uflx.tensors import index

    V = EuclideanSpace((4,), "complex")
    u, i = function(V, "u"), index("i")
    slope = gradient(form(u[i], (u,)), D)
    assert expand_pull_backs(pull_back(slope, D[0])) is Zero(
        (D.ambient_domain.dimension,), ((i, 4),), (V,), "complex"
    )


def test_reference_constant_with_piola_mapping_is_not_a_physical_constant():
    from uflx._src.nodes import Zero
    from uflx.geometry import cell_map, push_forward, transformation_law
    from uflx.passes import expand_pull_backs
    from uflx.tensors import tensor

    mapped = push_forward(tensor((num(1), num(2))), D, transformation_law(("covariant",), 0))
    result = expand_pull_backs(pull_back(gradient(mapped, D), cell_map(D, 0)))
    assert not isinstance(result, Zero)
    assert any(isinstance(n, Inverse) for n in nodes(result))


def test_gradient_uses_the_expanded_value_of_a_node_pullback():
    from uflx.nodes import AbstractExpression, Zero
    from uflx.passes import expand_pull_backs

    reads = []

    class ConstantField(AbstractExpression):
        identifier = "test.ConstantField"
        is_terminal = True
        is_pointwise = False
        requires_matching_domains = False
        value_shape = free_indices = argument_spaces = ()
        domain = D
        scalar_type = "real"
        deferred: int

        def expand_pullback(self, mapping):
            reads.append((self, mapping))
            return pull_back(num(3), mapping) if self.deferred else num(3)

    cell = D[0]
    for field in (ConstantField(0), ConstantField(1)):
        value = pull_back(field, cell)
        slope = pull_back(gradient(field, D), cell)
        zero = Zero((D.ambient_domain.dimension,), (), (), "real")
        assert expand_pull_backs(value) is num(3)
        assert expand_pull_backs(slope) is zero
        # Both requests share the same completed field pullback in either order.
        for expression, expected in (
            (slope * value, zero * num(3)),
            (value * slope, num(3) * zero),
        ):
            reads.clear()
            assert expand_pull_backs(expression) is expected
            assert reads == [(field, cell)]

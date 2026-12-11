# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import basix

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

    class ConstantField(AbstractExpression):
        identifier = "test.ConstantField"
        is_terminal = True
        is_pointwise = False
        requires_matching_domains = False
        value_fields = index_fields = labels = binding_fields = scope = commuting = ()
        value_shape = free_indices = argument_spaces = ()
        domain = D
        scalar_type = "real"
        deferred: int

        def expand_pullback(self, mapping):
            return pull_back(num(3), mapping) if self.deferred else num(3)

    cell = D[0]
    for field in (ConstantField(0), ConstantField(1)):
        assert expand_pull_backs(pull_back(field, cell)) is num(3)
        assert expand_pull_backs(pull_back(gradient(field, D), cell)) is Zero(
            (D.ambient_domain.dimension,), (), (), "real"
        )

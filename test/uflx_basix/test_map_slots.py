# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""The map contracts use fixed local slots, independently of physical coordinates."""

from operator import getitem

import pytest

from uflx._src.maps import cell_map
from uflx._src.nodes import Integral, Sum
from uflx.arithmetic import num
from uflx.binding import replace
from uflx.calculus import coordinate, reference_integral
from uflx.domains import disjoint_union
from uflx.forms import variable
from uflx.geometry import Coordinates, cell_coordinates, parametrisation, pull_back
from uflx.nodes import Base, Inclusion
from uflx.passes import expand_pull_backs
from uflx.spaces import euclidean_space
from uflx.tensors import index, tensor

from ..uflx.sides import side
from ..uflx.spaces import space
from .cells import reference_simplex


class PlainCell(Base):
    identifier = "test.PlainCell"
    dimension = 2
    num_vertices = 3


def configuration():
    K, F = reference_simplex(2), reference_simplex(1)
    T = disjoint_union(K, K)
    S = side(T, F, (0, (1, 2)))
    return K, F, T, S


def test_cell_slots_have_no_indices_and_reconstruct_the_same_selection():
    K, _, T, _ = configuration()
    V = space("coordinates", T, (2,), "real")
    x, y = variable("x", V), variable("y", V)
    D, E = (
        parametrisation(x),
        parametrisation(y),
    )
    C = D[1]
    assert isinstance(C, Inclusion)
    assert C is cell_map(D.target, 1, x)
    assert C is not D[0]
    assert T[1] is cell_map(T, 1)
    assert T[1] is not D[1]
    assert C.construction_arguments == (D.target, 1, x)
    assert C.target is D.target and C.topology is T and C.source is K
    assert C.free_indices == ()
    assert cell_coordinates(C) is pull_back(x, T[1])
    assert replace(C, {x: y}) is E[1]
    assert expand_pull_backs(pull_back(coordinate(D.target), C)) is cell_coordinates(C)
    assert T[0] is not T[1]
    assert T[0].source is T[1].source is K
    assert T[0].construction_arguments == (T, 0, ())
    assert cell_coordinates(D[0]) is not cell_coordinates(D[1])
    with pytest.raises(TypeError, match="parametrised domain"):
        cell_coordinates(T[0])


@pytest.mark.parametrize("select", [cell_map, getitem])
@pytest.mark.parametrize("slot", [-1, 2])
def test_cell_slot_bounds(select, slot):
    _, _, T, _ = configuration()
    x = variable("x", space("coordinates", T, (2,), "real"))
    for parent in (T, parametrisation(x)):
        with pytest.raises(ValueError, match="invalid cell slot"):
            select(parent, slot) if parent is T or select is getitem else cell_map(
                parent.target, slot, x
            )


def test_cell_selection_rejects_array_indices_and_nonreference_cells():
    _, _, T, _ = configuration()
    x = variable("x", space("coordinates", T, (2,), "real"))
    for parent in (T, parametrisation(x)):
        for slot in (index("cell"), slice(None), (0,), True):
            with pytest.raises(TypeError):
                parent[slot]
        assert tuple(parent) == (parent[0], parent[1])
    with pytest.raises(TypeError, match="integer"):
        T[index("cell")]
    with pytest.raises(TypeError):
        cell_map(T, 0, 0)
    cell = PlainCell()
    with pytest.raises(TypeError, match="reference cell"):
        disjoint_union(cell)
    with pytest.raises(TypeError, match="reference cells"):
        disjoint_union(T.cell_types[0], cell)


def test_local_restrictions_on_topological_and_physical_cells():
    _K, F, T, S = configuration()
    x = variable("x", space("coordinates", T, (2,), "real"))
    D = parametrisation(x)
    ((_, A, _),) = S
    for parent in (T, D):
        assert A.source is F
        u = variable("u", space("field", parent[0].target))
        mapped = pull_back(pull_back(u, parent[0]), A)
        assert expand_pull_backs(mapped) is mapped
    with pytest.raises(ValueError, match="pull-back target differs"):
        pull_back(pull_back(x, D[0]), A)


def test_coordinate_map_families_keep_array_indices_but_mesh_expansion_has_no_cell_sum():
    K, _, T, _ = configuration()
    i = index("parameter")
    psi = tensor((num(1), num(2)))[i] * coordinate(K)
    A = Coordinates(K, psi, euclidean_space(2))
    assert A.free_indices == ((i, 2),)
    x = variable("x", space("coordinates", T, (2,), "real"))
    D = parametrisation(x)
    f = tensor((num(2), num(7)))[i]
    out = reference_integral(f, D)
    assert out.free_indices == ((i, 2),)
    assert isinstance(out, Sum)
    for slot, term in enumerate((out.first, out.second)):
        assert isinstance(term, Integral)
        assert term.expression.first is pull_back(f, D[slot])

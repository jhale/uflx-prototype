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
from uflx.calculus import coordinate
from uflx.forms import function, value_space
from uflx.geometry import cell_coordinates, coordinate_chart, domain_map, pull_back
from uflx.nodes import Base, Inclusion
from uflx.passes import expand_integrals, expand_pull_backs
from uflx.tensors import index, tensor

from ..testutil import integrate
from ..uflx.spaces import space
from .cells import reference_simplex
from .meshes import side_data, static_topology


class PlainCell(Base):
    identifier = "test.PlainCell"
    dimension = 2
    num_vertices = 3


def configuration():
    K, F = reference_simplex(2), reference_simplex(1)
    T = static_topology((K, K), ((0, 1, 2), (1, 3, 2)), ())
    S = static_topology((F,), ((1, 2),), ((("+", T, 0), ("-", T, 1)),))
    return K, F, T, S


def test_cell_slots_have_no_indices_and_reconstruct_the_same_selection():
    K, _, T, _ = configuration()
    V = space("coordinates", T, (2,), "real")
    x, y = function(V, "x"), function(V, "y")
    D, E = (
        coordinate_chart(x),
        coordinate_chart(y),
    )
    C = D[1]
    assert isinstance(C, Inclusion)
    assert C is cell_map(D, 1)
    assert C is not D[0]
    assert T[1] is cell_map(T, 1)
    assert T[1] is not D[1]
    assert C.construction_arguments == (D, 1)
    assert C.target is D and C.target.source is T and C.source is K
    assert C.free_indices == ()
    assert cell_coordinates(C) is pull_back(x, T[1])
    assert replace(C, {x: y}) is E[1]
    assert expand_pull_backs(pull_back(coordinate(D), C)) is cell_coordinates(C)
    assert T[0] is not T[1]
    assert T[0].source is T[1].source is K
    assert T[0].construction_arguments == (T, 0)
    assert cell_coordinates(D[0]) is not cell_coordinates(D[1])
    with pytest.raises(TypeError, match="physical chart"):
        cell_coordinates(T[0])


@pytest.mark.parametrize("select", [cell_map, getitem])
@pytest.mark.parametrize("slot", [-1, 2])
def test_cell_slot_bounds(select, slot):
    _, _, T, _ = configuration()
    x = function(space("coordinates", T, (2,), "real"), "x")
    for parent in (T, coordinate_chart(x)):
        with pytest.raises(ValueError, match="invalid cell slot"):
            select(parent, slot)


def test_cell_selection_rejects_array_indices_and_nonreference_cells():
    _, _, T, _ = configuration()
    x = function(space("coordinates", T, (2,), "real"), "x")
    for parent in (T, coordinate_chart(x)):
        for slot in (index("cell"), slice(None), (0,), True):
            with pytest.raises(TypeError):
                parent[slot]
        assert tuple(parent) == (parent[0], parent[1])
    with pytest.raises(TypeError, match="integer"):
        T[index("cell")]
    with pytest.raises(TypeError):
        cell_map(T, 0, 0)
    cell = PlainCell()
    plain = static_topology((cell,), ((0, 1, 2),), ())
    assert plain.dimension == 2 and plain.cell_types[0] is cell
    assert type(plain)(*plain.construction_arguments) is plain
    with pytest.raises(ValueError, match="reference cell"):
        plain[0]


def test_local_restrictions_on_topological_and_physical_cells():
    _K, F, T, S = configuration()
    x = function(space("coordinates", T, (2,), "real"), "x")
    D = coordinate_chart(x)
    A, _ = side_data(S, 0, "+")
    for parent in (T, D):
        assert A.source is F
        u = function(space("field", parent), "u")
        mapped = pull_back(pull_back(u, parent[0]), A)
        assert expand_pull_backs(mapped) is mapped
    with pytest.raises(ValueError, match="pull-back target differs"):
        pull_back(pull_back(x, D[0]), A)


def test_coordinate_map_families_keep_array_indices_but_mesh_expansion_has_no_cell_sum():
    K, _, T, _ = configuration()
    i = index("parameter")
    psi = tensor((num(1), num(2)))[i] * coordinate(K)
    A = domain_map(K, psi, value_space((2,)))
    assert A.free_indices == ((i, 2),)
    x = function(space("coordinates", T, (2,), "real"), "x")
    D = coordinate_chart(x)
    f = tensor((num(2), num(7)))[i]
    out = expand_integrals(integrate(f, D))
    assert out.free_indices == ((i, 2),)
    assert isinstance(out, Sum)
    for slot, term in enumerate((out.first, out.second)):
        assert isinstance(term.form, Integral)
        assert term.arguments[0].first is pull_back(f, D[slot])

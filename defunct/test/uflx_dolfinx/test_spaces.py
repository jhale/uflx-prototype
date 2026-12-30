"""Conversion of native DOLFINx spaces."""

import numpy as np
import pytest

from uflx import protocols

pytest.importorskip("dolfinx")
from dolfinx import fem, mesh
from mpi4py import MPI

import uflx_dolfinx
from uflx.forms import function


def test_space_from_native_elements(monkeypatch):
    square = mesh.create_unit_square(MPI.COMM_SELF, 2, 2)
    other = mesh.create_unit_square(MPI.COMM_SELF, 2, 2)
    assert square.name == other.name
    other_space = fem.functionspace(other, ("Lagrange", 1))
    spaces = [
        fem.functionspace(square, spec)
        for spec in [
            ("Lagrange", 1),
            ("Lagrange", 1, (2,)),
            ("N1curl", 1),
            ("Lagrange", 1, (2, 2), True),
        ]
    ]

    c = uflx_dolfinx.Constant(square, np.float64(1), name="c")
    assert c is not uflx_dolfinx.Constant(other, np.float64(1), name="c")

    def unexpected(*args):
        pytest.fail("space conversion consulted UFL metadata")

    native_clone = spaces[0].clone()
    monkeypatch.setattr(type(square), "ufl_domain", unexpected)
    monkeypatch.setattr(type(spaces[0]), "ufl_element", unexpected)
    scalar, vector, edge, symmetric = map(uflx_dolfinx.functionspace, spaces)
    clone = uflx_dolfinx.functionspace(native_clone)
    assert isinstance(scalar, protocols.MappedFunctionSpace)
    assert scalar is not clone and scalar.reference_space is clone.reference_space
    assert type(clone)(*clone.construction_arguments) is clone
    assert scalar.domain is vector.domain is edge.domain
    assert scalar.domain is not uflx_dolfinx.functionspace(other_space).domain
    square.name = "renamed"
    assert scalar is uflx_dolfinx.functionspace(spaces[0])
    assert c is uflx_dolfinx.Constant(square, np.float64(1), name="c")
    assert scalar.value_shape == ()
    assert vector.value_shape == edge.value_shape == (2,)
    scalar_basis, components = vector.reference_space.factors
    assert scalar_basis.num_dofs == 3 and components.value_shape == (2,)
    assert edge.reference_space.num_dofs == 3
    assert symmetric.native_shape == (2, 2)
    assert symmetric.value_shape == (3,)
    assert symmetric.reference_space.factors[0] is scalar.reference_space
    assert vector.unpack(vector.pack(function(vector, "u"))) is function(vector, "u")

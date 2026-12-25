"""Compare both real cell-kernel ABIs with DOLFINx's native Poisson assembly."""

import basix
import jax
import numpy as np
import pytest

from uflx import protocols

pytest.importorskip("dolfinx")
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI

import uflx_dolfinx
from uflx.calculus import gradient, integral
from uflx.forms import form, function, value_space
from uflx.passes import lower
from uflx_extensions.quadrature import apply_quadrature


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("x64_enabled", [False, True])
def test_poisson_assembly_precision(dtype, x64_enabled):
    square = mesh.create_unit_square(MPI.COMM_SELF, 2, 2, dtype=dtype)
    square.geometry.x[:, 0] += 0.375 * square.geometry.x[:, 1]
    P1 = fem.functionspace(square, ("Lagrange", 1))
    trial_space = P1.clone()
    u = function(uflx_dolfinx.functionspace(trial_space), "u")
    v = function(uflx_dolfinx.functionspace(P1), "v")
    k = uflx_dolfinx.Function(P1, name="k")
    k.interpolate(lambda x: 1 + x[0])
    assert uflx_dolfinx.Function(P1, name="k") is k
    assert uflx_dolfinx.Function(P1, name="other").data is not k.data
    c = uflx_dolfinx.Constant(square, dtype(2), name="c")
    domain = v.domain
    a = integral(c * k * (gradient(v, domain) @ gradient(u, domain)), domain)
    rule = basix.make_quadrature(square.basix_cell(), degree=1)
    a = form(apply_quadrature(lower(a), *rule), (v, u))
    with jax.enable_x64(x64_enabled):
        if (dtype == np.float64) != x64_enabled:
            with pytest.raises(ValueError, match="JAX_ENABLE_X64"):
                uflx_dolfinx.form(a)
            return
        other_dtype = np.float32 if dtype == np.float64 else np.float64
        with pytest.raises(ValueError, match=f"constant has dtype .*expected {np.dtype(dtype)}"):
            uflx_dolfinx.Constant(square, other_dtype(2), name="c")
        bound = uflx_dolfinx.form(a)
        assert bound.function_spaces[0] is P1
        assert bound.function_spaces[1] is trial_space
        A = fem.assemble_matrix(bound)
    native = (
        c.data
        * k.data
        * ufl.inner(ufl.grad(ufl.TrialFunction(trial_space)), ufl.grad(ufl.TestFunction(P1)))
        * ufl.dx
    )
    expected = fem.assemble_matrix(fem.form(native, dtype=dtype))
    assert A.data.dtype == dtype
    tol = 20 * np.finfo(dtype).eps
    np.testing.assert_allclose(A.data, expected.data, rtol=tol, atol=tol)
    other = uflx_dolfinx.Constant(square, dtype(2), name="other")
    c.value[...] = 4
    assert uflx_dolfinx.Constant(square, dtype(2), name="c") is c
    assert c.value == 4 and other.value == 2
    np.testing.assert_allclose(fem.assemble_matrix(bound).data, 2 * A.data, rtol=tol, atol=tol)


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


def test_symmetric_p2_tetrahedron():
    from uflx.geometry import pull_back
    from uflx.tensors import index, index_sum
    from uflx_basix.interpolation import interpolate
    from uflx_jax_compiler.interpreter import trace

    cube = mesh.create_unit_cube(MPI.COMM_SELF, 1, 1, 1)
    V = fem.functionspace(cube, ("Lagrange", 2, (3, 3), True))
    S = uflx_dolfinx.functionspace(V)
    scalar, components = S.reference_space.factors
    assert components.value_shape == (6,)
    assert scalar.elements[0].value_size == 1
    # Deliberately unequal off-diagonal entries distinguish selection from averaging.
    data = np.arange(9.0).reshape(3, 3)
    with jax.enable_x64(True):
        A = function(value_space((3, 3)), "A")
        interpolant = S.unpack(interpolate(S.pack(A), S))
        cell = S.domain[0]
        local = lower(pull_back(interpolant, cell))
        actual = trace(local, A, cell.source)(data, np.array([0.1, 0.2, 0.3]))
        np.testing.assert_allclose(actual, np.tril(data) + np.tril(data, -1).T, atol=1e-12)

        stress = uflx_dolfinx.Function(V, name="stress")
        stress.x.array[:] = np.arange(stress.x.array.size) + 1
        test = function(S, "test")
        sigma, tau = S.unpack(stress), S.unpack(test)
        i, j = index("i"), index("j")
        load = integral(index_sum(sigma[i, j] * tau[i, j], (i, j)), S.domain)
        rule = basix.make_quadrature(cube.basix_cell(), degree=4)
        discrete = uflx_dolfinx.form(form(apply_quadrature(lower(load), *rule), (test,)))
    native = fem.form(ufl.inner(stress.data, ufl.TestFunction(V)) * ufl.dx)
    np.testing.assert_allclose(
        fem.assemble_vector(discrete).array, fem.assemble_vector(native).array, atol=1e-12
    )


def test_symmetric_tensor_load_matches_native_assembly():
    square = mesh.create_unit_square(MPI.COMM_SELF, 2, 2)
    V = fem.functionspace(square, ("Lagrange", 1, (2, 2), True))
    stress = uflx_dolfinx.Function(V, name="stress")
    stress.x.array[:] = np.arange(stress.x.array.size) + 1
    S = uflx_dolfinx.functionspace(V)
    test = function(S, "test")
    sigma, tau = S.unpack(stress), S.unpack(test)
    load = integral(sigma[1, 0] * tau[0, 1] + sigma[1, 1] * tau[0, 0], test.domain)
    rule = basix.make_quadrature(square.basix_cell(), degree=2)
    with jax.enable_x64(True):
        discrete = uflx_dolfinx.form(form(apply_quadrature(lower(load), *rule), (test,)))

    v = ufl.TestFunction(V)
    native = fem.form((stress.data[1, 0] * v[0, 1] + stress.data[1, 1] * v[0, 0]) * ufl.dx)
    np.testing.assert_allclose(
        fem.assemble_vector(discrete).array, fem.assemble_vector(native).array
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_poisson_action_with_live_coefficient_gradient(dtype):
    square = mesh.create_unit_square(MPI.COMM_SELF, 2, 2, dtype=dtype)
    V = fem.functionspace(square, ("Lagrange", 1))
    kappa = uflx_dolfinx.Function(V, name="kappa")
    v = function(uflx_dolfinx.functionspace(V), "v")
    L = integral(gradient(kappa, v.domain) @ gradient(v, v.domain), v.domain)
    rule = basix.make_quadrature(square.basix_cell(), degree=1)
    with jax.enable_x64(dtype == np.float64):
        load = uflx_dolfinx.form(form(apply_quadrature(lower(L), *rule), (v,)))
    native = fem.form(
        ufl.inner(ufl.grad(kappa.data), ufl.grad(ufl.TestFunction(V))) * ufl.dx, dtype=dtype
    )
    for scale in (1, -2):
        kappa.interpolate(lambda x: scale * (x[0] + x[0] * x[1]))
        expected = fem.assemble_vector(native).array
        assert np.linalg.norm(expected) > 0
        tol = 20 * np.finfo(dtype).eps
        np.testing.assert_allclose(fem.assemble_vector(load).array, expected, rtol=tol, atol=tol)

# SPDX-License-Identifier: MIT
"""Regression checks for explicit basis bindings on a single reference cell."""

import basix
import pytest

from examples import symbolic_basis as p
from uflx import algorithms, binding, calculus, forms, optimisation, tensors
from uflx_basix import discretisation, sampling, spaces, tabulation
from uflx_basix.basis import BasixBasis
from uflx_extensions.quadrature import apply_quadrature, discrete_integral


def prepare(a, E, Q=p.Q):
    local = discretisation.compose(a, E, E)
    return apply_quadrature(optimisation.lower_optimised(local), Q)


def check(native, symbolic, field, element):
    assert not any(isinstance(n, BasixBasis) for n in algorithms.walk(symbolic))
    assert field in symbolic.free_functions
    evaluated, tables = sampling.sample(symbolic, {field: element})
    blocks = optimisation.extract_blocks(evaluated)
    ref_form, expected = sampling.sample(native)
    ref = optimisation.extract_blocks(ref_form)
    (A,) = blocks.values()
    (matrix,) = ref.values()
    assert field not in forms.form(A).free_functions
    assert A == matrix
    assert dict(tables) == dict(expected)
    assert tables.sources == expected.sources
    assert tuple(tables) == tuple(expected)
    return A, tables


def test_poisson(monkeypatch):
    Vh = spaces.function_space(p.K, p.P2)
    native = prepare(p.a, spaces.basis(Vh))
    _, tables = check(native, p.sampled, p.B, p.P2)

    # Native basis construction is deliberately disabled during the explicit path.
    def forbidden(*args, **kwargs):
        pytest.fail("Constructed a BasixBasis node")

    monkeypatch.setattr(BasixBasis, "_validate", forbidden)
    monkeypatch.setattr(spaces, "basis", forbidden)
    grouped, group_tables = sampling.sample(p.sampled, {p.B: p.P2})
    assert tuple(group_tables) == tuple(tables)
    assert set(grouped.free_functions) == set(tables)


def test_same_space():
    Vh = spaces.function_space(p.K, p.P2)
    W = forms.tensor_product(Vh, forms.value_space((6,)))
    B = forms.function(W, "basis1")
    f = forms.function(W, "f")
    E = forms.form(B @ p.d, p.d)
    integrand = f[0] * (p.v * p.u + p.energy)
    a = forms.form(calculus.integral(integrand, p.K), p.v, p.u)
    native = prepare(a, spaces.basis(Vh))
    symbolic = prepare(a, E)
    assert set(symbolic.free_functions) == {f, B}
    A, tables = check(native, symbolic, B, p.P2)
    assert len(tables) == 2
    fixed = binding.value_substitution(tables)(A)
    assert forms.form(fixed).free_functions == (discretisation.dofs(f),)


def test_hessians():
    i, j = tensors.index("i"), tensors.index("j")
    Hv = calculus.gradient(calculus.gradient(p.v))
    Hu = calculus.gradient(calculus.gradient(p.u))
    h = tensors.index_sum(Hv[i, j] * Hu[i, j], i, j)
    a = forms.form(calculus.integral(h + p.v * p.u, p.K), p.v, p.u)
    native = prepare(a, spaces.basis(spaces.function_space(p.K, p.P2)))
    symbolic = prepare(a, p.E)
    _, tables = check(native, symbolic, p.B, p.P2)
    assert [s.order for s in tables.sources.values() if isinstance(s, tabulation.BasisTable)] == [2]


@pytest.mark.parametrize("family", [basix.ElementFamily.N1E, basix.ElementFamily.RT])
def test_vector(family):
    element = basix.create_element(family, p.K.cell_type, 2)
    U = forms.function_space("U", p.K, (2,))
    u, v = (forms.function(U, k) for k in ("u", "v"))
    a = forms.form(calculus.integral(v @ u, p.K), v, u)
    d = forms.function(forms.value_space((element.dim,)), "d")
    B = forms.function(forms.function_space("basis", p.K, (element.dim, 2)), "B")
    i = tensors.index("i")
    E = forms.form(tensors.index_sum(d[i] * B[i], i), d)
    native = prepare(a, spaces.basis(spaces.function_space(p.K, element)))
    check(native, prepare(a, E), B, element)


def test_two_grids():
    Q2 = discrete_integral(forms.dual_space(p.V), basix.make_quadrature(p.K.cell_type, 2))

    def both(E):
        a = prepare(p.a, E)
        b = prepare(p.a, E, Q2)
        v, u = a.bound()
        return forms.form(a.opened.body + b.expand_application((v, u)), v, u)

    native = both(spaces.basis(spaces.function_space(p.K, p.P2)))
    actual = both(p.E)
    _, tables = check(native, actual, p.B, p.P2)
    assert len(tables) == 4


def test_invalid_bindings():
    wrong = basix.create_element(basix.ElementFamily.P, p.K.cell_type, 1)
    with pytest.raises(ValueError, match="DOF axis"):
        sampling.sample(p.sampled, {p.B: wrong})
    interval = basix.create_element(basix.ElementFamily.P, basix.CellType.interval, 2)
    with pytest.raises(ValueError, match="reference cell"):
        sampling.sample(p.sampled, {p.B: interval})
    with pytest.raises(ValueError, match="free basis field"):
        sampling.sample(p.sampled, {p.d: p.P2})
    with pytest.raises(ValueError, match="coefficient data"):
        sampling.sample(p.sampled, {p.B: p.P2}, coefficients={p.B: p.d})


def test_physical_poisson():
    """A P1 geometry and P2 trial and test functions share one sampling grid."""
    from uflx import domains, geometry

    P1 = basix.create_element(basix.ElementFamily.P, p.K.cell_type, 1)
    B1 = forms.function(forms.function_space("W1", p.K, (3,)), "B1")
    X = forms.function(forms.value_space((3, 2)), "X")

    def assemble(explicit):
        if explicit:
            x = tensors.transpose(X) @ B1
        else:
            S = forms.tensor_product(spaces.function_space(p.K, P1), forms.value_space((2,)))
            x = forms.partial(spaces.basis(S), X)

        M = domains.parametrised_domain(x)
        V = forms.function_space("V", M, ())
        v, u = (forms.function(V, name) for name in ("v", "u"))
        a = forms.form(calculus.integral(calculus.gradient(v) @ calculus.gradient(u), M), v, u)

        if explicit:
            field = geometry.push_forward(p.d @ p.B, M, geometry.composition)
            E = forms.form(field, p.d)
        else:
            E = spaces.basis(spaces.function_space(M, p.P2))

        sampled = prepare(a, E)
        if explicit:
            assert not any(isinstance(n, BasixBasis) for n in algorithms.walk(sampled))
            assert set(sampled.free_functions) == {p.B, B1, X}
            evaluated, tables = sampling.sample(sampled, {p.B: p.P2, B1: P1})
            blocks = optimisation.extract_blocks(evaluated)
        else:
            evaluated, tables = sampling.sample(sampled)
            blocks = optimisation.extract_blocks(evaluated)

        A = binding.value_substitution(tables)(blocks[evaluated.bound()])
        assert forms.form(A).free_functions == (X,)
        return A, dict(tables)

    symbolic = assemble(True)
    assert symbolic == assemble(False)

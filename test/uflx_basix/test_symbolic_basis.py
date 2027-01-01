# SPDX-License-Identifier: MIT
"""Regression checks for explicit basis bindings on a single reference cell."""

import basix
import pytest

from examples import symbolic_basis as p
from uflx import binding, calculus, forms, optimisation, spaces, tensors
from uflx.calculus import reference_integral
from uflx.geometry import parametrisation
from uflx_basix import discretisation, sampling, tabulation
from uflx_basix import spaces as basix_spaces
from uflx_extensions.quadrature import apply_quadrature, discrete_integral


def prepare(a, E, Q=p.Q):
    local = forms.compose(a, E, E)
    return apply_quadrature(optimisation.lower_optimised(local), Q)


def check(native, symbolic, field, element):
    assert field in symbolic.free_variables
    evaluated, tables = sampling.sample(symbolic, {field: element})
    blocks = optimisation.extract_blocks(evaluated)
    ref_form, expected = sampling.sample(native)
    ref = optimisation.extract_blocks(ref_form)
    (A,) = blocks.values()
    (matrix,) = ref.values()
    assert field not in forms.operator(A).free_variables
    assert A == matrix
    assert dict(tables) == dict(expected)
    assert tables.sources == expected.sources
    assert tuple(tables) == tuple(expected)
    return A, tables


def test_poisson(monkeypatch):
    Vh = basix_spaces.function_space(p.K, p.P2)
    native = prepare(p.a, basix_spaces.basis(Vh))
    _, tables = check(native, p.sampled, p.B, p.P2)

    # Native basis construction is deliberately disabled during the explicit path.
    def forbidden(*args, **kwargs):
        pytest.fail("Constructed an implicit basis")

    monkeypatch.setattr(basix_spaces, "basis", forbidden)
    grouped, group_tables = sampling.sample(p.sampled, {p.B: p.P2})
    assert tuple(group_tables) == tuple(tables)
    assert set(grouped.free_variables) == set(tables)


def test_same_space():
    Vh = basix_spaces.function_space(p.K, p.P2)
    W = spaces.tensor_product_space(Vh, spaces.euclidean_space(6))
    B = forms.variable("basis1", W)
    f = forms.variable("f", W)
    E = forms.operator(B @ p.d, p.d)
    integrand = f[0] * (p.v * p.u + p.energy)
    a = forms.operator(calculus.integral(integrand, p.K), p.v, p.u)
    native = prepare(a, basix_spaces.basis(Vh))
    symbolic = prepare(a, E)
    assert set(symbolic.free_variables) == {f, B}
    A, tables = check(native, symbolic, B, p.P2)
    assert len(tables) == 2
    fixed = binding.value_substitution(tables)(A)
    assert forms.operator(fixed).free_variables == (discretisation.dofs(f),)


def test_hessians():
    i, j = tensors.index("i"), tensors.index("j")
    Hv = calculus.gradient(calculus.gradient(p.v))
    Hu = calculus.gradient(calculus.gradient(p.u))
    h = tensors.index_sum(Hv[i, j] * Hu[i, j], i, j)
    a = forms.operator(calculus.integral(h + p.v * p.u, p.K), p.v, p.u)
    native = prepare(a, basix_spaces.basis(basix_spaces.function_space(p.K, p.P2)))
    symbolic = prepare(a, p.E)
    _, tables = check(native, symbolic, p.B, p.P2)
    assert [s.order for s in tables.sources.values() if isinstance(s, tabulation.BasisTable)] == [2]


@pytest.mark.parametrize("family", [basix.ElementFamily.N1E, basix.ElementFamily.RT])
def test_vector(family):
    element = basix.create_element(family, p.K.cell_type, 2)
    U = spaces.function_space("U", p.K, spaces.euclidean_space(2))
    u, v = (forms.variable(k, U) for k in ("u", "v"))
    a = forms.operator(calculus.integral(v @ u, p.K), v, u)
    d = forms.variable("d", spaces.euclidean_space(element.dim))
    B = forms.variable(
        "B", spaces.function_space("basis", p.K, spaces.euclidean_space(element.dim, 2))
    )
    i = tensors.index("i")
    E = forms.operator(tensors.index_sum(d[i] * B[i], i), d)
    native = prepare(a, basix_spaces.basis(basix_spaces.function_space(p.K, element)))
    check(native, prepare(a, E), B, element)


def test_two_grids():
    Q2 = discrete_integral(spaces.dual_space(p.V), basix.make_quadrature(p.K.cell_type, 2))

    def both(E):
        a = prepare(p.a, E)
        b = prepare(p.a, E, Q2)
        v, u = a.bound()
        return forms.operator(a.opened.body + b.expand_application((v, u)), v, u)

    native = both(basix_spaces.basis(basix_spaces.function_space(p.K, p.P2)))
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
    from uflx import geometry

    P1 = basix.create_element(basix.ElementFamily.P, p.K.cell_type, 1)
    B1 = forms.variable("B1", spaces.function_space("W1", p.K, spaces.euclidean_space(3)))
    X = forms.variable("X", spaces.euclidean_space(3, 2))

    def assemble(explicit):
        if explicit:
            x = tensors.transpose(X) @ B1
        else:
            S = spaces.tensor_product_space(
                basix_spaces.function_space(p.K, P1), spaces.euclidean_space(2)
            )
            x = forms.apply(basix_spaces.basis(S), X)

        M = parametrisation(x)
        V = spaces.function_space("V", M.target, spaces.euclidean_space())
        v, u = (forms.variable(name, V) for name in ("v", "u"))
        a = forms.operator(reference_integral(calculus.gradient(v) @ calculus.gradient(u), M), v, u)

        if explicit:
            field = geometry.pull_back(p.d @ p.B, geometry.inverse(M.target), geometry.composition)
            E = forms.operator(field, p.d)
        else:
            E = basix_spaces.basis(basix_spaces.function_space(M.target, p.P2))

        sampled = prepare(a, E)
        if explicit:
            assert set(sampled.free_variables) == {p.B, B1, X}
            evaluated, tables = sampling.sample(sampled, {p.B: p.P2, B1: P1})
            blocks = optimisation.extract_blocks(evaluated)
        else:
            evaluated, tables = sampling.sample(sampled)
            blocks = optimisation.extract_blocks(evaluated)

        A = binding.value_substitution(tables)(blocks[evaluated.bound()])
        assert forms.operator(A).free_variables == (X,)
        return A, dict(tables)

    symbolic = assemble(True)
    assert symbolic == assemble(False)


def test_symmetric_fields_and_their_discrete_image():
    # Three independent components at each point.
    X = spaces.euclidean_space(3)
    c = forms.variable("c", X)
    row0 = tensors.tensor((c[0], c[1]))
    row1 = tensors.tensor((c[1], c[2]))
    E = forms.operator(tensors.tensor((row0, row1)), c)
    S = spaces.image(E)
    V = spaces.function_space("stress", p.K, S)
    assert V.values is S
    assert spaces.expansion(V).argument_spaces == (V,)

    # Six spatial basis functions, each carrying one symmetric value.
    d = forms.variable("d", spaces.euclidean_space(6, 3))
    i = tensors.index("i")
    field = tensors.index_sum(p.B[i] * forms.apply(E, d[i]), i)
    B = forms.operator(field, d, target=V)
    Vh = spaces.image(B)

    assert Vh.domain == V.domain == p.K
    assert Vh.value_shape == V.value_shape == (2, 2)
    assert spaces.expansion(Vh).target is V

    stress = forms.variable("stress", Vh)
    assert discretisation.dofs(stress).space == d.space
    local = discretisation.discretise(forms.operator(stress, stress))
    assert local.argument_spaces == (d.space,)
    result = optimisation.lower_optimised(forms.apply(local, d))
    assert optimisation.optimise(result[0, 1]) == optimisation.optimise(result[1, 0])

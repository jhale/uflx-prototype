"""Separate change of variables, operator realisation and field transport.

Run from the UFLx checkout with PYTHONPATH=src:.:../ffcx-private.
All stages return UFLx operators. The comparisons below also compile the
resulting local forms with the sibling FFCx checkout.
"""

from functools import Placeholder

import basix
import ffcx

from uflx import analysis, binding, calculus, domains, forms, geometry, optimisation, passes, spaces
from uflx_basix import cells, discretisation, facets, interpolation, sampling
from uflx_basix import spaces as fe
from uflx_basix.discretisation import interpolate, on_facet, reference_fields
from uflx_basix.spaces import hermite_basis
from uflx_extensions import quadrature


def check(dim, ambient, degree, name):
    shape = basix.CellType.triangle if dim == 2 else basix.CellType.tetrahedron
    K = cells.cell(shape)
    plane = spaces.euclidean_space(ambient)
    D = domains.domain("Ω", dim, plane)
    p = basix.create_element(basix.ElementFamily.P, shape, degree)
    x = forms.variable("x", spaces.tensor_product_space(fe.function_space(K, p), plane))
    element = basix.create_element(getattr(basix.ElementFamily, name), shape, 2)
    W = spaces.function_space("W", D, spaces.euclidean_space() if name == "P" else plane)
    v, u = (forms.variable(label, W) for label in "vu")
    diff = {"P": calculus.gradient, "RT": calculus.divergence, "N1E": calculus.curl}[name]
    du, dv = diff(u), diff(v)
    energy = du @ dv if du.value_shape else du * dv
    if name != "P":
        energy = energy + v @ u
    a = forms.operator(calculus.integral(energy, D), v, u)
    V = fe.function_space(D, element)
    P = spaces.expansion(V)
    old = geometry.change_variables(forms.compose(binding.replace(a, {W: V}), P, P), x)
    reference = {W: fe.function_space(K, element)}
    changed = geometry.change_variables(a, x)
    new = reference_fields(changed, reference)
    assert passes.lower(new) is passes.lower(old)
    assert optimisation.lower_optimised(new) is optimisation.lower_optimised(old)
    assert new.free_variables == (x,)
    assert changed.argument_spaces == a.argument_spaces
    assert new.argument_spaces == (reference[W], reference[W])
    if name == "P":
        # Scalar control: ordinary substitution after expanding pull-backs.
        cell = geometry.cell_map(D, 0, x)
        body, arguments = binding.open_scope(
            passes.expand_pull_backs(geometry.change_variables(a, x))
        )
        slots = tuple(forms.variable(label, reference[W]) for label in "vu")
        replacements = {
            geometry.pull_back(w, cell): h for w, h in zip(arguments, slots, strict=True)
        }
        plain = forms.operator(binding.replace(body, replacements), *slots)
        assert passes.lower(plain) is passes.lower(old)
    print(dim, ambient, degree, name, "matched")
    return old, new, x


def source(a, x, *coefficients):
    K = a.opened.body.integration_domain
    W = spaces.function_space("W", K, spaces.euclidean_space())
    rule = basix.make_quadrature(K.cell_type, 6)
    dx = quadrature.discrete_integral(spaces.dual_space(W), rule)
    local = discretisation.discretise(optimisation.lower_optimised(a))
    sampled = quadrature.apply_quadrature(optimisation.optimise(local), dx)
    evaluated, tables = sampling.sample(sampled)
    blocks = analysis.extract_blocks(evaluated)
    fixed = binding.value_substitution(tables)
    inputs = tuple(
        discretisation.dofs(c) for field in (x, *coefficients) for c in fe.cell_fields(field)
    )
    return ffcx.compile_c(*(forms.operator(fixed(block), *inputs) for block in blocks.values()))


def vector_derivatives():
    """Divergence and curl also occur on fields with ordinary scalar components."""
    from examples import poisson as p

    W = spaces.function_space("velocity", p.D, p.plane)
    H = spaces.tensor_product_space(fe.function_space(p.K, p.p2), p.plane)
    V = spaces.tensor_product_space(fe.function_space(p.D, p.p2), p.plane)
    u = forms.variable("u", W)
    for diff in (calculus.divergence, calculus.curl):
        a = forms.operator(calculus.integral(diff(u), p.D), u)
        changed = geometry.change_variables(a, p.x)
        new = reference_fields(changed, {W: H})
        old = forms.compose(binding.replace(a, {W: V}), spaces.expansion(V))
        assert passes.lower(new) is passes.lower(geometry.change_variables(old, p.x))
        print("Vector Lagrange", diff.__name__, "matched")


def mixed(family):
    K = cells.cell(basix.CellType.triangle)
    plane = spaces.euclidean_space(2)
    D = domains.domain("Ω", 2, plane)
    V = spaces.function_space("V", D, plane)
    Q = spaces.function_space("Q", D, spaces.euclidean_space())
    tau, v = forms.variable("test", (V, Q))
    sigma, u = forms.variable("trial", (V, Q))
    body = tau @ sigma + calculus.divergence(tau) * u + v * calculus.divergence(sigma)
    a = forms.operator(calculus.integral(body, D), (tau, v), (sigma, u))
    flux = basix.create_element(family, K.cell_type, 2)
    scalar = basix.create_element(basix.ElementFamily.P, K.cell_type, 1, discontinuous=True)
    p2 = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    x = forms.variable("x", spaces.tensor_product_space(fe.function_space(K, p2), plane))
    pair = (flux, scalar)
    reference = {V: fe.function_space(K, flux), Q: fe.function_space(K, scalar)}
    changed = geometry.change_variables(a, x)
    new = reference_fields(changed, reference)
    Vh, Qh = (fe.function_space(D, e) for e in pair)
    P = spaces.expansion(Vh), spaces.expansion(Qh)
    old = geometry.change_variables(forms.compose(binding.replace(a, {V: Vh, Q: Qh}), P, P), x)
    assert passes.lower(old) is passes.lower(new)
    assert source(old, x) == source(new, x)
    print("Mixed", family.name, "graph and C matched")

    summed = forms.operator(
        calculus.integral(calculus.divergence(tau + sigma) * v, D), (tau, sigma), v
    )
    changed = geometry.change_variables(summed, x)
    new = reference_fields(changed, reference)
    physical = binding.replace(summed, {V: Vh, Q: Qh})
    old = geometry.change_variables(forms.compose(physical, (P[0], P[0]), P[1]), x)
    assert passes.lower(old) is passes.lower(new)
    print("Flux sum", family.name, "matched")


def physical_facet(a, V, element, sides):
    from examples import sipg as s

    Vh = fe.function_space(s.D, element, element)
    P = spaces.expansion(Vh)
    substitutions = facets.trace_substitutions(s.F, sides)
    substitutions[s.n_plus], substitutions[s.n_minus] = (
        geometry.conormal(*side, domain=s.F) for side in sides
    )
    ref = binding.replace(a, substitutions | {V: Vh})
    old = geometry.change_variables(
        forms.compose(ref, *(P,) * a.arity), facets.interface_coordinates(sides)
    )
    return binding.replace(old, facets.measure_substitution(sides))


def interior_penalty(degree):
    from examples import sipg as s

    coordinate_element = basix.create_element(basix.ElementFamily.P, s.triangle, degree)
    X = spaces.tensor_product_space(
        fe.function_space(s.T, coordinate_element, coordinate_element), s.plane
    )
    x = forms.variable("x", X)
    sides = tuple(
        facets.subentity(
            geometry.cell_map(s.D, i, x),
            dimension=1,
            local_entity=s.edges[i],
            permutation=s.flips[i],
        )
        for i in range(2)
    )
    H = fe.function_space(s.T, s.dg1, s.dg1)
    traces = on_facet(s.a, sides)
    new = reference_fields(traces, {s.V: H})
    old = physical_facet(s.a, s.V, s.dg1, sides)
    assert passes.lower(old) is passes.lower(new)
    assert optimisation.lower_optimised(old) is optimisation.lower_optimised(new)
    assert source(old, x) == source(new, x)
    print("SIPG", degree, "graph and C matched", flush=True)
    dx = forms.variable("dx", X)
    assert passes.lower(calculus.directional_derivative(old, x, dx)) is passes.lower(
        calculus.directional_derivative(new, x, dx)
    )
    print("SIPG shape derivative matched")


def flux_trace():
    """Check the normal jump of an H(div) field across two oriented traces."""
    from examples import sipg as s

    V = spaces.function_space("V", s.D, s.plane)
    u, v = (forms.variable(name, V) for name in "uv")

    def jump(w):
        p, m = geometry.traces(w, s.F)
        return p @ s.n_plus + m @ s.n_minus

    a = forms.operator(calculus.integral(jump(u) * jump(v), s.F), v, u)
    e = basix.create_element(basix.ElementFamily.RT, s.triangle, 1, discontinuous=True)
    traces = on_facet(a, s.sides)
    new = reference_fields(traces, {V: fe.function_space(s.T, e, e)})
    old = physical_facet(a, V, e, s.sides)
    assert passes.lower(old) is passes.lower(new)
    assert source(old, s.x) == source(new, s.x)
    print("Normal flux jump graph and C matched")


def coefficients():
    """Compare automatic coefficient reads with explicit partial application."""
    from examples import poisson as p

    W = spaces.function_space("W", p.D, spaces.euclidean_space())
    v, u, k, b = (forms.variable(i, W) for i in "vukb")
    energy = k * (calculus.gradient(v) @ calculus.gradient(u)) + b * u * v
    body = calculus.integral(energy, p.D)
    a = forms.operator(body, v, u)
    H = fe.function_space(p.K, p.p2)
    changed = geometry.change_variables(a, p.x)
    new = reference_fields(changed, {W: H})
    kh, bh = (forms.variable(("reference", w), H) for w in (k, b))
    assert set(new.free_variables) == {kh, bh, p.x}

    V = fe.function_space(p.D, p.p2)
    P = spaces.expansion(V)
    full = binding.replace(forms.operator(body, v, u, k, b), {W: V})
    reference = geometry.change_variables(forms.compose(full, P, P, P, P), p.x)
    old = passes.expand_applications(forms.apply(reference, Placeholder, Placeholder, kh, bh))
    assert passes.lower(old) is passes.lower(new)
    assert source(old, p.x, kh, bh) == source(new, p.x, kh, bh)
    print("Two free coefficients matched")


def facet_coefficient():
    from examples import sipg as s

    k = forms.variable("k", s.V)
    kp, km = geometry.traces(k, s.F)
    body = calculus.integral((kp + km) * s.integrand, s.F)
    a = forms.operator(body, s.v, s.u)
    H = fe.function_space(s.T, s.dg1, s.dg1)
    traces = on_facet(a, s.sides)
    new = reference_fields(traces, {s.V: H})
    kh = forms.variable(("reference", k), H)
    reference = physical_facet(forms.operator(body, s.v, s.u, k), s.V, s.dg1, s.sides)
    old = passes.expand_applications(forms.apply(reference, Placeholder, Placeholder, kh))
    assert passes.lower(new) is passes.lower(old)
    arrays = discretisation.discretise(passes.lower(new)).free_variables
    assert all(discretisation.dofs(field) in arrays for field in fe.cell_fields(kh))
    assert source(new, s.x, kh) == source(old, s.x, kh)
    print("Two-sided coefficient matched")


def shear(degree):
    """Interpolate P2 rotations in the reference Nedelec basis."""
    from examples import duran_liberman as d

    element = basix.create_element(basix.ElementFamily.P, d.triangle, degree)
    x = forms.variable("x", spaces.tensor_product_space(fe.function_space(d.K, element), d.plane))
    reference = {
        d.W: fe.function_space(d.K, d.p1),
        d.R: spaces.tensor_product_space(fe.function_space(d.K, d.p2), d.plane),
    }
    changed = geometry.change_variables(d.a, x)
    reduced = interpolate(changed, {d.I: fe.function_space(d.K, d.n1e)})
    new = reference_fields(reduced, reference)
    Wh, Vh, Sh = (fe.function_space(d.D, e) for e in (d.p1, d.p2, d.n1e))
    Rh = spaces.tensor_product_space(Vh, d.plane)
    Ih = interpolation.operator(Rh, Sh, geometry.cell_map(d.D, 0, x))
    a_h = binding.replace(d.a, {d.W: Wh, d.V: Vh, d.I: Ih})
    P = (spaces.expansion(Wh), spaces.expansion(Rh))
    old = forms.compose(a_h, P, P)
    old = geometry.change_variables(old, x)
    assert optimisation.lower_optimised(new) is optimisation.lower_optimised(old)
    assert source(old, x) == source(new, x)
    print("Shear interpolation", degree, "matched")


def hermite():
    """Physical derivative DOFs use the Jacobian sampled at each vertex."""
    from examples import poisson as p

    W = spaces.function_space("W", p.D, spaces.euclidean_space())
    v = forms.variable("v", W)
    a = forms.operator(calculus.integral(v, p.D), v)
    x = forms.variable("x", spaces.tensor_product_space(fe.function_space(p.K, p.p2), p.plane))
    e = basix.create_element(basix.ElementFamily.Hermite, p.triangle, 3)
    H = fe.function_space(p.K, e)
    changed = geometry.change_variables(a, x)
    reference = reference_fields(changed, {W: H})
    assert reference.argument_spaces == (H,)
    basis = hermite_basis(H, geometry.cell_map(p.D, 0, x))
    new = forms.compose(reference, basis)
    assert new.argument_spaces == (spaces.euclidean_space(10),)
    V = fe.function_space(p.D, e)
    B = fe.basis(V, cell=geometry.cell_map(p.D, 0, x))
    old = geometry.change_variables(forms.compose(binding.replace(a, {W: V}), B), x)
    assert passes.lower(old) is passes.lower(new)
    assert source(new, x) == source(old, x)
    dx = forms.variable("dx", x.space)
    assert passes.lower(calculus.directional_derivative(old, x, dx)) is passes.lower(
        calculus.directional_derivative(new, x, dx)
    )
    print("Hermite load and shape derivative matched")


if __name__ == "__main__":
    for dim, ambient in [(2, 2), (2, 3), (3, 3)]:
        for degree in (1, 2):
            for name in ("P", "RT", "N1E"):
                old, new, x = check(dim, ambient, degree, name)
                if dim == 2 and degree == 2:
                    assert source(old, x) == source(new, x)
                    print("C matched")
    vector_derivatives()
    mixed(basix.ElementFamily.RT)
    mixed(basix.ElementFamily.BDM)
    interior_penalty(1)
    interior_penalty(2)
    flux_trace()
    coefficients()
    facet_coefficient()
    shear(1)
    shear(2)
    hermite()

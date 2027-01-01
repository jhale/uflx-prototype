"""Single-cell experiment. Run with the sibling UFLx and FFCx on PYTHONPATH."""

import basix
import ffcx

from uflx import binding, calculus, domains, forms, geometry, nodes, optimisation, passes, spaces
from uflx._src.algorithms.rewriting import value_rewriter
from uflx._src.rules.coordinates import _local_field, _operator_law
from uflx._src.rules.pullbacks import expand_pullback
from uflx_basix import cells, discretisation, sampling
from uflx_basix import spaces as fe
from uflx_extensions import quadrature


def direct(a, x, elements, *, early=True):
    """Replace physical reads after changing variables. Each slot may be mixed."""
    D = a.opened.body.integration_domain
    cell = geometry.cell_map(D, 0, x)
    J = geometry.jacobian(cell)
    changed = geometry.change_variables(a, x)
    body, args = binding.open_scope(changed)
    fields = {}

    def bind(w, element):
        if isinstance(w, tuple):
            return tuple(bind(v, e) for v, e in zip(w, element, strict=True))

        H = fe.function_space(cell.source, element)
        h = forms.variable(("reference", len(fields)), H)
        fields[w] = h, fe._law(element.map_type)
        return h

    slots = tuple(bind(w, e) for w, e in zip(args, elements, strict=True))

    # Reuse the existing Piola rules for sums and scalar multiples.
    def read(value, selection):
        if selection == cell and value in fields:
            return fields[value]

        return _local_field(read, value, selection)

    def rule(node):
        if not isinstance(node, nodes.PullBack):
            return node

        f = node.expression
        if node.map == cell:
            if f in fields:
                h, law = fields[f]
                return geometry.transform_components(h, law, J)

            if (
                isinstance(f, nodes.Divergence | nodes.Curl)
                and (local := read(f.expression, cell)) is not None
            ):
                h, law = local
                result_law = _operator_law(f, law)
                if result_law is not None:
                    diff = calculus.divergence if isinstance(f, nodes.Divergence) else calculus.curl
                    return geometry.transform_components(
                        diff(h).expand_in_gradients(), result_law, J
                    )

        return expand_pullback(node, expand)

    if early:
        expand = value_rewriter(rule)
        result = expand(body)
    else:
        # Control experiment: replace complete reads after expansion.
        replacements = {
            geometry.pull_back(w, cell): geometry.transform_components(h, law, J)
            for w, (h, law) in fields.items()
        }
        result = binding.replace(passes.expand_pull_backs(body), replacements)
    if any(binding.occurs(w, result) for w in fields):
        raise ValueError("unresolved physical field")
    return forms.operator(result, *slots)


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
    new = direct(a, x, (element, element))
    assert passes.lower(new) is passes.lower(old)
    assert optimisation.lower_optimised(new) is optimisation.lower_optimised(old)
    assert new.free_variables == (x,)
    if name == "P":
        plain = direct(a, x, (element, element), early=False)
        assert passes.lower(plain) is passes.lower(old)
    print(dim, ambient, degree, name, "matched")
    return old, new, x


def source(a, x):
    K = x.domain
    W = spaces.function_space("W", K, spaces.euclidean_space())
    rule = basix.make_quadrature(K.cell_type, 6)
    dx = quadrature.discrete_integral(spaces.dual_space(W), rule)
    local = discretisation.discretise(optimisation.lower_optimised(a))
    sampled = quadrature.apply_quadrature(optimisation.optimise(local), dx)
    evaluated, tables = sampling.sample(sampled)
    blocks = optimisation.extract_blocks(evaluated)
    fixed = binding.value_substitution(tables)
    return ffcx.compile_c(
        *(forms.operator(fixed(block), discretisation.dofs(x)) for block in blocks.values())
    )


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
    new = direct(a, x, (pair, pair))
    Vh, Qh = (fe.function_space(D, e) for e in pair)
    P = spaces.expansion(Vh), spaces.expansion(Qh)
    old = geometry.change_variables(forms.compose(binding.replace(a, {V: Vh, Q: Qh}), P, P), x)
    assert passes.lower(old) is passes.lower(new)
    assert source(old, x) == source(new, x)
    print("Mixed", family.name, "graph and C matched")

    summed = forms.operator(
        calculus.integral(calculus.divergence(tau + sigma) * v, D), (tau, sigma), v
    )
    new = direct(summed, x, ((flux, flux), scalar))
    physical = binding.replace(summed, {V: Vh, Q: Qh})
    old = geometry.change_variables(forms.compose(physical, (P[0], P[0]), P[1]), x)
    assert passes.lower(old) is passes.lower(new)
    print("Flux sum", family.name, "matched")


if __name__ == "__main__":
    for dim, ambient in [(2, 2), (2, 3), (3, 3)]:
        for degree in (1, 2):
            for name in ("P", "RT", "N1E"):
                old, new, x = check(dim, ambient, degree, name)
                if dim == 2 and degree == 2:
                    assert source(old, x) == source(new, x)
                    print("C matched")
    mixed(basix.ElementFamily.RT)
    mixed(basix.ElementFamily.BDM)

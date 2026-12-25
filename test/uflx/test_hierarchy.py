# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from dataclasses import fields
from functools import cached_property

import pytest

from uflx import protocols, types
from uflx._src import nodes
from uflx._src.algorithms.reconstruction import map_values, rebuild_fields
from uflx._src.nodes import (
    AbstractExpression,
    Base,
    Conjugate,
    ConjugateSpace,
    Form,
    Function,
    Product,
    RealPart,
)
from uflx._src.nodes.expressions import BindingExpression
from uflx.calculus import coordinate, directional_derivative
from uflx.forms import (
    apply,
    coefficient_shape,
    conjugate_space,
    dual_space,
    form,
    function,
    symmetric,
    value_space,
)
from uflx.geometry import is_coordinate_domain
from uflx.nodes import binding, label, operand, value
from uflx.passes import apply_derivatives, expand_applications

from .spaces import space

EXPRESSIONS = (
    "Integer Float Complex Zero Sum Product Division Power Absolute Conjugate RealPart "
    "ImaginaryPart SquareRoot Logarithm Tensor Indexed ComponentTensor IndexSum Inverse "
    "Coordinate Gradient DirectionalDerivative Integral PullBack Conormal Function Form Apply "
).split()
OTHERS = [
    "Index",
    "ConjugateSpace",
    "DualSpace",
    "ValueSpace",
    "Mesh",
    "DomainMap",
    "SideMap",
]


def test_the_classes_follow_the_hierarchy_of_the_specification():
    for name in EXPRESSIONS:
        assert issubclass(getattr(nodes, name), AbstractExpression), name
    for name in OTHERS:
        cls = getattr(nodes, name)
        assert issubclass(cls, Base) and not issubclass(cls, AbstractExpression), name


def test_a_curried_form_has_the_argument_spaces_of_its_expression_first():
    V, W = space("V", None), space("W", None)
    u, v, w = Function(V, "u"), Function(V, "v"), Function(W, "w")
    inner = Form(Product(u, v), (v,))
    assert inner.argument_spaces == (V,)
    assert Form(Product(inner, w), (Conjugate(w),)).argument_spaces == (V, ConjugateSpace(W))
    assert Conjugate(inner).argument_spaces == (ConjugateSpace(V),)
    assert RealPart(u).argument_spaces == ()


def test_conjugating_an_argument_space_twice_gives_it_back():
    V, R = space("V", None), space("R", None, scalar_type=types.ScalarType.real)
    assert conjugate_space(R) is R
    assert Conjugate(Conjugate(Form(Function(V, "v"), (Function(V, "v"),)))).argument_spaces == (V,)


def test_a_dual_space_has_the_conjugate_argument_space():
    V, Q = space("V", None), space("Q", None)
    l = Function(dual_space(V), "l")
    assert l.argument_spaces == (ConjugateSpace(V),) and l.value_shape == ()
    assert dual_space((V, Q)).argument_spaces == ((ConjugateSpace(V), ConjugateSpace(Q)),)
    assert dual_space(dual_space(V)) is V


def test_expressions_implement_shape_domain_and_scalar_type():
    required = {"value_shape", "domain", "scalar_type"}
    assert AbstractExpression.__abstractmethods__ == required
    for cls in concrete_classes():
        if issubclass(cls, AbstractExpression):
            assert not cls.__abstractmethods__, cls.__name__


def concrete_classes():
    return [
        cls for cls in vars(nodes).values() if isinstance(cls, type) and "identifier" in vars(cls)
    ]


EXPRESSION_DECLARATIONS = {
    "is_terminal": False,
    "is_pointwise": False,
    "requires_matching_domains": False,
}


@pytest.mark.parametrize("name", ["value_shape", "domain", "scalar_type"])
def test_an_omitted_static_property_keeps_the_expression_abstract(name):
    declarations = dict(
        EXPRESSION_DECLARATIONS,
        identifier="test.Incomplete",
        value_shape=(),
        domain=None,
        scalar_type=types.ScalarType.real,
    )
    del declarations[name]
    incomplete = type("Incomplete", (AbstractExpression,), declarations)
    with pytest.raises(TypeError, match=name):
        incomplete()


@pytest.mark.parametrize("name", EXPRESSION_DECLARATIONS)
def test_concrete_expressions_must_declare_or_inherit_each_behaviour(name):
    intermediate = type("Intermediate", (AbstractExpression,), EXPRESSION_DECLARATIONS.copy())
    declarations = {**EXPRESSION_DECLARATIONS, "identifier": "test.NewExpression"}
    del declarations[name]
    with pytest.raises(TypeError, match=name):
        type("NewExpression", (AbstractExpression,), declarations)
    inherited = type("NewExpression", (intermediate,), declarations)
    assert getattr(inherited, name) is EXPRESSION_DECLARATIONS[name]
    declarations[name] = 1
    with pytest.raises(TypeError, match=name):
        type("NewExpression", (intermediate,), declarations)


def test_binders_derive_scope_and_value_fields_from_their_declarations():
    class Body(BindingExpression):
        expression: AbstractExpression = value()

    class Extension(Body):
        identifier = "test.Extension"
        is_terminal = False
        is_pointwise = False
        requires_matching_domains = False
        tag: str = label()
        variable: Function = binding()

    body, tag, variable = fields(Extension)
    assert Body.value_fields == Extension.value_fields == Extension.operand_fields == (body,)
    assert Extension.labels == (tag,)
    assert Extension.binding_fields == (variable,)
    assert Extension.scope == (body, variable)


@pytest.mark.parametrize("missing", ["body", "declaration"])
def test_binders_require_a_body_operand_and_a_declaration(missing):
    with pytest.raises(ValueError, match="declarations and an expression operand"):

        class Invalid(BindingExpression):
            identifier = "test.InvalidBinder"
            is_terminal = False
            is_pointwise = False
            requires_matching_domains = False
            if missing != "body":
                expression: AbstractExpression = value()
            if missing != "declaration":
                variable: Function = binding()


def test_field_metadata_preserves_inherited_body_and_binder_scope():
    body, arguments = fields(Form)
    assert Form.scope == (body, arguments)
    assert Form.binding_fields == (arguments,)
    assert Form.operand_fields == Form.value_fields == (body,)
    D = nodes.DirectionalDerivative
    expression, variable, point, direction = fields(D)
    assert D.scope == (expression, variable)
    assert D.operand_fields == D.value_fields == (expression, point, direction)


def test_linear_in_is_available_before_constructing_an_expression():
    first, second = fields(Product)
    assert Product.linear_in == ((first,), (second,))
    assert nodes.Sum.linear_in == (fields(nodes.Sum),)
    _, yes, no = fields(nodes.Conditional)
    assert nodes.Conditional.linear_in == ((yes, no),)
    for cls in (Form, nodes.Indexed):
        assert cls.linear_in == ((fields(cls)[0],),)
    assert nodes.PullBack.linear_in == nodes.DirectionalDerivative.linear_in == ()

    one = nodes.Integer(1)
    assert Product(one, one).linear_in is Product.linear_in
    assert nodes.Conditional(nodes.Boolean(True), one, one).linear_in is nodes.Conditional.linear_in


def test_field_identity_selects_one_occurrence_and_rejects_foreign_fields():
    a, b = nodes.Integer(1), nodes.Integer(2)
    product = Product(a, a)
    first, second = fields(Product)
    assert map_values(product, lambda _: b, (first,)) is Product(b, a)
    assert map_values(product, lambda _: b, (second,)) is Product(a, b)
    with pytest.raises(ValueError, match="unknown construction field"):
        map_values(product, lambda _: b, ("first",))
    other = fields(nodes.Sum)[0]
    assert other.name == first.name
    with pytest.raises(ValueError, match="unknown construction field"):
        map_values(product, lambda x: x, (other,))


def test_linear_in_can_be_inherited_with_its_fields():
    class Unary(AbstractExpression):
        body: AbstractExpression = value()
        linear_in = ((body,),)

    class Extension(Unary):
        identifier = "test.Unary"
        is_terminal = False
        is_pointwise = True
        requires_matching_domains = False
        domain = None
        value_shape = ()
        scalar_type = types.ScalarType.real

    assert Unary.linear_in == Extension(nodes.Integer(1)).linear_in == (fields(Unary),)


@pytest.mark.parametrize(
    ("groups", "error"),
    [
        (lambda x: (x,), TypeError),
        (lambda x: ((),), TypeError),
        (lambda x: ((x,), (x,)), ValueError),
        (lambda x: (("first",),), ValueError),
        (lambda x: ((fields(Product)[0],),), ValueError),
    ],
)
def test_static_linearity_is_checked_at_class_definition(groups, error):
    with pytest.raises(error, match="linear_in"):

        class Invalid(AbstractExpression):
            identifier = "test.InvalidGroups"
            is_terminal = False
            is_pointwise = True
            requires_matching_domains = False
            first: AbstractExpression = value()
            linear_in = groups(first)


@pytest.mark.parametrize(("cls", "name"), [(nodes.Indexed, "indices"), (nodes.PullBack, "map")])
def test_indices_and_maps_are_operands_outside_value_rewrites(cls, name):
    expression, other = fields(cls)
    assert other.name == name
    assert cls.operand_fields == (expression, other)
    assert cls.value_fields == (expression,)
    assert cls.binding_fields == cls.labels == ()


@pytest.mark.parametrize("role", ["index", "bound", "foreign"])
def test_linearity_can_only_reference_local_value_fields(role):
    fields = {"expression": value(), "index": operand(), "bound": binding()}
    invalid = value() if role == "foreign" else fields[role]
    declarations = {
        "identifier": "test.InvalidLinearity",
        "__annotations__": {
            "expression": AbstractExpression,
            "index": nodes.Index,
            "bound": Function,
        },
        **fields,
        "linear_in": ((invalid,),),
    }
    with pytest.raises(ValueError, match="linear_in requires distinct fields"):
        type("Invalid", (BindingExpression,), declarations)


@pytest.mark.parametrize(
    "field", ["operand_fields", "value_fields", "binding_fields", "labels", "scope"]
)
def test_nodes_cannot_override_derived_fields(field):
    with pytest.raises(TypeError, match=field):
        type(
            "Extension",
            (AbstractExpression,),
            {**EXPRESSION_DECLARATIONS, "identifier": "test.Extension", field: ()},
        )


def test_ordinary_expressions_cannot_bind_names():
    with pytest.raises(TypeError, match="requires a BindingExpression"):

        class Invalid(AbstractExpression):
            identifier = "test.InvalidBinding"
            is_terminal = False
            is_pointwise = False
            requires_matching_domains = False
            variable: Function = binding()


def test_joint_linearity_shares_arguments_and_varies_both_operands():
    class PairSum(AbstractExpression):
        identifier = "test.PairSum"
        is_terminal = False
        is_pointwise = True
        requires_matching_domains = False
        first: AbstractExpression = value()
        second: AbstractExpression = value()
        linear_in = ((first, second),)
        domain = None
        value_shape = ()
        scalar_type = types.ScalarType.real

    V = space("V", None, scalar_type=types.ScalarType.real)
    u, v = function(V, "u"), function(V, "v")
    F = form(u, (u,))
    assert PairSum(F, F).argument_spaces == (V,)
    assert expand_applications(apply(PairSum(F, F), (v,))) is PairSum(v, v)
    assert apply_derivatives(directional_derivative(PairSum(u, u), u, v)) is PairSum(v, v)
    grouped = form(u * v, ((u, v),))
    pair = PairSum(grouped, grouped)
    assert expand_applications(apply(pair, ((v, u),))) is PairSum(v * u, v * u)
    with pytest.raises(ValueError, match="argument spaces"):
        PairSum(form(u * v, (u, v)), grouped)
    with pytest.raises(ValueError, match="argument spaces"):
        PairSum(F, v)


def test_sharing_arguments_alone_does_not_supply_a_derivative():
    class Read(AbstractExpression):
        identifier = "test.Read"
        is_terminal = False
        is_pointwise = True
        requires_matching_domains = False
        operand: AbstractExpression = value()
        domain = None
        value_shape = ()
        scalar_type = types.ScalarType.real

    V = space("V", None, scalar_type="real")
    u, v = function(V, "u"), function(V, "v")
    assert expand_applications(apply(Read(form(u, (u,))), (v,))) is Read(v)
    with pytest.raises(TypeError, match="no derivative rule for Read"):
        apply_derivatives(directional_derivative(Read(u), u, v))


@pytest.mark.parametrize(
    ("blocks", "error"),
    [
        (lambda e: ((),), TypeError),
        (lambda e: e.value_fields, TypeError),
        (lambda e: (e.value_fields, e.value_fields), ValueError),
        (lambda e: (e.labels,), ValueError),
    ],
)
def test_linear_in_is_checked_even_with_a_custom_signature(blocks, error):
    class Invalid(AbstractExpression):
        identifier = "test.Invalid"
        is_terminal = False
        is_pointwise = True
        requires_matching_domains = False
        linear_in = property(blocks)
        operand: AbstractExpression = value()
        label: str = label()
        argument_spaces = ()
        domain = None
        value_shape = ()
        scalar_type = types.ScalarType.real

    with pytest.raises(error, match="linear_in"):
        Invalid(nodes.Integer(1), "x")


def test_application_rejects_an_extension_with_unexplained_slots():
    V, W = space("V", None, scalar_type="real"), space("W", None, scalar_type="real")

    class ChangeSpace(AbstractExpression):
        identifier = "test.ChangeSpace"
        is_terminal = False
        is_pointwise = False
        requires_matching_domains = False
        operand: AbstractExpression = value()
        domain = None
        value_shape = ()
        scalar_type = types.ScalarType.real
        argument_spaces = (W,)

    u, w = function(V, "u"), function(W, "w")
    for expression in (u, form(u, (u,)), form(w, (w,))):
        with pytest.raises(TypeError, match="no application rule for ChangeSpace"):
            expand_applications(apply(ChangeSpace(expression), (w,)))


def test_same_result_signature_can_share_or_split_arguments():
    V = space("V", None, scalar_type=types.ScalarType.real)
    u, v, w = (function(V, name) for name in "uvw")
    F, G = form(u, (u,)), form(u * v, (u, v))
    assert (G + G).argument_spaces == (F * F).argument_spaces == (V, V)
    assert expand_applications(apply(G + G, (v, w))) is v * w + v * w
    assert expand_applications(apply(F * F, (v, w))) is v * w


def test_binding_composition_orders_occurrences_even_when_all_operands_coincide():
    class Pair(AbstractExpression):
        identifier = "test.Pair"
        is_terminal = False
        is_pointwise = True
        requires_matching_domains = False
        first: AbstractExpression = value()
        second: AbstractExpression = value()
        third: AbstractExpression = value()
        mode: str = label()
        domain = None
        value_shape = ()
        scalar_type = types.ScalarType.real

        @cached_property
        def linear_in(self) -> tuple[tuple[object, ...], ...]:
            if self.mode == "diagonal":
                return (self.value_fields,)
            first, second, third = self.value_fields
            return ((second,), (first, third))

    V = space("V", None, scalar_type=types.ScalarType.real)
    u, v, w = (function(V, name) for name in "uvw")
    F = form(u, (u,))
    expr = Pair(F, F, F, "split")
    assert expr.argument_spaces == (V, V)
    assert expand_applications(apply(expr, (v, w))) is Pair(w, v, w, "split")
    diagonal = Pair(F, F, F, "diagonal")
    assert diagonal.argument_spaces == (V,)
    assert expand_applications(apply(diagonal, (v,))) is Pair(v, v, v, "diagonal")

    # The same occurrence grouping determines which operands vary together.
    split = Pair(u, u, u, "split")
    expected = Pair(v, w, v, "split") + Pair(w, v, w, "split")
    assert apply_derivatives(directional_derivative(split, u, v, w)) is expected
    shared = Pair(u, u, u, "diagonal")
    assert apply_derivatives(directional_derivative(shared, u, v, w)) is Pair(w, w, w, "diagonal")


@pytest.mark.parametrize("field", ["label", "missing", "operand", "raw"])
def test_shared_arguments_require_distinct_value_fields(field):
    class BadBinding(AbstractExpression):
        identifier = "test.BadBinding"
        is_terminal = False
        is_pointwise = True
        requires_matching_domains = False
        operand: AbstractExpression = value()
        label: str = label()
        domain = None
        value_shape = ()
        scalar_type = types.ScalarType.real

        def argument_blocks(self):
            if field == "raw":
                return (types.ArgumentBlock(self.labels, ()),)
            (body,) = self.value_fields
            other = {"operand": body, "label": self.labels[0], "missing": fields(Product)[0]}[field]
            return self.arguments_from(body, other)

    with pytest.raises(ValueError, match=r"require.*fields"):
        BadBinding(nodes.Integer(1), "x")


def test_a_field_cannot_consume_two_independent_blocks():
    class Duplicate(AbstractExpression):
        identifier = "test.Duplicate"
        is_terminal = False
        is_pointwise = True
        requires_matching_domains = False
        operand: AbstractExpression = value()
        domain = None
        value_shape = ()
        scalar_type = types.ScalarType.real

        def argument_blocks(self):
            return self.arguments_from(*self.value_fields) + self.arguments_from(*self.value_fields)

    with pytest.raises(ValueError, match="distinct fields"):
        Duplicate(nodes.Integer(1))


def test_every_concrete_class_is_final():
    for cls in concrete_classes():
        assert getattr(cls, "__final__", False), cls.__name__
    with pytest.raises(TypeError):

        class Larger(nodes.Sum):
            pass


def test_value_space_as_coordinate_domain():
    from uflx.geometry import ambient_domain, coordinate_dimension, dimension

    R = value_space((3,))
    u = function(R, "u")
    x = coordinate(R)
    assert x.domain is u.space is R
    assert u.domain is None and (x + u).domain is R
    assert ambient_domain(R) is R
    assert dimension(R) == coordinate_dimension(R) == 3
    assert R.with_scalar_type("complex").with_scalar_type("real") is R


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_symmetric_matrix_space(n):
    matrices = value_space((n, n))
    S = symmetric(matrices)
    assert S is symmetric(S) is symmetric(matrices)
    assert S.space is matrices and S is not matrices
    assert S.value_shape == (n, n) and coefficient_shape(S) == (n * (n + 1) // 2,)
    a = function(S, "a")
    assert a.value_shape == S.value_shape and a.domain is None and a.argument_spaces == ()
    assert a.scalar_type == types.ScalarType.real


@pytest.mark.parametrize(("shape", "dimension"), [((), 1), ((0,), 0), ((2,), 2), ((2, 3), 6)])
def test_coordinate_shape_and_dimension(shape, dimension):
    from uflx.geometry import coordinate_dimension, coordinate_shape, is_point

    V = value_space(shape)
    D = value_space((dimension,))
    a, x = function(V, "a"), coordinate(D)
    assert a.space is V and x.domain is D
    assert is_coordinate_domain(V)
    assert coordinate(V).value_shape == coordinate_shape(V) == shape
    assert coordinate_dimension(V) == dimension
    assert is_point(V) == (dimension == 0)
    assert (V is D) == (len(shape) == 1)
    assert a.value_shape == shape and a.domain is None
    assert x.value_shape == (dimension,)
    assert a.scalar_type == x.scalar_type == types.ScalarType.real
    assert value_space() is value_space(())
    assert value_space() is not value_space((1,))


@pytest.mark.parametrize(
    ("shape", "error"), [(2, TypeError), ((True,), TypeError), ((-1,), ValueError)]
)
def test_value_space_rejects_invalid_shapes(shape, error):
    with pytest.raises(error):
        value_space(shape)


def test_topology_can_derive_a_cell_descriptor_from_its_symbolic_data():
    class Polygon:
        dimension = 2

        def __init__(self, vertices):
            self.num_vertices = vertices

    class PolygonTopology(nodes.AbstractTopology):
        identifier = "test.PolygonTopology"
        vertices: int

        @property
        def cell_types(self):
            return (Polygon(self.vertices),)

    topology = PolygonTopology(5)
    assert topology.topology is topology
    (cell,) = topology.cell_types
    assert isinstance(cell, protocols.CellType)
    assert topology.dimension == 2 and cell.num_vertices == 5
    (vertices,) = topology.construction_fields
    assert rebuild_fields(topology, {vertices: 3}).cell_types[0].num_vertices == 3


def test_nodes_are_immutable_and_take_their_arguments():
    e = nodes.Integer(1)
    with pytest.raises(AttributeError):
        e.value = 2
    with pytest.raises(TypeError):
        nodes.Integer()
    with pytest.raises(TypeError):
        nodes.Integer(1, 2)
    with pytest.raises(ValueError, match="unknown construction field"):
        rebuild_fields(e, {nodes.Sum.field_named("first"): 3})
    assert rebuild_fields(e, {e.field_named("value"): 2}) is nodes.Integer(2)
    assert nodes.Sum.argument_names == ("first", "second")
    assert nodes.Form.argument_names == ("body", "arguments")


@pytest.mark.parametrize("shape", [(), (0,), (2,), (2, 3)])
def test_complex_value_space(shape):
    real = value_space(shape)
    V = value_space(shape, scalar_type="complex")
    z = function(V, "z")
    assert real is value_space(shape, scalar_type="real")
    assert real is not V
    assert coefficient_shape(V) == coefficient_shape(real)
    assert (z.value_shape, z.scalar_type, z.domain, z.argument_spaces) == (
        shape,
        "complex",
        None,
        (),
    )
    assert rebuild_fields(real, {real.field_named("scalar_type"): "complex"}) is V
    with pytest.raises(TypeError, match="domain"):
        coordinate(V)


def test_tensor_scalar_type_and_real_coordinate_domains():
    line = value_space((1,))
    C = value_space((1,), scalar_type="complex")
    x = coordinate(line)
    with pytest.raises(ValueError, match="numerical"):
        value_space(scalar_type="boolean")
    with pytest.raises(TypeError, match="domain"):
        coordinate((line, C))
    for source, target in ((line, C), (C, line)):
        with pytest.raises(TypeError, match="domain"):
            nodes.DomainMap(source, x, target)
    with pytest.raises(TypeError, match="domain"):
        nodes.Mesh(x, C)


def test_coordinate_dimensions_are_fixed_nonnegative_integers():
    for invalid in (True, (2,), 1.5):
        with pytest.raises(TypeError):
            value_space((invalid,))
    with pytest.raises(ValueError):
        value_space((-1,))
    assert coordinate(value_space((0,))).value_shape == (0,)

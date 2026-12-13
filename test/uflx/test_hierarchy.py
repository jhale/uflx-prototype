# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import pytest

from uflx._src import nodes
from uflx._src.algorithms.traversal import rebuild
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
from uflx.calculus import coordinate
from uflx.forms import conjugate_space, dual_space, function, symmetric
from uflx.geometry import euclidean_space
from uflx.nodes import ScalarType

from .spaces import space

EXPRESSIONS = (
    "Integer Float Complex Zero Sum Product Division Power Absolute Conjugate RealPart "
    "ImaginaryPart SquareRoot Logarithm Tensor Indexed ComponentTensor IndexSum Inverse "
    "Coordinate Gradient DirectionalDerivative Integral PullBack Conormal Function Form Apply "
).split()
STATIC_TYPE = {"value_shape", "free_indices", "argument_spaces", "domain", "scalar_type"}
OTHERS = [
    "Index",
    "ConjugateSpace",
    "DualSpace",
    "EuclideanSpace",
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
    V, R = space("V", None), space("R", None, scalar_type=ScalarType.real)
    assert conjugate_space(R) is R
    assert Conjugate(Conjugate(Form(Function(V, "v"), (Function(V, "v"),)))).argument_spaces == (V,)


def test_a_dual_space_has_the_conjugate_argument_space():
    V, Q = space("V", None), space("Q", None)
    l = Function(dual_space(V), "l")
    assert l.argument_spaces == (ConjugateSpace(V),) and l.value_shape == ()
    assert dual_space((V, Q)).argument_spaces == ((ConjugateSpace(V), ConjugateSpace(Q)),)
    assert dual_space(dual_space(V)) is V


def test_every_expression_class_states_its_static_type():
    # The abstract class has no defaults, so each concrete class decides its own.
    for cls in concrete_classes():
        if issubclass(cls, AbstractExpression):
            own = set(vars(cls)) | set(cls.argument_names)
            assert STATIC_TYPE <= own, cls.__name__
    assert AbstractExpression.__abstractmethods__ >= STATIC_TYPE


def concrete_classes():
    return [
        cls for cls in vars(nodes).values() if isinstance(cls, type) and "identifier" in vars(cls)
    ]


EXPRESSION_DECLARATIONS = {
    "is_terminal": False,
    "is_pointwise": False,
    "requires_matching_domains": False,
    "operand_fields": (),
    "labels": (),
}


@pytest.mark.parametrize("name", EXPRESSION_DECLARATIONS)
def test_concrete_expressions_must_declare_each_behaviour(name):
    intermediate = type("Intermediate", (AbstractExpression,), EXPRESSION_DECLARATIONS.copy())
    declarations = {**EXPRESSION_DECLARATIONS, "identifier": "test.NewExpression"}
    del declarations[name]
    with pytest.raises(TypeError, match=name):
        type("NewExpression", (intermediate,), declarations)
    declarations[name] = 1
    with pytest.raises(TypeError, match=name):
        type("NewExpression", (intermediate,), declarations)


def test_binders_derive_scope_and_value_fields_from_their_declarations():
    declarations = {
        **EXPRESSION_DECLARATIONS,
        "identifier": "test.Extension",
        "__annotations__": {"label": str, "variable": Function},
        "operand_fields": ("expression",),
        "labels": ("label",),
        "binding_fields": ("variable",),
    }
    extension = type("Extension", (BindingExpression,), declarations)
    assert extension.value_fields == extension.operand_fields == ("expression",)
    assert extension.scope == ("expression", "variable")
    for fields in [
        (),
        ("expression", "label"),
        ("expression", "variable"),
        ("expression", "unknown"),
    ]:
        with pytest.raises(ValueError):
            type("Extension", (BindingExpression,), {**declarations, "operand_fields": fields})
    with pytest.raises(ValueError, match="value_fields"):
        type("Extension", (BindingExpression,), {**declarations, "value_fields": ("label",)})
    del declarations["binding_fields"]
    with pytest.raises(TypeError, match="binding_fields"):
        type("Extension", (BindingExpression,), declarations)


@pytest.mark.parametrize("field", ["scope", "binding_fields"])
def test_ordinary_expressions_cannot_introduce_binding_metadata(field):
    declarations = {
        **EXPRESSION_DECLARATIONS,
        "identifier": "test.Extension",
        "__annotations__": {"variable": Function},
        field: ("variable",),
    }
    with pytest.raises(TypeError, match=field):
        type("Extension", (AbstractExpression,), declarations)


def test_commuting_is_local_and_limited_to_value_fields():
    intermediate = type("Intermediate", (AbstractExpression,), {"commuting": ("input",)})
    declarations = {
        **EXPRESSION_DECLARATIONS,
        "identifier": "test.Extension",
        "__annotations__": {"input": AbstractExpression, "label": str},
        "operand_fields": ("input",),
        "labels": ("label",),
    }
    assert type("Extension", (intermediate,), declarations).commuting == ()
    with pytest.raises(ValueError, match="commuting"):
        type("Extension", (intermediate,), {**declarations, "commuting": ("label",)})
    with pytest.raises(TypeError, match="commuting"):
        type("Extension", (intermediate,), {**declarations, "commuting": True})


def test_every_concrete_class_is_final():
    for cls in concrete_classes():
        assert getattr(cls, "__final__", False), cls.__name__
    with pytest.raises(TypeError):

        class Larger(nodes.Sum):
            pass


def test_a_domain_is_a_contract():
    with pytest.raises(TypeError):
        nodes.AbstractDomain()
    with pytest.raises(TypeError):
        nodes.AbstractCoordinateDomain()
    R = nodes.EuclideanSpace((2,), "real")
    assert R.dimension == 2 and R.ambient_domain is R and R.ambient_coordinate_domain is R
    assert isinstance(R, nodes.AbstractCoordinateDomain) and R != nodes.EuclideanSpace((3,), "real")


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_symmetric_matrix_space(n):
    matrices = euclidean_space((n, n))
    S = symmetric(matrices)
    assert S is symmetric(S) is symmetric(matrices)
    assert S.space is matrices and S is not matrices
    assert S.value_shape == (n, n) and S.dimension == n * (n + 1) // 2
    a = function(S, "a")
    assert a.value_shape == S.value_shape and a.domain is None and a.argument_spaces == ()
    assert a.scalar_type == ScalarType.real


@pytest.mark.parametrize(("shape", "dimension"), [((), 1), ((0,), 0), ((2,), 2), ((2, 3), 6)])
def test_euclidean_space_as_domain_and_value_space(shape, dimension):
    V = euclidean_space(shape)
    a, x = function(V, "a"), coordinate(V)
    assert a.space is x.domain is V
    assert a.value_shape == shape and a.domain is None
    assert x.value_shape == (dimension,) and V.dimension == dimension
    assert a.scalar_type == x.scalar_type == ScalarType.real
    assert euclidean_space() is euclidean_space(())
    assert euclidean_space() is not euclidean_space((1,))


@pytest.mark.parametrize(
    ("shape", "error"), [(2, TypeError), ((True,), TypeError), ((-1,), ValueError)]
)
def test_euclidean_space_rejects_invalid_shapes(shape, error):
    with pytest.raises(error):
        euclidean_space(shape)


def test_topology_can_derive_a_cell_descriptor_from_its_symbolic_data():
    class Polygon:
        dimension = 2

        def __init__(self, vertices):
            self.num_vertices = vertices

    class PolygonTopology(nodes.AbstractTopology):
        identifier = "test.PolygonTopology"
        operand_fields = labels = ()
        vertices: int

        @property
        def cell_types(self):
            return (Polygon(self.vertices),)

    topology = PolygonTopology(5)
    assert topology.topology is topology
    (cell,) = topology.cell_types
    assert isinstance(cell, nodes.AbstractCellType)
    assert topology.dimension == 2 and cell.num_vertices == 5
    assert rebuild(topology, vertices=3).cell_types[0].num_vertices == 3


def test_nodes_are_immutable_and_take_their_arguments():
    e = nodes.Integer(1)
    with pytest.raises(AttributeError):
        e.value = 2
    with pytest.raises(TypeError):
        nodes.Integer()
    with pytest.raises(TypeError):
        nodes.Integer(1, 2)
    with pytest.raises(TypeError):
        rebuild(e, other=3)
    assert rebuild(e, value=2) is nodes.Integer(2)
    assert nodes.Sum.argument_names == ("first", "second")
    assert nodes.Form.argument_names == ("expression", "arguments")


@pytest.mark.parametrize("shape", [(), (0,), (2,), (2, 3)])
def test_complex_value_space(shape):
    real = euclidean_space(shape)
    V = euclidean_space(shape, scalar_type="complex")
    z = function(V, "z")
    assert real is euclidean_space(shape, scalar_type="real")
    assert real is not V
    assert V.dimension == real.dimension
    assert (z.value_shape, z.scalar_type, z.domain, z.argument_spaces) == (
        shape,
        "complex",
        None,
        (),
    )
    assert rebuild(real, scalar_type="complex") is V
    with pytest.raises(TypeError, match="domain"):
        coordinate(V)


def test_euclidean_scalar_type_and_real_coordinate_domains():
    line = euclidean_space((1,))
    C = euclidean_space((1,), scalar_type="complex")
    x = coordinate(line)
    with pytest.raises(ValueError, match="numerical"):
        euclidean_space(scalar_type="boolean")
    with pytest.raises(TypeError, match="domain"):
        coordinate((line, C))
    for source, target in ((line, C), (C, line)):
        with pytest.raises(TypeError, match="domain"):
            nodes.DomainMap(source, x, target)
    with pytest.raises(TypeError, match="domain"):
        nodes.Mesh(x, C)

# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Check core value traversal and lexical scopes against SB01-SB04 and SH09-SH11."""

from dataclasses import fields

import pytest

from uflx._src import nodes
from uflx._src.nodes.structure import value_operands
from uflx.forms import value_space
from uflx.geometry import coordinate_chart

from .library import static_topology
from .spaces import space

TERMINALS = {
    nodes.Boolean,
    nodes.Integer,
    nodes.Float,
    nodes.Complex,
    nodes.Zero,
    nodes.Function,
    nodes.Coordinate,
    nodes.Integral,
}

# SB02-SB04 give the declarations and the fields where each declaration is in scope.
BINDERS = {
    nodes.ComponentTensor: (("_axes",), ("_body", "_axes")),
    nodes.IndexSum: (("_axes",), ("_body", "_axes")),
    nodes.Form: (("_arguments",), ("_body", "_arguments")),
    nodes.DirectionalDerivative: (("_variable",), ("_body", "_variable")),
}
CORE_EXPRESSIONS = {
    cls
    for cls in vars(nodes).values()
    if isinstance(cls, type)
    and issubclass(cls, nodes.AbstractExpression)
    and "identifier" in vars(cls)
}


def test_pull_back_is_composition_and_component_changes_are_linear():
    assert nodes.PullBack.argument_names == ("expression", "map")
    for cls in (nodes.ReferenceValue, nodes.PushForward):
        assert cls.linear_in == ((cls.field_named("expression"),),)


def test_core_pointwise_classes_match_pb06():
    assert {cls for cls in CORE_EXPRESSIONS if cls.is_pointwise} == {
        nodes.Sum,
        nodes.Product,
        nodes.Division,
        nodes.Power,
        nodes.LessThan,
        nodes.Conditional,
        nodes.Absolute,
        nodes.Conjugate,
        nodes.RealPart,
        nodes.ImaginaryPart,
        nodes.SquareRoot,
        nodes.Logarithm,
        nodes.Inverse,
        nodes.Determinant,
        nodes.Tensor,
        nodes.Indexed,
        nodes.ComponentTensor,
        nodes.IndexSum,
    }


@pytest.mark.parametrize("cls", sorted(CORE_EXPRESSIONS, key=lambda cls: cls.__name__))
def test_core_binding_declarations_and_scope(cls):
    declarations = tuple(f.name for f in cls.binding_fields)
    scope = tuple(f.name for f in cls.scope)
    assert (declarations, scope) == BINDERS.get(cls, ((), ()))


def expression_leaves(value):
    if isinstance(value, nodes.AbstractExpression):
        yield value
    elif isinstance(value, tuple):
        for member in value:
            yield from expression_leaves(member)


def core_examples():
    one, two = nodes.Integer(1), nodes.Integer(2)
    vector = nodes.Tensor((one, two, one))
    matrix = nodes.Tensor((vector, vector, vector))
    i = nodes.Index("i")
    entry = nodes.Indexed(vector, (i,))
    plane = value_space((2,))
    x = nodes.Coordinate(plane)
    V = space("V", None, scalar_type="real")
    u = nodes.Function(V, ("u", two))
    v = nodes.Function(V, "v")
    form = nodes.Form(u + v, ((u, v),))
    predicate = nodes.LessThan(one, two)

    yield from (
        one,
        nodes.Float(2.5),
        nodes.Complex(one, two),
        nodes.Boolean(True),
        nodes.Zero((), (), (), "real"),
        x,
        u,
        u + v,
        u * v,
        u / v,
        u**v,
        abs(u),
        nodes.Conjugate(u),
        nodes.RealPart(u),
        nodes.ImaginaryPart(u),
        nodes.SquareRoot(u),
        nodes.Logarithm(u),
        vector,
        entry,
        nodes.IndexSum(entry, (i,)),
        nodes.ComponentTensor(entry, (i,)),
        nodes.Determinant(matrix),
        nodes.Inverse(matrix),
        predicate,
        nodes.Conditional(predicate, one, two),
        form,
        nodes.Partial(form, ((two, one),)),
        nodes.DirectionalDerivative(u + v, (u, v), (two, one), (one, two)),
        nodes.Gradient(one, plane),
        nodes.Curl(x, plane),
        nodes.Divergence(x, plane),
        nodes.Integral(space("W", plane, scalar_type="real"), plane),
        nodes.PullBack(x, nodes.DomainMap(plane, x, plane)),
    )

    class Cell(nodes.AbstractReferenceCell):
        identifier = "test.OperandCell"
        _dimension: int

        @property
        def dimension(self):
            return self._dimension

        @property
        def num_vertices(self):
            return self.dimension + 1

    triangle = Cell(2)
    topology = static_topology((triangle,), ((0, 1, 2),))
    coords = nodes.Function(space("coords", topology, (2,), "real"), "coords")
    mesh = coordinate_chart(coords)
    law = ((), 0)
    yield nodes.PushForward(one, mesh, law)
    yield nodes.ReferenceValue(one, mesh, law)
    yield nodes.PullBack(one, mesh)
    yield nodes.PullBack(coords, topology[0])
    yield nodes.PullBack(nodes.Coordinate(mesh), mesh[0])


def test_value_operands_follow_expression_construction_arguments():
    seen = set()
    for node in core_examples():
        cls = type(node)
        seen.add(cls)
        assert node.is_terminal == (cls in TERMINALS), cls.__name__
        declarations, _ = BINDERS.get(cls, ((), ()))
        # SB01: terminals have no value operands. Otherwise inspect the stored
        # arguments directly, opening tuples but never descending into other nodes.
        expected = tuple(
            child
            for field, argument in zip(fields(node), node.construction_arguments, strict=True)
            if cls not in TERMINALS and field.name not in declarations and field.name != "label"
            for child in expression_leaves(argument)
        )
        assert value_operands(node) == expected, cls.__name__
    assert seen == CORE_EXPRESSIONS

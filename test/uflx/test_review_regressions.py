# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Regressions for rewrite completion, extension boundaries and value substitution."""

from __future__ import annotations

import numpy as np
import pytest

from uflx import types
from uflx._src.nodes import AbstractExpression, Base
from uflx._src.nodes.structure import dependencies, operands
from uflx.arithmetic import logarithm
from uflx.binding import occurs_in_values, substitute_values
from uflx.calculus import coordinate, directional_derivative, gradient
from uflx.extension import expression_operands
from uflx.forms import function
from uflx.geometry import domain_map, pull_back
from uflx.nodes import Complex, EuclideanSpace, Integer, label, value
from uflx.passes import apply_derivatives, apply_gradients, expand_pull_backs, lower
from uflx.tensors import index, tensor

from .spaces import space


class ExternalOperation(AbstractExpression):
    identifier = "library.ExternalOperation"
    is_terminal = False
    is_pointwise = False
    requires_matching_domains = False
    operand: AbstractExpression = value()
    value_shape = ()
    free_indices = ()
    argument_spaces = ()
    domain = None
    scalar_type = types.ScalarType.real


class LibraryTerminal(AbstractExpression):
    # Even a core-like identifier has no bearing on terminal status.
    identifier = "uflx.library.Terminal"
    is_terminal = True
    is_pointwise = False
    requires_matching_domains = False
    label: str
    dtype = np.dtype(np.int32)
    value_shape = (2,)
    free_indices = ()
    argument_spaces = ()
    domain = None
    scalar_type = types.ScalarType.real


def test_unknown_library_operation_is_not_a_terminal():
    with pytest.raises(TypeError, match="ExternalOperation"):
        lower(ExternalOperation(Integer(2)))
    terminal = LibraryTerminal("data")
    assert lower(terminal) is terminal


def test_pullback_of_library_operation_respects_its_pointwise_declaration():
    class FieldOperation(ExternalOperation):
        identifier = "library.FieldOperation"
        is_terminal = False
        is_pointwise = False
        requires_matching_domains = False

        @property
        def domain(self):
            return self.operand.domain

        def forward_derivative(self, at, derivative, _depends):
            return derivative(self.operand)

    class PointwiseOperation(FieldOperation):
        identifier = "library.PointwiseOperation"
        is_terminal = False
        is_pointwise = True
        requires_matching_domains = False

    line = EuclideanSpace((1,), "real")
    u = function(space("scalar field", line, scalar_type="real"), "u")
    mapping = domain_map(line, coordinate(line) * Integer(2), line)
    assert expand_pull_backs(pull_back(PointwiseOperation(u), mapping)) == PointwiseOperation(
        pull_back(u, mapping)
    )
    with pytest.raises(TypeError, match="no pull-back rule"):
        expand_pull_backs(pull_back(FieldOperation(u), mapping))

    # A fixed read commutes with variation of the field even when a sibling
    # read moves. Only the latter needs a spatial derivative.
    v = function(u.space, "v")
    fixed = pull_back(FieldOperation(u), mapping)
    moving = pull_back(coordinate(line)[0], domain_map(line, tensor((u,)), line))
    expected = pull_back(v, mapping) + tensor((v,))[0]
    assert lower(directional_derivative(fixed + moving, u, v)) is lower(expected)


def test_library_rule_checks_dependence_before_substituting_a_shared_point():
    class Scaled(ExternalOperation):
        identifier = "library.Scaled"
        is_terminal = False
        is_pointwise = True
        requires_matching_domains = True
        scale: AbstractExpression = value()

        def forward_derivative(self, at, derivative, depends):
            term = at(self.scale) * derivative(self.operand)
            if depends(self.scale):
                term += derivative(self.scale) * at(self.operand)
            return term

    scalar = EuclideanSpace((), "real")
    u, a, h = (function(scalar, label) for label in "uah")
    # Both factors have value a at the point, but only u varies.
    fixed = directional_derivative(Scaled(u, a), u, a, h)
    varying = directional_derivative(Scaled(u, u), u, a, h)
    assert apply_derivatives(fixed) is a * h
    assert apply_derivatives(varying) is a * h + h * a


def test_library_operator_expands_in_gradients():
    class FirstPartial(ExternalOperation):
        identifier = "library.FirstPartial"
        is_terminal = False
        is_pointwise = False
        requires_matching_domains = False

        @property
        def domain(self):
            return self.operand.domain

        def expand_in_gradients(self):
            return gradient(self.operand, self.domain)[0]

    line = EuclideanSpace((1,), "real")
    u = function(space("scalar field", line, scalar_type="real"), "u")
    assert apply_gradients(FirstPartial(u)) is gradient(u, line)[0]


def test_substitution_visits_free_index_inside_gather():
    i = index("i")
    table = LibraryTerminal("permutation")
    vector = tensor((Integer(4), Integer(8)))
    expr = vector[table[i]]

    assert occurs_in_values(i, expr)
    selected = substitute_values(expr, {i: 0})
    assert selected is vector[table[0]]
    assert not occurs_in_values(i, selected)


def test_pullback_of_logarithm_on_a_coordinate_domain():
    line = EuclideanSpace((1,), "real")
    u = function(space("scalar field", line, scalar_type="real"), "u")
    mapping = domain_map(line, coordinate(line) * Integer(2), line)

    assert expand_pull_backs(pull_back(logarithm(u), mapping)) is logarithm(pull_back(u, mapping))


def test_construction_dependencies_and_value_operands_are_distinct():
    V = space("dependencies", None)
    source = function(V, "source")
    f = function(V, ("derived", source))
    assert dependencies(f) == [V, source]
    assert operands(f) == []
    assert expression_operands(f) == []
    c = Complex(Integer(1), Integer(2))
    assert dependencies(c) == [Integer(1), Integer(2)]
    assert operands(c) == []
    assert expression_operands(c) == []


def test_validation_does_not_dispatch_on_class_name():
    class Index(Base):
        identifier = "library.Index"
        value: int

    assert Index(3).value == 3


def test_label_does_not_hide_an_operators_value_operand():
    class TaggedOperation(ExternalOperation):
        identifier = "library.TaggedOperation"
        is_terminal = False
        is_pointwise = False
        requires_matching_domains = False
        label: AbstractExpression = label()

    x, y = Integer(1), Integer(2)
    e = TaggedOperation(x, x)
    assert occurs_in_values(x, e)
    result = substitute_values(e, {x: y})
    assert result is TaggedOperation(y, x)
    assert not occurs_in_values(x, result)

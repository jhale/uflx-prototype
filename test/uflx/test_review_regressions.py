# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Regressions for rewrite completion, extension boundaries and value substitution."""

from __future__ import annotations

import numpy as np
import pytest

from uflx._src.nodes import AbstractExpression, Base
from uflx._src.nodes.structure import nodes_in, value_operands
from uflx.arithmetic import logarithm
from uflx.binding import occurs_in_values, value_substitution
from uflx.calculus import coordinate, directional_derivative, gradient
from uflx.extension import common_operand_domain, label, value
from uflx.forms import function, value_space
from uflx.geometry import domain_map, pull_back
from uflx.nodes import Complex, Integer, ValueSpace
from uflx.passes import apply_derivatives, apply_gradients, expand_pull_backs, lower
from uflx.tensors import index, index_sum, tensor

from .spaces import space


class ExternalOperation(AbstractExpression):
    identifier = "library.ExternalOperation"
    is_terminal = False
    is_pointwise = False
    operand: AbstractExpression = value()
    value_shape = ()
    free_indices = ()
    argument_spaces = ()
    domain = None
    scalar_type = "real"


class LibraryTerminal(AbstractExpression):
    # Even a core-like identifier has no bearing on terminal status.
    identifier = "uflx.library.Terminal"
    is_terminal = True
    is_pointwise = False
    label: str
    dtype = np.dtype(np.int32)
    value_shape = (2,)
    free_indices = ()
    argument_spaces = ()
    domain = None
    scalar_type = "real"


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

        @property
        def domain(self):
            return self.operand.domain

        def forward_derivative(self, at, d, _depends):
            return d(self.operand)

    class PointwiseOperation(FieldOperation):
        identifier = "library.PointwiseOperation"
        is_terminal = False
        is_pointwise = True

    line = value_space((1,))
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


def test_shared_extension_operands_reuse_their_domain(monkeypatch):
    from uflx._src.nodes import structure

    class Pair(ExternalOperation):
        identifier = "library.SharedPair"
        other: AbstractExpression = value()
        domain = property(common_operand_domain)

    line = value_space((1,))
    x = coordinate(line)[0]
    merge = structure.merge_domains
    calls = 0

    def count(*domains):
        nonlocal calls
        calls += 1
        return merge(*domains)

    monkeypatch.setattr(structure, "merge_domains", count)
    for _ in range(12):
        x = Pair(x, x)

    assert x.domain is line
    assert calls == 12


def test_common_operand_domain_does_not_reopen_index_sum(monkeypatch):
    from uflx._src.binding import scope

    plane = value_space((2,))
    i = index("domain")
    total = index_sum(coordinate(plane)[i], i)

    def unexpected(*args):
        raise AssertionError("reading the domain reopened the binder")

    monkeypatch.setattr(scope, "open_fields", unexpected)
    assert total.domain is plane
    assert common_operand_domain(total) is plane


def test_extension_can_require_matching_inputs_for_a_domain_free_result():
    class Pair(ExternalOperation):
        identifier = "library.Pair"
        other: AbstractExpression = value()

        def _validate(self):
            _ = common_operand_domain(self)

    x = coordinate(value_space((1,)))[0]
    y = coordinate(value_space((2,)))[0]

    assert Pair(x, x).domain is None
    assert Pair(x, Integer(1)).domain is None
    with pytest.raises(ValueError, match="operand domains differ"):
        Pair(x, y)


def test_library_rule_checks_dependence_before_substituting_a_shared_point():
    class Scaled(ExternalOperation):
        identifier = "library.Scaled"
        is_terminal = False
        is_pointwise = True
        scale: AbstractExpression = value()

        def _validate(self):
            _ = common_operand_domain(self)

        def forward_derivative(self, at, d, depends):
            term = at(self.scale) * d(self.operand)
            if depends(self.scale):
                term += d(self.scale) * at(self.operand)
            return term

    scalar = ValueSpace((), "real")
    u, a, h = (function(scalar, label) for label in "uah")
    # Both factors have value a at the point, but only u varies.
    fixed = directional_derivative(Scaled(u, a), u, h, at=a)
    varying = directional_derivative(Scaled(u, u), u, h, at=a)
    assert apply_derivatives(fixed) is a * h
    assert apply_derivatives(varying) is a * h + h * a


def test_library_operator_expands_in_gradients():
    class FirstPartial(ExternalOperation):
        identifier = "library.FirstPartial"
        is_terminal = False
        is_pointwise = False

        @property
        def domain(self):
            return self.operand.domain

        def expand_in_gradients(self):
            return gradient(self.operand, self.domain)[0]

    line = value_space((1,))
    u = function(space("scalar field", line, scalar_type="real"), "u")
    assert apply_gradients(FirstPartial(u)) is gradient(u, line)[0]


def test_substitution_visits_free_index_inside_gather():
    i = index("i")
    table = LibraryTerminal("permutation")
    vector = tensor((Integer(4), Integer(8)))
    expr = vector[table[i]]

    assert occurs_in_values(i, expr)
    selected = value_substitution({i: 0})(expr)
    assert selected is vector[table[0]]
    assert not occurs_in_values(i, selected)


def test_pullback_of_logarithm_on_a_coordinate_domain():
    line = value_space((1,))
    u = function(space("scalar field", line, scalar_type="real"), "u")
    mapping = domain_map(line, coordinate(line) * Integer(2), line)

    assert expand_pull_backs(pull_back(logarithm(u), mapping)) is logarithm(pull_back(u, mapping))


def test_construction_dependencies_and_value_operands_are_distinct():
    V = space("dependencies", None)
    source = function(V, "source")
    f = function(V, ("derived", source))
    assert nodes_in(f, f.construction_fields) == (V, source)
    assert nodes_in(f, f.lexical_fields) == (V,)
    assert nodes_in(f, f.operand_fields) == ()
    assert value_operands(f) == ()

    c = Complex(Integer(1), Integer(2))
    assert nodes_in(c, c.construction_fields) == (Integer(1), Integer(2))
    assert nodes_in(c, c.operand_fields) == ()
    assert value_operands(c) == ()


def test_value_operands_preserve_order_and_repeated_occurrences():
    x, y = (function(value_space(), name) for name in "xy")
    expr = (x + y) * (x + y)
    children = value_operands(expr)

    assert children == (x + y, x + y)
    assert value_operands(children[0]) == (x, y)
    assert value_operands(expr) is children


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
        label: AbstractExpression = label()

    x, y = Integer(1), Integer(2)
    e = TaggedOperation(x, x)
    assert occurs_in_values(x, e)
    result = value_substitution({x: y})(e)
    assert result is TaggedOperation(y, x)
    assert not occurs_in_values(x, result)

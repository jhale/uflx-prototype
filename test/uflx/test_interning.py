# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

import gc
import os
import pickle
import subprocess
import sys
import weakref
from typing import ClassVar

import pytest

from uflx._src.algorithms.reconstruction import map_values, rebuild_fields
from uflx._src.nodes import Base, Complex, Float, Index, Indexed, Integer, Sum, Tensor, Variable
from uflx._src.nodes.base import _digest_of
from uflx.arithmetic import boolean, complex_literal, num
from uflx.binding import occurs
from uflx.spaces import euclidean_space

from .spaces import space

V = space("V", None)


def test_equal_constructions_are_one_object():
    u = Variable("u", V)
    assert Sum(Integer(1), u) is Sum(Integer(1), Variable("u", space("V", None)))
    X = Tensor((Integer(1), Integer(2)))
    assert Index(("matmul", X, u, 0)) is Index(("matmul", Tensor((Integer(1), Integer(2))), u, 0))
    assert space("V", None) is space("V", None)


def test_public_literal_construction_preserves_components():
    assert boolean(True).value is True
    assert complex_literal(num(0), num(1)) is Complex(Integer(0), Integer(1))
    assert num(1j) is complex_literal(num(0.0), num(1.0))
    assert complex_literal(num(1), num(-0.0)).imag is num(-0.0)


def test_literals_take_exact_types():
    values = [Integer(1), Float(1.0), Float(0.0), Float(-0.0), Complex(Integer(0), Integer(1))]
    assert len({id(v) for v in values}) == 5
    assert Complex(Integer(0), Integer(1)) is Complex(Integer(0), Integer(1))
    with pytest.raises(TypeError):
        Integer(True)
    with pytest.raises(TypeError):
        Float(1)
    with pytest.raises(ValueError):
        Float(float("inf"))


def test_rebuilding_returns_the_same_object():
    e = Sum(Integer(1), Variable("u", V))
    assert rebuild_fields(e, {}) is e
    assert map_values(e, lambda x: x) is e


def test_pickle_preserves_interning_with_cached_occurrences():
    u = Variable("u", V)
    expr = Sum(u, u)
    assert occurs(u, expr)
    assert pickle.loads(pickle.dumps(expr)) is expr


def test_unused_nodes_are_freed():
    ref = weakref.ref(Variable(("unused", 12345), V))
    gc.collect()
    assert ref() is None


def test_hash_is_the_same_in_every_process():
    code = (
        "from test.uflx.spaces import space\n"
        "from uflx._src.nodes import "
        "Float, Variable, Indexed, Integer, Sum, Tensor\n"
        "u = Variable(('label', 'with', 'strings'), space('V', None))\n"
        "print(hash(Sum(Indexed(Tensor((u, Float(2.5))), (1,)), u)))\n"
    )
    hashes = set()
    for seed in ("1", "2"):
        env = os.environ | {"PYTHONHASHSEED": seed}
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        hashes.add(out.stdout.strip())
    assert len(hashes) == 1 and hashes != {""}


def test_hash_does_not_depend_on_where_the_class_is():
    e = Sum(Integer(1), Variable("u", V))
    digest = _digest_of(Sum.identifier, e.construction_arguments)
    module, qualname = Sum.__module__, Sum.__qualname__
    try:
        Sum.__module__, Sum.__qualname__ = "elsewhere", "Elsewhere"
        assert _digest_of(Sum.identifier, e.construction_arguments) == digest
    finally:
        Sum.__module__, Sum.__qualname__ = module, qualname
    assert e.digest == digest


def test_a_class_with_no_identifier_raises():
    class Anonymous(Base):
        value: int

    with pytest.raises(TypeError):
        Anonymous(1)


def test_indexed_expressions_are_interned():
    T = Tensor((Integer(1), Integer(2)))
    assert Indexed(T, (Index("i"),)) is Indexed(Tensor((Integer(1), Integer(2))), (Index("i"),))


def test_labels_that_read_alike_are_distinct():
    # The text of the encoding delimits strings, tuples and numbers, so none run together.
    labels = [("a,b",), ("a", "b"), "1", (1,), ((1,),), "(1)", "None", "#0"]
    functions = [Variable(label, V) for label in labels]
    assert len({id(f) for f in functions}) == len(labels)


def test_cache_hits_do_not_initialize_or_validate_again():
    class Counted(Base):
        identifier = "test.Counted"
        value: int
        validations: ClassVar[int] = 0

        def _validate(self):
            type(self).validations += 1
            if self.value < 0:
                raise ValueError("negative value")

    node = Counted(2)
    assert Counted(2) is node
    assert Counted.validations == 1
    for _ in range(2):
        with pytest.raises(ValueError, match="negative value"):
            Counted(-1)
    assert Counted.validations == 3


def test_private_dataclass_storage_is_frozen():
    from dataclasses import FrozenInstanceError

    from uflx.nodes import EuclideanSpace

    domain = euclidean_space(3)
    with pytest.raises(FrozenInstanceError):
        domain._value_shape = 4
    with pytest.raises(FrozenInstanceError):
        del domain._value_shape
    assert domain.value_shape == (3,)
    assert domain.construction_arguments == ((3,), "real")
    match domain:
        case EuclideanSpace((dimension,), "real"):
            assert dimension == 3
        case _:
            pytest.fail("dataclass positional pattern did not match")

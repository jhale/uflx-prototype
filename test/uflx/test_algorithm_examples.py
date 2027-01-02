# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Run the public algorithm examples with only the imports shown to readers."""

import doctest
import inspect

import pytest

from uflx import algorithms, analysis, binding, optimisation


@pytest.mark.parametrize(
    "function",
    [
        getattr(module, name)
        for module in (algorithms, analysis, binding, optimisation)
        for name in module.__all__
    ],
    ids=lambda f: f.__name__,
)
def test_algorithm_examples(function):
    doc = inspect.getdoc(function)
    examples = [block for block in doc.split("\n\n") if block.startswith(">>>")]
    assert len(examples) == 2
    for block in examples:
        test = doctest.DocTestParser().get_doctest(block, {}, function.__name__, None, 0)
        doctest.DebugRunner().run(test)

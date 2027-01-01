# SPDX-License-Identifier: MIT
"""Physical derivatives on ordinary parameter domains."""

import pytest

from uflx import domains, forms, spaces
from uflx_extensions import reference_geometry


def test_surface_parameter_domains():
    line = spaces.euclidean_space(1)
    plane = spaces.euclidean_space(2)
    interval = domains.domain("I", 1, line)
    triangle = domains.domain("triangle", 2, plane)

    for K in (plane, triangle, (interval, interval)):
        x = forms.variable("x", spaces.function_space("X", K, spaces.euclidean_space(3)))
        u = forms.variable("u", spaces.function_space("U", K, spaces.euclidean_space()))
        q = forms.variable("q", spaces.function_space("V", K, plane))

        assert reference_geometry.grad(u, x).value_shape == (3,)
        assert reference_geometry.flux(q, x).value_shape == (3,)
        assert reference_geometry.div_flux(q, x).value_shape == ()
        assert reference_geometry.integrate(u, x).integration_domain == K


def test_parameter_domain_requires_full_dimension():
    plane = spaces.euclidean_space(2)
    edge = domains.domain("edge", 1, plane)
    x = forms.variable("x", spaces.function_space("X", edge, plane))
    with pytest.raises(ValueError, match="full-dimensional"):
        reference_geometry.grad(x, x)

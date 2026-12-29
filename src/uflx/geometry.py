# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Meshes, geometric maps and transformations between domains.

On a named domain D, use facet("B", D) for a boundary or facet("F", D, D)
for an interior facet. Integrate directly over the resulting domain. For a
field u on D, traces(u, F) and normals(F) follow the declared side order.
For distinct parents use traces((u, v), F), one field per incident side.
The trace of gradient(u) retains the full parent derivative. Applying gradient
to a trace differentiates along the facet, in ambient coordinates. A field
defined on F itself can be used directly, without a trace.

Use composition to preserve field components under a change of coordinates.
For a vector field use covariant_piola to preserve circulation or
contravariant_piola to preserve flux. Pass the law to mapped_space.

Select a cell map with mesh[i] or topology[i]. On an embedded mesh,
intrinsic_dimension(mesh) counts independent directions on the mesh.
ambient_dimension(mesh) counts scalar coordinates in the surrounding space.
coordinate_shape(mesh) gives the shape of one point in that space.

For a physical cell C and reference inclusion A, induced_mesh(C, A) gives
the physical integration domain. Use restrict(u, C, A) for a physical trace
and pull_back(pull_back(u, C), A) for its reference representation. Supply
mesh= to restrict and conormal to align several sides on a single mesh.
"""

from ._src.geometry import (
    ambient_dimension,
    conormal,
    coordinate_shape,
    density,
    intrinsic_dimension,
    jacobian,
    measure_density,
    normals,
    piola_scale,
    traces,
)
from ._src.maps import domain_map, induced_mesh, pull_back, restrict
from ._src.meshes import (
    composition,
    contravariant_piola,
    covariant_piola,
    create_mesh,
    dual_law,
    push_forward,
    reference_value,
    transformation_law,
)
from ._src.nodes.meshes import mapped_shape
from ._src.rules.coordinates import transform_components
from ._src.spaces import domain, facet

__all__ = [
    "ambient_dimension",
    "composition",
    "conormal",
    "contravariant_piola",
    "coordinate_shape",
    "covariant_piola",
    "create_mesh",
    "density",
    "domain",
    "domain_map",
    "dual_law",
    "facet",
    "induced_mesh",
    "intrinsic_dimension",
    "jacobian",
    "mapped_shape",
    "measure_density",
    "normals",
    "piola_scale",
    "pull_back",
    "push_forward",
    "reference_value",
    "restrict",
    "traces",
    "transform_components",
    "transformation_law",
]

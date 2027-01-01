# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# The classic FEniCS layer of EXAMPLES.md, for functions on a topology. A function of the layer
# is the push-forward of a function on the topology, so a user script has one name for each.
import basix

from uflx._src.nodes import AbstractExpression, Base, Variable
from uflx.arithmetic import conjugate
from uflx.calculus import divergence, gradient, integral, reference_integral
from uflx.forms import operator, variable
from uflx.geometry import (
    ambient_dimension,
    composition,
    conormal,
    induced_map,
    inverse,
    pull_back,
    restrict,
)
from uflx.tensors import index, index_sum, tensor
from uflx_basix.spaces import function_space

from ..uflx.spaces import space as field_space


class FunctionSpace:
    # A space on the topology of the mesh, with the mesh that its functions are pushed to.
    def __init__(self, mesh, family, degree, shape=()):
        # The layer offers the Lagrange elements only, which the family names.
        self.mesh, self.shape = mesh, shape
        topology = mesh.domain.source
        elements = tuple(
            basix.create_element(basix.ElementFamily.P, K.cell_type, degree)
            for K in topology.cell_types
        )
        self.space = function_space(topology, *elements)

    def variable(self, label):
        # The toy represents vector functions as tensors of scalar fields.
        D = self.mesh.domain.target
        if self.shape == ():
            return pull_back(variable(label, self.space), inverse(D), composition)
        return tensor(
            tuple(
                pull_back(variable((label, k), self.space), inverse(D), composition)
                for k in range(self.shape[0])
            )
        )


def VectorFunctionSpace(mesh, family, degree):
    return FunctionSpace(mesh, family, degree, (ambient_dimension(mesh.domain.target),))


def TestFunction(V):
    return V.variable(("argument", 0))


def TrialFunction(V):
    return V.variable(("argument", 1))


def Coefficient(V, name):
    return V.variable(name)


def Constant(name, shape=()):
    return variable(name, field_space(name, None, shape, "real"))


def FacetNormal(mesh):
    # A placeholder on the mesh, which restrict replaces by the normal of the facets.
    n = ambient_dimension(mesh.domain.target)
    return variable("facet normal", field_space("facet normal", mesh.domain.target, (n,), "real"))


def is_facet_normal(obj):
    return isinstance(obj, Variable) and obj.label == "facet normal"


def grad(f):
    return gradient(f, f.domain)


def div(w):
    return divergence(w, w.domain)


def inner(a, b):
    if a.value_shape == ():
        return a * conjugate(b)
    i = index("inner")
    return index_sum(a[i] * conjugate(b[i]), i)


def contains(obj, predicate):
    if predicate(obj):
        return True
    if isinstance(obj, tuple):
        return any(contains(item, predicate) for item in obj)
    return isinstance(obj, Base) and any(
        contains(item, predicate) for item in obj.construction_arguments
    )


def arguments(expression):
    # The functions labelled ("argument", n), by n, which the walk finds inside the push-forwards.
    found = {}

    def visit(obj):
        if isinstance(obj, Variable) and isinstance(obj.label, tuple):
            if obj.label[0] == "argument":
                found[obj.label[1]] = obj
        if isinstance(obj, tuple):
            for item in obj:
                visit(item)
        elif isinstance(obj, Base):
            for item in obj.construction_arguments:
                visit(item)

    visit(expression)
    return tuple(found[n] for n in sorted(found))


def trace_integrand(obj, E):
    if is_facet_normal(obj):
        return conormal(*E)
    if isinstance(obj, tuple):
        return tuple(trace_integrand(item, E) for item in obj)
    if not isinstance(obj, AbstractExpression) or obj.domain is None:
        return obj
    if not contains(obj, is_facet_normal):
        cell, inclusion, _ = E
        return restrict(obj, cell, inclusion)
    return obj.__class__(*trace_integrand(obj.construction_arguments, E))


class Measure:
    def __init__(self, integral_type, domain=None, subdomain_id="everywhere", subdomain_data=None):
        self.integral_type = integral_type
        self.domain = domain
        self.subdomain_id = subdomain_id
        self.subdomain_data = subdomain_data

    def __call__(self, subdomain_id="everywhere", domain=None, subdomain_data=None):
        return Measure(
            self.integral_type,
            self.domain if domain is None else domain,
            subdomain_id,
            self.subdomain_data if subdomain_data is None else subdomain_data,
        )

    def __rmul__(self, integrand):
        mesh = self.domain
        region = None
        if self.subdomain_id != "everywhere":
            region = self.subdomain_data[self.subdomain_id]
        elif self.integral_type == "ds":
            region = mesh.boundary
        if region is None:
            expression = (
                integral(integrand, integrand.domain)
                if mesh is None
                else reference_integral(integrand, mesh.domain)
            )
        elif self.integral_type == "dx":
            expression = sum(reference_integral(integrand, c) for c in region)
        else:
            expression = sum(
                reference_integral(trace_integrand(integrand, f), induced_map(f[0], f[1]))
                for f in region
            )
        args = arguments(expression)
        if not args:
            return expression
        return operator(expression, conjugate(args[0]), *args[1:])

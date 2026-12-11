"""Symbolic spaces and functions backed by DOLFINx data."""

from __future__ import annotations

from collections.abc import Callable
from math import prod
from typing import TYPE_CHECKING, Any, Self, TypeVar, cast

import basix
import numpy as np
import numpy.typing as npt
from dolfinx import fem, la
from dolfinx.mesh import Mesh as NativeMesh

from uflx.forms import function as symbolic_function
from uflx.forms import symmetric
from uflx.geometry import create_mesh, euclidean_space
from uflx.nodes import (
    AbstractDomain,
    AbstractExpression,
    AbstractFunctionSpace,
    AbstractTopology,
    Base,
    Mesh,
    TransformationLaw,
)
from uflx.nodes import Function as SymbolicFunction
from uflx.typing import ExpressionScalarType, Extent, NumericalScalarType
from uflx_basix.cells import create_topology
from uflx_basix.spaces import BasixSpace, tensor_product
from uflx_basix.spaces import function_space as basix_space
from uflx_extensions.runtime_arrays import RuntimeArray, runtime_array


class _MeshIdentity(Base):
    identifier = "uflx_dolfinx.MeshIdentity"
    value_fields = index_fields = labels = binding_fields = scope = ()
    native_id: int


def _mesh_identity(mesh: NativeMesh) -> _MeshIdentity:
    native = mesh._cpp_object
    identity = _MeshIdentity(id(native))
    # Keep the native wrapper alive while any symbol refers to this identity.
    vars(identity).setdefault("mesh", native)
    return identity


def _physical_mesh(mesh: NativeMesh) -> Mesh:
    cell = mesh.basix_cell()
    (cmap,) = mesh.geometry.cmaps
    element = basix.create_element(
        basix.ElementFamily.P,
        cell,
        cmap.degree,
        basix.LagrangeVariant(cmap.variant),
        discontinuous=cmap.is_discontinuous,
        dtype=cmap.dtype,
    )
    if element.hash() != cmap.hash():
        raise ValueError("cannot reconstruct the mesh coordinate element from its DOLFINx map")
    ambient = euclidean_space((mesh.geometry.dim,))
    X = tensor_product(basix_space(create_topology(cell), element), ambient)
    x = symbolic_function(X, ("dolfinx.mesh", _mesh_identity(mesh)))
    return create_mesh(x, ambient)


class _SpaceIdentity(Base):
    """Keep the live native space available when a symbolic space is reconstructed."""

    identifier = "uflx_dolfinx.SpaceIdentity"
    value_fields = index_fields = labels = binding_fields = scope = ()
    native_id: int

    @property
    def function_space(self) -> fem.FunctionSpace:
        return vars(self)["function_space"]


class _FunctionSpace(AbstractFunctionSpace):
    """Physical DOLFINx space with a Basix reference basis."""

    identifier = "uflx_dolfinx.FunctionSpace"
    value_fields = index_fields = labels = binding_fields = scope = ()
    reference_space: BasixSpace
    mesh: Mesh
    identity: _SpaceIdentity
    argument_spaces = ()

    @property
    def domain(self) -> Mesh:
        return self.mesh

    @property
    def law(self) -> TransformationLaw:
        return self.reference_space.law

    @property
    def value_shape(self) -> tuple[Extent, ...]:
        return self.law.mapped_shape(self.reference_space.value_shape, self.domain)

    @property
    def scalar_type(self) -> NumericalScalarType:
        return self.reference_space.scalar_type

    def _validate(self) -> None:
        if self.reference_space.domain != self.domain.topology:
            raise ValueError("the reference space must belong to the mesh topology")
        _ = self.value_shape


def functionspace(V: fem.FunctionSpace) -> _FunctionSpace:
    """Describe a function space on its native DOLFINx mesh."""
    element = V.element
    base = basix.finite_element.FiniteElement(element.basix_element)
    # A scalar Basix element can be repeated in a vector or tensor block.
    shape = tuple(map(int, element.value_shape)) if not base.value_shape else ()
    symmetry = (
        len(shape) == 2
        and shape[0] == shape[1]
        and prod(shape) * base.dim != element.space_dimension
    )
    if base.interpolation_nderivs:
        raise NotImplementedError("physical spaces with derivative DOFs are not implemented")
    mesh = _physical_mesh(V.mesh)
    factor = euclidean_space(shape)
    reference = tensor_product(
        basix_space(mesh.topology, base), symmetric(factor) if symmetry else factor
    )
    if reference.num_dofs != element.space_dimension:
        raise ValueError("the DOLFINx element layout is incompatible with the Basix space")
    identity = _SpaceIdentity(id(V._cpp_object))
    vars(identity).setdefault("function_space", V)
    return _FunctionSpace(reference, mesh, identity)


_T = TypeVar("_T", bound="_Terminal")


class _TerminalMeta(type(AbstractExpression)):
    def __call__(cls: type[_T], *args: Any, **kwargs: Any) -> _T:
        # UFLx rebuilds an interned terminal from its symbolic operand.
        if len(args) == 1 and isinstance(args[0], AbstractExpression) and not kwargs:
            return super().__call__(*args)  # pyrefly: ignore[bad-argument-type]
        return cls._from_dolfinx(*args, **kwargs)


class _Terminal(AbstractExpression, metaclass=_TerminalMeta):
    symbol: AbstractExpression

    if TYPE_CHECKING:

        @classmethod
        def _from_dolfinx(cls, *args: Any, **kwargs: Any) -> Self: ...

    @property
    def value_shape(self) -> tuple[Extent, ...]:
        return self.symbol.value_shape

    @property
    def domain(self) -> AbstractDomain | AbstractTopology | None:
        return self.symbol.domain

    @property
    def scalar_type(self) -> ExpressionScalarType:
        return self.symbol.scalar_type

    @property
    def argument_spaces(self) -> tuple[()]:
        return ()

    @property
    def free_indices(self) -> tuple[()]:
        return ()


class Function(_Terminal):
    """A live DOLFINx field usable as a UFLx expression."""

    identifier = "uflx_dolfinx.Function"
    is_terminal = True
    is_pointwise = False
    requires_matching_domains = False
    value_fields = index_fields = labels = binding_fields = scope = commuting = ()

    symbol: SymbolicFunction

    if TYPE_CHECKING:
        data: fem.Function

        def __init__(self, V: fem.FunctionSpace, name: str) -> None: ...

    @property
    def space(self) -> AbstractFunctionSpace:
        return self.symbol.space

    @property
    def x(self) -> la.Vector:
        return self.data.x

    def interpolate(
        self,
        u0: Callable[..., npt.NDArray] | fem.Expression | fem.Function,
        cells0: npt.NDArray[np.int32] | None = None,
        cells1: npt.NDArray[np.int32] | None = None,
    ) -> None:
        self.data.interpolate(u0, cells0, cells1)

    @classmethod
    def _from_dolfinx(cls, V: fem.FunctionSpace, name: str) -> Self:
        """Return the live field identified by its symbolic space and name."""
        symbol = symbolic_function(functionspace(V), ("dolfinx.function", name))
        field = cast(Callable[[AbstractExpression], Self], cls)(symbol)
        if "data" not in vars(field):
            vars(field)["data"] = fem.Function(V, name=name, dtype=V.mesh.geometry.x.dtype)
        elif field.data.function_space._cpp_object != V._cpp_object:
            raise ValueError(f"{name!r} is already bound to a different DOLFINx function space")
        return field


class Constant(_Terminal):
    """A real DOLFINx constant with mutable value storage."""

    identifier = "uflx_dolfinx.Constant"
    is_terminal = True
    is_pointwise = False
    requires_matching_domains = False
    value_fields = index_fields = labels = binding_fields = scope = commuting = ()

    symbol: RuntimeArray

    if TYPE_CHECKING:
        data: fem.Constant

        def __init__(self, domain: NativeMesh, c: npt.ArrayLike, *, name: str) -> None: ...

    @property
    def value(self) -> npt.NDArray:
        return self.data.value

    @classmethod
    def _from_dolfinx(cls, domain: NativeMesh, c: npt.ArrayLike, *, name: str) -> Self:
        """Return a named live constant. The value initializes its first declaration."""
        values = np.asarray(c)
        if values.dtype != domain.geometry.x.dtype:
            raise ValueError(
                f"constant has dtype {values.dtype}, expected {domain.geometry.x.dtype}"
            )
        symbol = runtime_array(
            ("dolfinx.constant", _mesh_identity(domain), name), values.shape, dtype=values.dtype
        )
        field = cast(Callable[[AbstractExpression], Self], cls)(symbol)
        if "data" not in vars(field):
            vars(field)["data"] = fem.Constant(domain, values)
        return field

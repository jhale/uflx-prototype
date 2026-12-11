# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from .arithmetic import (
    Absolute,
    Conjugate,
    Division,
    ImaginaryPart,
    Logarithm,
    Power,
    Product,
    RealPart,
    SquareRoot,
    Sum,
)
from .base import Base
from .calculus import Coordinate, Curl, DirectionalDerivative, Divergence, Gradient, Integral
from .domains import (
    AbstractCoordinateDomain,
    AbstractDomain,
    AbstractReferenceCell,
    EuclideanSpace,
)
from .expressions import AbstractExpression
from .forms import Apply, Form, Function
from .indices import AbstractExtent, Index
from .literals import Boolean, Complex, Float, Integer, Zero
from .logic import Conditional, LessThan
from .maps import DomainMap, PullBack
from .meshes import (
    CellMap,
    Conormal,
    MappedSpace,
    Mesh,
    PushForward,
    ReferenceValue,
    SideMap,
    TransformationLaw,
)
from .scalar_types import ScalarType
from .spaces import (
    AbstractFunctionSpace,
    ConjugateSpace,
    DualSpace,
    SymmetricSpace,
    TensorProductSpace,
)
from .tensors import BroadcastTo, ComponentTensor, Determinant, Indexed, IndexSum, Inverse, Tensor
from .topology import AbstractCellType, AbstractTopology

ValueSpace = EuclideanSpace | SymmetricSpace

__all__ = [
    "Absolute",
    "AbstractCellType",
    "AbstractCoordinateDomain",
    "AbstractDomain",
    "AbstractExpression",
    "AbstractExtent",
    "AbstractFunctionSpace",
    "AbstractReferenceCell",
    "AbstractTopology",
    "Apply",
    "Base",
    "Boolean",
    "BroadcastTo",
    "CellMap",
    "Complex",
    "ComponentTensor",
    "Conditional",
    "Conjugate",
    "ConjugateSpace",
    "Conormal",
    "Coordinate",
    "Curl",
    "Determinant",
    "DirectionalDerivative",
    "Divergence",
    "Division",
    "DomainMap",
    "DualSpace",
    "EuclideanSpace",
    "Float",
    "Form",
    "Function",
    "Gradient",
    "ImaginaryPart",
    "Index",
    "IndexSum",
    "Indexed",
    "Integer",
    "Integral",
    "Inverse",
    "LessThan",
    "Logarithm",
    "MappedSpace",
    "Mesh",
    "Power",
    "Product",
    "PullBack",
    "PushForward",
    "RealPart",
    "ReferenceValue",
    "ScalarType",
    "SideMap",
    "SquareRoot",
    "Sum",
    "SymmetricSpace",
    "Tensor",
    "TensorProductSpace",
    "TransformationLaw",
    "ValueSpace",
    "Zero",
]

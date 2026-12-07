"""Static signatures of algebraic zero rewrites."""

from uflx.algorithms import simplify
from uflx.arithmetic import num
from uflx.forms import form, function
from uflx.nodes import Zero
from uflx.tensors import broadcast_to, index, index_sum

from .spaces import space


def test_indexed_zero_keeps_shape_type_and_free_indices():
    i = index("i")
    x = function(space("V", None, scalar_type="real"), "x")
    component = broadcast_to(num(0.0), (3,))[i]
    product = component * (num(1j) * x)
    result = simplify(product)
    assert result is Zero((), ((i, 3),), (), "complex")
    assert simplify(index_sum(product, (i,))) is Zero((), (), (), "complex")


def test_zero_product_preserves_form_axis():
    V = space("V", None, scalar_type="real")
    v = function(V, "v")
    linear = form(v, (v,))
    assert simplify(num(0) * linear) is Zero((), (), (V,), "real")
    assert simplify(linear * num(1.0)) is linear

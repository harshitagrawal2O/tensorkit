"""M7 shape, overlap, runtime and gradient checks."""

from time import perf_counter
from timeit import repeat

import numpy as np
import pytest

from tensorkit.gradcheck import gradcheck_or_raise
from tensorkit.nn import Conv2d, MaxPool2d, Parameter
from tensorkit.nn.conv import col2im, im2col
from tensorkit.tensor import Tensor

pytestmark = pytest.mark.m7


@pytest.mark.parametrize("kernel", [1, 3, 5])
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("padding", [0, 1, 2])
def test_conv_output_shape_table(f64, kernel, stride, padding):
    layer = Conv2d(3, 5, kernel, stride=stride, padding=padding, seed=1)
    oh = (8 + 2 * padding - kernel) // stride + 1
    ow = (11 + 2 * padding - kernel) // stride + 1
    assert layer(f64(2, 3, 8, 11)).shape == (2, 5, oh, ow)


def test_col2im_accumulates_overlaps():
    grad = col2im(np.ones((9, 9)), (1, 1, 3, 3), (3, 3), (1, 1), (1, 1))
    np.testing.assert_array_equal(grad[0, 0], [[4, 6, 4], [6, 9, 6], [4, 6, 4]])


def test_col2im_is_adjoint_on_strided_input(rng):
    x = rng.normal(size=(2, 3, 7, 9))[:, :, ::-1]
    args = ((2, 3), (2, 1), (0, 2), (3, 2))
    cols = im2col(x, *args)
    y = rng.normal(size=cols.shape)
    np.testing.assert_allclose(np.vdot(cols, y), np.vdot(x, col2im(y, x.shape, *args)))


def test_conv_gradcheck(f64):
    layer = Conv2d(3, 2, (3, 2), stride=(1, 2), padding=(1, 0), dilation=(1, 2), seed=7)
    x = f64(2, 3, 8, 8)
    layer.weight = Parameter(layer.weight.data.astype(np.float64))
    layer.bias = Parameter(np.zeros(2))
    gradcheck_or_raise(layer, [x])
    assert len(list(layer.parameters())) == 2
    np.testing.assert_array_equal(layer.bias.grad, [48, 48])
    expected = im2col(x.data, (3, 2), (1, 2), (1, 0), (1, 2)).sum(axis=0)
    for grad in layer.weight.grad:
        np.testing.assert_allclose(grad.ravel(), expected)


def test_conv_cross_correlation_without_bias():
    layer = Conv2d(1, 1, (1, 2), bias=False, seed=3)
    layer.weight = Parameter(np.array([[[[1.0, -2.0]]]]))
    y = layer(Tensor([[[[1, 2, 4]]]]))
    np.testing.assert_array_equal(y.data, [[[[-3, -6]]]])
    assert len(list(layer.parameters())) == 1


def test_maxpool_backward_routes_to_argmax():
    x = Tensor([[[[-4, -1, -1], [-5, -6, -7]]]], requires_grad=True)
    out = MaxPool2d(2, stride=1, padding=(0, 1))(x)
    np.testing.assert_array_equal(out.data, [[[[-4, -1, -1, -1]]]])
    out.sum().backward()
    np.testing.assert_array_equal(x.grad, [[[[1, 2, 1], [0, 0, 0]]]])


def test_maxpool_padding_cannot_win_a_tie():
    x = Tensor(np.full((1, 1, 1, 1), -np.inf), requires_grad=True)
    MaxPool2d(2, stride=1, padding=1)(x).sum().backward()
    np.testing.assert_array_equal(x.grad, [[[[4]]]])


def test_pool_default_stride(f64):
    x = f64(2, 3, 6, 8)
    y = MaxPool2d((3, 2))(x)
    np.testing.assert_array_equal(y.data, x.data.reshape(2, 3, 2, 3, 4, 2).max(axis=(3, 5)))


def test_invalid_geometry():
    with pytest.raises(ValueError):
        Conv2d(1, 2, 3, stride=0)
    with pytest.raises(ValueError):
        im2col(np.ones((1, 1, 2, 3)), (3, 3), (1, 1), (0, 0))


def _naive_im2col(x):
    n, c, h, w = x.shape
    cols = np.empty((n, h - 2, w - 2, c, 3, 3), dtype=x.dtype)
    for b in range(n):
        for y in range(h - 2):
            for z in range(w - 2):
                for ch in range(c):
                    for i in range(3):
                        for j in range(3):
                            cols[b, y, z, ch, i, j] = x[b, ch, y + i, z + j]
    return cols.reshape(-1, c * 9)


@pytest.mark.slow
def test_im2col_speed(rng):
    x = rng.standard_normal((32, 3, 32, 32))
    start = perf_counter()
    expected = _naive_im2col(x)
    reference = perf_counter() - start
    unfold = lambda: im2col(x, (3, 3), (1, 1), (0, 0))
    np.testing.assert_array_equal(unfold(), expected)
    elapsed = min(repeat(unfold, number=5, repeat=3)) / 5
    assert reference / elapsed >= 20, f"speedup was {reference / elapsed:.1f}x"

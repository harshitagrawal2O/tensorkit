"""Convolution and pooling -- Milestone 7.

A direct six-nested-loop convolution is correct and unusably slow in Python. im2col trades
memory for speed: unfold every receptive field into a row, so the whole convolution becomes one
matrix multiply, which NumPy hands to BLAS. The unfolded matrix is ``k*k`` times larger than the
input -- that is the trade, and stating it is part of the deliverable.

Concepts: ``docs/concepts/convolution-im2col.md``.
Tests: ``tests/test_conv.py``.
"""

from __future__ import annotations

import numpy as np

from tensorkit.nn.module import Module, Parameter
from tensorkit.tensor import BackwardFn, Tensor

__all__ = ["Conv2d", "MaxPool2d", "Flatten", "im2col", "col2im"]


def _pair(value: int | tuple[int, int]) -> tuple[int, int]:
    return (value, value) if isinstance(value, int) else value


def im2col(
    x: np.ndarray,
    kernel: tuple[int, int],
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int] = (1, 1),
) -> np.ndarray:
    """Unfold ``(N, C, H, W)`` into ``(N * H_out * W_out, C * kh * kw)``.

    Each row is one flattened receptive field, so ``cols @ weight_matrix`` is the convolution.

    Two implementations are worth knowing and the tests accept either:
      * ``np.lib.stride_tricks.as_strided`` -- zero-copy view, fastest, and unforgiving: wrong
        strides read arbitrary memory instead of raising.
      * Explicit fancy indexing with precomputed index arrays -- slower, allocates, and far
        easier to get right. Start here, then optimise once the test passes.

    Invariants:
        Output shape is exactly ``(N * H_out * W_out, C * kh * kw)`` (I-CONV-COL).
        Padding contributes zeros, and those zeros must not receive gradient in col2im.

    Complexity: O(N * C * kh * kw * H_out * W_out) time and the same in memory -- the memory
    figure is the one to quote when asked what im2col costs.
    """
    n, c, h, w = x.shape
    oh, ow = Conv2d.output_shape(h, w, kernel, stride, padding, dilation)
    kh, kw = kernel
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    if ph or pw:
        x = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    windows = np.lib.stride_tricks.sliding_window_view(
        x, (1 + dh * (kh - 1), 1 + dw * (kw - 1)), axis=(2, 3)
    )
    fields = windows[:, :, ::sh, ::sw, ::dh, ::dw]
    return fields.transpose(0, 2, 3, 1, 4, 5).reshape(n * oh * ow, c * kh * kw)


def col2im(
    cols: np.ndarray,
    input_shape: tuple[int, int, int, int],
    kernel: tuple[int, int],
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int] = (1, 1),
) -> np.ndarray:
    """Fold ``cols`` back into ``(N, C, H, W)`` -- the backward of :func:`im2col`.

    **This is a scatter-add, not a scatter-assign.** When ``stride < kernel``, receptive fields
    overlap, so one input pixel appears in several rows of ``cols`` and its gradient is the sum
    over all of them. ``out[idx] = vals`` keeps whichever write landed last; ``np.add.at`` (or
    an equivalent accumulate) is required.

    The bug is invisible at ``stride == kernel`` -- no overlap, nothing to accumulate -- which
    is exactly why ``tests/test_conv.py::test_col2im_accumulates_overlaps`` uses ``stride=1``
    with a 3x3 kernel (I-CONV-COL).
    """
    n, c, h, w = input_shape
    oh, ow = Conv2d.output_shape(h, w, kernel, stride, padding, dilation)
    kh, kw = kernel
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    if cols.shape != (n * oh * ow, c * kh * kw):
        raise ValueError("column shape does not match the input geometry")
    fields = cols.reshape(n, oh, ow, c, kh, kw).transpose(0, 3, 1, 2, 4, 5)
    padded = np.zeros((n, c, h + 2 * ph, w + 2 * pw), dtype=cols.dtype)
    # For one kernel offset, the destination pixels are distinct. Different
    # offsets can overlap, so accumulate one strided plane at a time.
    for i in range(kh):
        rows = slice(i * dh, i * dh + oh * sh, sh)
        for j in range(kw):
            width = slice(j * dw, j * dw + ow * sw, sw)
            padded[:, :, rows, width] += fields[:, :, :, :, i, j]
    return padded[:, :, ph : ph + h, pw : pw + w]


class Conv2d(Module):
    """2-D convolution via im2col.

    Args:
        in_channels: Input channel count.
        out_channels: Output channel count.
        kernel_size: Int or ``(kh, kw)``.
        stride: Int or ``(sh, sw)``.
        padding: Int or ``(ph, pw)``, zero padding.
        dilation: Int or ``(dh, dw)``.
        bias: Whether to learn a per-output-channel bias.
        seed: Optional seed for reproducible initialisation.

    Note this is cross-correlation, not mathematical convolution -- no kernel flip. Every deep
    learning framework does the same, because a learned kernel absorbs the flip. Knowing that
    the name is wrong is a good interview answer.

    Invariants:
        I-CONV-SHAPE: ``H_out = (H + 2p - d*(k-1) - 1) // s + 1``, asserted against a table.
        Passes float64 gradcheck on a small input.
        Weight shape ``(out_channels, in_channels, kh, kw)``; bias ``(out_channels,)``.

    Tests: tests/test_conv.py::test_conv_output_shape_table
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        bias: bool = True,
        seed: int | None = None,
    ) -> None:
        """Normalise the int-or-pair arguments and initialise the weight and bias."""
        super().__init__()
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.dilation = _pair(dilation)
        kh, kw = self.kernel_size
        if (
            min(in_channels, out_channels, kh, kw, *self.stride, *self.dilation) < 1
            or min(self.padding) < 0
        ):
            raise ValueError(
                "expected positive channels, kernel, stride and dilation and nonnegative padding"
            )
        bound = np.sqrt(6 / (in_channels * kh * kw))
        weights = np.random.default_rng(seed).uniform(
            -bound, bound, (out_channels, in_channels, kh, kw)
        )
        self.weight = Parameter(weights.astype(np.float32))
        self.bias = Parameter(np.zeros(out_channels, dtype=np.float32)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        """Convolve ``(N, C_in, H, W)`` to ``(N, C_out, H_out, W_out)``."""
        n, c, h, w = x.shape
        out_channels, in_channels, _, _ = self.weight.shape
        if c != in_channels:
            raise ValueError(f"expected {in_channels} input channels, got {c}")
        geometry = (self.kernel_size, self.stride, self.padding, self.dilation)
        oh, ow = self.output_shape(h, w, *geometry)

        def make_backward(out: Tensor) -> BackwardFn:
            def backward() -> None:
                assert out.grad is not None
                x.accumulate_grad(col2im(out.grad, (n, c, h, w), *geometry))

            return backward

        cols = Tensor.from_op(im2col(x.data, *geometry), (x,), "im2col", make_backward)
        result = cols @ self.weight.reshape(out_channels, -1).transpose(1, 0)
        if self.bias is not None:
            result = result + self.bias
        return result.reshape(n, oh, ow, out_channels).transpose(0, 3, 1, 2)

    @staticmethod
    def output_shape(
        h: int,
        w: int,
        kernel: tuple[int, int],
        stride: tuple[int, int],
        padding: tuple[int, int],
        dilation: tuple[int, int],
    ) -> tuple[int, int]:
        """Return ``(H_out, W_out)`` for the given geometry (I-CONV-SHAPE)."""
        if min(*kernel, *stride, *dilation) < 1 or min(padding) < 0:
            raise ValueError(
                "expected positive kernel, stride and dilation and nonnegative padding"
            )
        oh = (h + 2 * padding[0] - dilation[0] * (kernel[0] - 1) - 1) // stride[0] + 1
        ow = (w + 2 * padding[1] - dilation[1] * (kernel[1] - 1) - 1) // stride[1] + 1
        if min(oh, ow) < 1:
            raise ValueError("effective kernel exceeds padded input")
        return oh, ow


class MaxPool2d(Module):
    """Max pooling over non-overlapping (or overlapping) windows.

    Backward routes the incoming gradient to the **argmax position only**, zero elsewhere.
    Ties break deterministically on the first occurrence. Routing to every tied position
    multiplies the gradient by the tie count -- rare with float inputs, common the moment a
    ReLU has zeroed a whole window.

    Tests: tests/test_conv.py::test_maxpool_backward_routes_to_argmax
    """

    def __init__(
        self,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] = 0,
    ) -> None:
        """Normalise the arguments. ``stride`` defaults to ``kernel_size``."""
        super().__init__()
        self.kernel_size = _pair(kernel_size)
        self.stride = self.kernel_size if stride is None else _pair(stride)
        self.padding = _pair(padding)
        if min(*self.kernel_size, *self.stride) < 1 or any(
            p < 0 or p >= k for p, k in zip(self.padding, self.kernel_size, strict=True)
        ):
            raise ValueError("expected positive kernel and stride and 0 <= padding < kernel")

    def forward(self, x: Tensor) -> Tensor:
        """Pool ``(N, C, H, W)`` down to ``(N, C, H_out, W_out)``."""
        n, c, h, w = x.shape
        kernel, stride, padding = self.kernel_size, self.stride, self.padding
        oh, ow = Conv2d.output_shape(h, w, kernel, stride, padding, (1, 1))
        ph, pw = padding
        data = x.data
        if ph or pw:
            data = np.pad(data, ((0, 0), (0, 0), (ph, ph), (pw, pw)), constant_values=-np.inf)
        fields = im2col(data, kernel, stride, (0, 0)).reshape(n * oh * ow, c, -1)
        indices = fields.argmax(axis=2, keepdims=True)
        values = np.take_along_axis(fields, indices, axis=2)
        if (ph or pw) and np.isneginf(values).any():
            # An all -inf window can tie with the padding. Choose its first real pixel.
            rows = np.maximum(ph - np.arange(oh) * stride[0], 0)
            cols = np.maximum(pw - np.arange(ow) * stride[1], 0)
            first = (rows[:, None] * kernel[1] + cols).reshape(1, oh * ow, 1, 1)
            indices = np.where(
                np.isneginf(values).reshape(n, oh * ow, c, 1),
                first,
                indices.reshape(n, oh * ow, c, 1),
            ).reshape(-1, c, 1)
        shape = fields.shape

        def make_backward(out: Tensor) -> BackwardFn:
            def backward() -> None:
                assert out.grad is not None
                grad = out.grad.transpose(0, 2, 3, 1).reshape(-1, c, 1)
                routed = np.zeros(shape, dtype=grad.dtype)
                np.put_along_axis(routed, indices, grad, axis=2)
                cols = routed.reshape(n * oh * ow, -1)
                x.accumulate_grad(col2im(cols, (n, c, h, w), kernel, stride, padding))

            return backward

        pooled = values.reshape(n, oh, ow, c).transpose(0, 3, 1, 2)
        return Tensor.from_op(pooled, (x,), "max_pool2d", make_backward)


class Flatten(Module):
    """Flatten every axis from ``start_dim`` onwards. Backward reshapes back."""

    def __init__(self, start_dim: int = 1) -> None:
        """Store the first axis to flatten."""
        raise NotImplementedError("Milestone 4")

    def forward(self, x: Tensor) -> Tensor:
        """Return the flattened tensor."""
        raise NotImplementedError("Milestone 4")

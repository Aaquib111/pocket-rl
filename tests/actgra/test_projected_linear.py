from functools import partial

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from actgra.projected_linear import ProjectedLinearFn, convert_linear_to_projected

type Inputs = tuple[Tensor, Tensor, Tensor | None, Tensor, Tensor]


@pytest.mark.parametrize(
    ("dtype", "large"), [(torch.bfloat16, 256), (torch.float16, 2048)]
)
def test_proxy_accumulates_in_fp32_without_copying_weights(dtype, large) -> None:
    model = nn.Sequential(nn.Linear(4, 2, bias=False, dtype=dtype))
    layer = convert_linear_to_projected(model, projection_rank=2)[0]
    layer.projection.copy_(torch.eye(4, 2))

    # The middle contribution would round away in the weight dtype.
    for value in (large, 1, -large):
        layer(torch.full((1, 4), value, dtype=dtype)).sum().backward()

    assert layer.A.data_ptr() == layer.weight.data_ptr()
    assert layer.A.dtype == dtype
    torch.testing.assert_close(layer.A.grad, torch.ones(2, 2, dtype=torch.float32))


@pytest.mark.parametrize("input_shape", [(6, 5), (2, 3, 5), (2, 3, 4, 5)])
@pytest.mark.parametrize("with_bias", [False, True], ids=["no_bias", "bias"])
class TestProjectedLinearMatchesReference:
    @pytest.fixture
    def inputs(self, input_shape: tuple[int, ...], with_bias: bool) -> Inputs:
        generator = torch.Generator().manual_seed(0)
        randn = partial(torch.randn, dtype=torch.float64, generator=generator)
        d_in, d_out, rank = input_shape[-1], 7, 2
        x = randn(input_shape, requires_grad=True)
        weight = randn(d_out, d_in)
        bias = randn(d_out, requires_grad=True) if with_bias else None
        projection = torch.linalg.qr(randn(d_in, rank)).Q
        auxiliary = weight[:, :rank].detach().requires_grad_()
        return x, weight, bias, projection, auxiliary

    @torch.no_grad()
    def test_forward(self, inputs: Inputs) -> None:
        x, weight, bias, _, _ = inputs
        expected = F.linear(x, weight, bias)
        actual = ProjectedLinearFn.apply(*inputs)
        torch.testing.assert_close(actual, expected)

    def test_backward(self, inputs: Inputs) -> None:
        x, weight, bias, projection, auxiliary = inputs
        reference_weight = weight.detach().requires_grad_()
        expected = F.linear(x, reference_weight, bias)
        actual = ProjectedLinearFn.apply(*inputs)
        grad_output = torch.randn_like(
            expected, generator=torch.Generator().manual_seed(1)
        )

        shared = (x,) if bias is None else (x, bias)
        dw, *reference_grads = torch.autograd.grad(
            expected, (reference_weight, *shared), grad_output
        )
        da, *actual_grads = torch.autograd.grad(
            actual, (auxiliary, *shared), grad_output
        )

        torch.testing.assert_close(actual_grads, reference_grads)
        torch.testing.assert_close(da, dw @ projection)

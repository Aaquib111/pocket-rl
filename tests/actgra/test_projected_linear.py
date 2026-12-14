from functools import partial

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from actgra.projected_linear import ProjectedLinearFn

type Inputs = tuple[Tensor, Tensor, Tensor | None, Tensor, Tensor]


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

from torch import nn, optim, autograd
from torch import Tensor
import torch.nn.functional as F
from typing import Any
from jaxtyping import Float


class ProjectedLinearFn(autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input: Float[Tensor, "... d_in"],
        weight: Float[Tensor, "d_out d_in"],
        bias: Float[Tensor, "d_out"] | None,
        projection: Float[Tensor, "d_in d_rank"],
        A: Float[Tensor, "d_out d_rank"],
    ) -> Float[Tensor, "... d_out"]:
        output: Float[Tensor, "... d_out"] = F.linear(input, weight, bias)
        projected_input: Float[Tensor, "flat d_rank"] = (
            input.flatten(0, -2) @ projection
        )

        ctx.save_for_backward(weight, projected_input)
        ctx.is_bias_none = bias == None
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Any:
        # grad_out is (... d_out)
        # d_input, d_weight, d_bias, d_projection, d_A
        # d_weight = Q.T @ dL_dout * (x * Q)
        weight, projected_input = ctx.saved_tensors

        if ctx.is_bias_none:
            d_bias = None
        else:
            d_bias: Float[Tensor, "d_out"] = grad_output.sum(
                tuple(range(grad_output.ndim - 1))
            )

        d_input: Float[Tensor, "batch seq d_in"] = grad_output @ weight
        d_weight = None
        d_projection = None
        d_A = grad_output.flatten(start_dim=0, end_dim=-2).T @ projected_input

        return d_input, d_weight, d_bias, d_projection, d_A

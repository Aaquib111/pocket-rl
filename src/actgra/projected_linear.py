from typing import Any

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor, autograd, nn

from .profiler import trace_if_enabled

_Bias = Float[Tensor, "d_out"]


class ProjectedLinearFn(autograd.Function):
    @staticmethod
    @trace_if_enabled("projected_linear_fwd")
    def forward(
        ctx,
        input: Float[Tensor, "... d_in"],
        weight: Float[Tensor, "d_out d_in"],
        bias: _Bias | None,
        projection: Float[Tensor, "d_in d_rank"],
        A: Float[Tensor, "d_out d_rank"],
    ) -> Float[Tensor, "... d_out"]:
        output: Float[Tensor, "... d_out"] = F.linear(input, weight, bias)
        projected_input: Float[Tensor, "flat d_rank"] = (
            input.reshape(-1, input.shape[-1]) @ projection
        )

        ctx.save_for_backward(weight, projected_input)
        return output

    @staticmethod
    @trace_if_enabled("projected_linear_bwd")
    def backward(ctx: Any, grad_output: Tensor) -> Any:
        (
            input_needs_grad,
            weight_needs_grad,
            bias_needs_grad,
            projection_needs_grad,
            A_needs_grad,
        ) = ctx.needs_input_grad
        assert not weight_needs_grad, (
            "Weights should have been set to not need gradient!"
        )
        assert not projection_needs_grad, "Projection should never need gradient!"

        weight, projected_input = ctx.saved_tensors
        flattened_grad_output = grad_output.reshape(-1, grad_output.shape[-1])
        d_bias: _Bias | None = flattened_grad_output.sum(0) if bias_needs_grad else None
        d_input: Float[Tensor, "... d_in"] | None = (
            grad_output @ weight if input_needs_grad else None
        )
        d_A = flattened_grad_output.T @ projected_input if A_needs_grad else None
        d_weight = None
        d_projection = None

        return d_input, d_weight, d_bias, d_projection, d_A


class ProjectedLinear(nn.Module):
    def __init__(
        self,
        linear: nn.Linear,
        projection: Float[Tensor, "d_in d_rank"],
    ):
        super().__init__()

        linear.weight.requires_grad = False
        self.weight = linear.weight
        self.in_features = self.weight.shape[1]
        self.out_features = self.weight.shape[0]
        self.bias = linear.bias

        if projection.shape[0] != linear.in_features:
            raise ValueError(
                f"Incorrect projection weight! Expected dim 0 to have size {linear.in_features}, got {projection.shape[0]}"
            )
        if projection.shape[1] > linear.out_features:
            raise ValueError(
                f"Incorrect projection weight! Expected dim 1 to have size <= {linear.out_features}, got {projection.shape[1]}"
            )

        self.register_buffer("projection", projection)
        self.A = nn.Parameter(
            linear.weight[:, : projection.shape[-1]].detach(), requires_grad=True
        )
        if self.A.dtype in (torch.float16, torch.bfloat16):
            # Autograd casts each projected gradient before adding it to A.grad.
            self.A.grad_dtype = torch.float32
        self.projected_linear_function = ProjectedLinearFn.apply

    def forward(self, x: Float[Tensor, "... d_in"]):
        if not torch.is_grad_enabled():
            return nn.functional.linear(x, self.weight, self.bias)
        return self.projected_linear_function(
            x, self.weight, self.bias, self.projection, self.A
        )


def convert_linear_to_projected(model: nn.Module, projection_rank: int):
    """Wrap after device and dtype conversion so A keeps sharing weight storage."""
    linear_names = [
        name for name, m in model.named_modules() if isinstance(m, nn.Linear)
    ]

    for name in linear_names:
        if "." in name:
            parent_name, attr_name = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
        else:
            parent = model
            attr_name = name

        linear = getattr(parent, attr_name)

        new_layer = ProjectedLinear(
            linear=linear,
            projection=linear.weight.new_empty((linear.in_features, projection_rank)),
        )

        setattr(parent, attr_name, new_layer)

    return model

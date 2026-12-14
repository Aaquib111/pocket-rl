from typing import Generator
import math
from collections.abc import Callable
from contextlib import contextmanager

import torch
from torch import nn, optim

from .projected_linear import ProjectedLinear


class ActGRA(optim.Optimizer):
    """Use RowAdam for projected weights and AdamW for ordinary parameters."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 3e-4,
        rank: int = 128,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0,
        refresh_interval: int = 8,
    ) -> None:
        self.model = model
        self.refresh_interval = refresh_interval
        self.num_steps_since_calibration = self.refresh_interval
        self.projected_layers = {
            module.A: module
            for module in model.modules()
            if isinstance(module, ProjectedLinear)
        }
        defaults = {
            "lr": lr,
            "rank": rank,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(model.parameters(), defaults)

    @torch.no_grad()
    def step(
        self, closure: Callable[[], torch.Tensor | float] | None = None
    ) -> torch.Tensor | float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        updated = False
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            decay = 1 - lr * group["weight_decay"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                layer = self.projected_layers.get(param)
                state = self.state[param]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(grad)
                    state["exp_avg_sq"] = (
                        torch.zeros_like(grad)
                        if layer is None
                        else grad.new_zeros((grad.shape[0], 1))
                    )

                state["step"] += 1
                step = state["step"]
                mean = state["exp_avg"]
                second = state["exp_avg_sq"]
                mean.lerp_(grad, 1 - beta1)
                if layer is None:
                    second.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                else:
                    row_mean_square = grad.square().mean(dim=1, keepdim=True)
                    second.lerp_(row_mean_square, 1 - beta2)

                step_size = lr / (1 - beta1**step)
                denom = second.sqrt().div_(math.sqrt(1 - beta2**step)).add_(eps)
                if layer is None:
                    param.mul_(decay).addcdiv_(mean, denom, value=-step_size)
                else:
                    projection = layer.projection
                    scale = math.sqrt(layer.in_features / projection.shape[1])
                    layer.weight.addmm_(
                        mean / denom, projection.T, beta=decay, alpha=-step_size * scale
                    )
                updated = True

        if updated:
            self.num_steps_since_calibration += 1
        return loss

    @property
    def needs_calibration(self) -> bool:
        return self.num_steps_since_calibration >= self.refresh_interval

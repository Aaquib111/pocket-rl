import math
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial

import torch
from torch import nn, optim

from .act_sketch import ActivationSketch
from .profiler import trace_if_enabled, trace_if_enabled_ctx
from .projected_linear import ProjectedLinear
from .rounding_remainder import RoundingRemainder


@dataclass
class ActivationHookManager:
    handle: torch.utils.hooks.RemovableHandle
    module: ProjectedLinear
    sketch: ActivationSketch


class ActGRA(optim.Optimizer):
    """AdamW with Activation Gradients."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 3e-4,
        rank: int = 128,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0,
        refresh_interval: int = 8,
        *,
        remainder_bits: int = 8,
        rounding_generator: torch.Generator | None = None,
        compile_remainder: bool = True,
    ) -> None:
        if remainder_bits not in (4, 8):
            raise ValueError("remainder_bits must be 4 or 8")
        self.model = model
        self.refresh_interval = refresh_interval
        self.rounding_generator = rounding_generator
        self.compile_remainder = compile_remainder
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
            "remainder_bits": remainder_bits,
        }
        super().__init__(model.parameters(), defaults)

    def load_state_dict(self, state_dict: dict) -> None:
        # PyTorch casts tensor state to the parameter dtype. Keep the full-size
        # INT8 buffers out of that cast, and restore row variances from the source.
        saved_state = state_dict["state"]
        without_counts = {
            key: {k: v for k, v in entry.items() if k != "remainder"}
            for key, entry in saved_state.items()
        }
        super().load_state_dict({**state_dict, "state": without_counts})
        for group, saved in zip(
            self.param_groups, state_dict["param_groups"], strict=True
        ):
            # Checkpoints from before packed remainders always used INT8.
            group.setdefault("remainder_bits", 8)
            for param, key in zip(group["params"], saved["params"], strict=True):
                if param not in self.projected_layers or not self.state.get(param):
                    continue
                variance = saved_state[key]["exp_avg_sq"]
                self.state[param]["exp_avg_sq"] = variance.to(
                    device=param.device, dtype=param.grad_dtype, copy=True
                )
                counts = saved_state[key].get("remainder")
                if counts is not None and param.dtype == torch.bfloat16:
                    self.state[param]["remainder"] = counts.to(param.device, copy=True)

    @trace_if_enabled("act_gra_step")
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
                    state["exp_avg"] = torch.zeros_like(
                        grad if layer is None else param
                    )
                    state["exp_avg_sq"] = (
                        torch.zeros_like(grad)
                        if layer is None
                        else grad.new_zeros((grad.shape[0], 1))
                    )

                state["step"] += 1
                step = state["step"]
                # Use the unrounded momentum for this step, but store it compactly.
                mean = state["exp_avg"].to(grad.dtype)
                second = state["exp_avg_sq"]
                mean.lerp_(grad, 1 - beta1)
                if layer is None:
                    second.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                else:
                    state["exp_avg"].copy_(mean)
                    row_mean_square = grad.square().mean(dim=1, keepdim=True)
                    second.lerp_(row_mean_square, 1 - beta2)

                step_size = lr / (1 - beta1**step)
                denom = second.sqrt().div_(math.sqrt(1 - beta2**step)).add_(eps)
                if layer is None:
                    param.mul_(decay).addcdiv_(mean, denom, value=-step_size)
                else:
                    with trace_if_enabled_ctx("act_gra_step_proj_grad"):
                        projection = layer.projection
                        scale = math.sqrt(layer.in_features / projection.shape[1])
                        update = (
                            (mean / denom).mul_(-step_size * scale).to(projection.dtype)
                        )
                        if layer.weight.dtype == torch.bfloat16:
                            remainder = RoundingRemainder(
                                layer.weight,
                                bits=group["remainder_bits"],
                                counts=state.get("remainder"),
                                compiled=self.compile_remainder,
                            )
                            remainder.add_low_rank_(
                                update,
                                projection,
                                decay=decay,
                                generator=self.rounding_generator,
                            )
                            state["remainder"] = remainder.counts
                        else:
                            layer.weight.addmm_(update, projection.T, beta=decay)
                updated = True

        if updated:
            self.num_steps_since_calibration += 1
        return loss

    @property
    def needs_calibration(self) -> bool:
        return self.num_steps_since_calibration >= self.refresh_interval

    @contextmanager
    def calibrate(self, *, generator: torch.Generator | None = None) -> Generator[None]:
        """Fit each projected layer's basis from unpadded, no-grad forward passes."""
        with trace_if_enabled_ctx("act_gra_calibrate"):
            yield from self._calibrate(generator)

    def _calibrate(self, generator: torch.Generator | None) -> Generator[None]:
        def _hook(_module, args, *, sketch: ActivationSketch) -> None:
            sketch.add(args[0])

        managers: list[ActivationHookManager] = []
        try:
            for module in self.projected_layers.values():
                sketch = ActivationSketch(
                    *module.projection.shape,
                    device=module.projection.device,
                    generator=generator,
                )
                handle = module.register_forward_pre_hook(partial(_hook, sketch=sketch))
                managers.append(ActivationHookManager(handle, module, sketch))

            with torch.no_grad():
                yield
        finally:
            for manager in managers:
                manager.handle.remove()

        # Release sketches as we fit, but don't change any layer until all fits succeed.
        fitted = {}
        while managers:
            manager = managers.pop()
            fitted[manager.module] = manager.sketch.compute_basis()

        for module, new_projection in fitted.items():
            momentum = self.state.get(module.A, {}).get("exp_avg")
            if momentum is not None:
                with torch.autocast(module.projection.device.type, enabled=False):
                    transport = module.projection.float().T @ new_projection
                    momentum.copy_(momentum.float() @ transport)
            module.projection.copy_(new_projection)

        self.num_steps_since_calibration = 0

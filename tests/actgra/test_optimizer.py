import copy

import pytest
import torch
from torch import nn

from actgra.optimizer import ActGRA
from actgra.projected_linear import ProjectedLinear


def test_ordinary_parameters_match_adamw() -> None:
    model = nn.Linear(3, 2, dtype=torch.float64)
    reference = copy.deepcopy(model)
    optimizer = ActGRA(model)
    settings = {"lr": 0.02, "betas": (0.8, 0.95), "eps": 1e-5, "weight_decay": 0.1}
    optimizer.param_groups[0].update(settings)
    adamw = torch.optim.AdamW(reference.parameters(), **settings)
    generator = torch.Generator().manual_seed(0)

    for step in range(3):
        for param, ref in zip(model.parameters(), reference.parameters(), strict=True):
            grad = torch.randn_like(param, generator=generator)
            # A skipped bias update gives it a different bias-correction clock.
            if step == 1 and param is model.bias:
                grad = None
            param.grad = ref.grad = grad

        optimizer.step()
        adamw.step()
        torch.testing.assert_close(model.state_dict(), reference.state_dict())


def test_projected_update_decays_full_weight_without_writing_proxy() -> None:
    # A aliases the first two columns. The projection updates only the last two.
    projection = torch.eye(8, dtype=torch.float64)[:, -2:]
    layer = ProjectedLinear(
        nn.Linear(8, 2, bias=False, dtype=torch.float64), projection
    )
    optimizer = ActGRA(layer, lr=0.1, betas=(0.5, 0.9), eps=0.0, weight_decay=0.1)
    expected = layer.weight.detach().clone()
    grad = torch.tensor([[1.0, 7.0], [1.0, -1.0]], dtype=torch.float64)
    row_rms = grad.square().mean(dim=1, keepdim=True).sqrt()

    # Opposite gradients leave the same row RMS, but change the corrected mean.
    for incoming, corrected_mean in [(grad, grad), (-grad, -grad / 3)]:
        layer.A.grad = incoming
        optimizer.step()
        expected.mul_(0.99)
        expected[:, -2:] -= 0.2 * corrected_mean / row_rms
        torch.testing.assert_close(layer.weight, expected)


def test_bf16_projected_step_and_resume_preserve_moment_precision() -> None:
    layer = ProjectedLinear(
        nn.Linear(8, 2, bias=False, dtype=torch.bfloat16),
        torch.eye(8, 2, dtype=torch.bfloat16),
    )
    layer.weight.zero_()
    optimizer = ActGRA(layer, lr=0.125)
    inputs = torch.tensor([[1, 3, 0, 0, 0, 0, 0, 0]], dtype=torch.bfloat16)
    layer(inputs).sum().backward()
    optimizer.step()

    expected = -0.25 * inputs.float() / 5**0.5
    torch.testing.assert_close(
        layer.weight, expected.expand(2, -1).bfloat16(), rtol=0, atol=0
    )
    state = optimizer.state[layer.A]
    torch.testing.assert_close(state["exp_avg"], (0.1 * layer.A.grad).bfloat16())
    torch.testing.assert_close(state["exp_avg_sq"], torch.full((2, 1), 0.05))

    resumed = ActGRA(layer)
    resumed.load_state_dict(optimizer.state_dict())
    torch.testing.assert_close(resumed.state[layer.A], state, rtol=0, atol=0)


@pytest.mark.parametrize("bits", [4, 8])
def test_compiled_remainder_matches_eager_across_blocks(bits: int) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def run(compiled: bool):
        # An odd final block exercises the packed tail at a nonzero offset.
        layer = ProjectedLinear(
            nn.Linear(3, 1025, bias=False, device=device, dtype=torch.bfloat16),
            torch.tensor([[1], [-1], [0]], device=device, dtype=torch.bfloat16),
        )
        layer.weight.fill_(1.5)
        generator = torch.Generator(device=device).manual_seed(42)
        optimizer = ActGRA(
            layer,
            lr=0.0015,
            remainder_bits=bits,
            rounding_generator=generator,
            compile_remainder=compiled,
        )
        layer.A.grad = torch.ones(1025, 1, device=device)
        for _ in range(3):
            optimizer.step()
        return (
            layer.weight,
            optimizer.state[layer.A]["remainder"],
            generator.get_state(),
        )

    # Exercise graph capture without requiring a native compiler on CPU.
    backend = "aot_eager" if device == "cpu" else None
    with torch.compiler.set_stance(force_backend=backend):
        torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


@pytest.mark.parametrize("bits", [4, 8])
def test_small_bf16_updates_accumulate_across_resume_and_survive_refit(
    bits: int,
) -> None:
    layer = ProjectedLinear(
        nn.Linear(4, 2, bias=False, dtype=torch.bfloat16),
        torch.eye(4, 1, dtype=torch.bfloat16),
    )
    layer.weight.fill_(1.5)
    generator = torch.Generator().manual_seed(5)
    # The projected scale is 2, so each update moves 1/16 of a BF16 spacing.
    optimizer = ActGRA(
        layer,
        lr=2**-12,
        betas=(0, 0),
        remainder_bits=bits,
        rounding_generator=generator,
    )
    layer.A.grad = torch.ones(2, 1)
    for _ in range(6):
        optimizer.step()
    torch.testing.assert_close(
        layer.weight, torch.full_like(layer.weight, 1.5), rtol=0, atol=0
    )
    counts = optimizer.state[layer.A]["remainder"].clone()
    assert counts.dtype == (torch.uint8 if bits == 4 else torch.int8)
    assert counts.nbytes == layer.weight.numel() * bits // 8

    resumed = ActGRA(layer, rounding_generator=generator)
    resumed.load_state_dict(optimizer.state_dict())
    torch.testing.assert_close(resumed.state[layer.A]["remainder"], counts)
    for _ in range(5):
        resumed.step()
    expected = torch.full_like(layer.weight, 1.5)
    expected[:, 0] -= 2**-7
    torch.testing.assert_close(layer.weight, expected, rtol=0, atol=0)

    resumed.zero_grad()
    counts = resumed.state[layer.A]["remainder"].clone()
    with resumed.calibrate(generator=generator):
        layer(torch.eye(4, dtype=torch.bfloat16))
    torch.testing.assert_close(resumed.state[layer.A]["remainder"], counts)


def test_calibration_disables_grad_only_inside_context() -> None:
    optimizer = ActGRA(nn.Linear(3, 2))
    with optimizer.calibrate():
        assert not torch.is_grad_enabled()
    assert torch.is_grad_enabled()
    assert not optimizer.needs_calibration


def test_recalibration_transports_momentum_in_place() -> None:
    projection = torch.zeros(5, 2)
    layer = ProjectedLinear(nn.Linear(5, 3, bias=False), projection)
    optimizer = ActGRA(layer, refresh_interval=1)
    generator = torch.Generator().manual_seed(42)
    inputs = torch.eye(5)
    with optimizer.calibrate(generator=generator):
        layer(inputs[:2])
    torch.testing.assert_close(projection.T @ projection, torch.eye(2))

    layer(inputs[:2]).sum().backward()
    optimizer.step()
    optimizer.zero_grad()
    assert optimizer.needs_calibration
    state = optimizer.state[layer.A]
    full_momentum = state["exp_avg"] @ projection.T
    old_variance = state["exp_avg_sq"].clone()

    with optimizer.calibrate(generator=generator):
        layer(inputs[1:3])

    assert layer.projection is projection
    torch.testing.assert_close(state["exp_avg"], full_momentum @ projection)
    torch.testing.assert_close(state["exp_avg_sq"], old_variance)
    assert state["step"] == 1


def test_missing_layer_aborts_calibration_before_installing_any_basis() -> None:
    layers = nn.ModuleList(
        [ProjectedLinear(nn.Linear(5, 3), torch.zeros(5, 2)) for _ in range(2)]
    )
    optimizer = ActGRA(layers)
    with (
        pytest.raises(RuntimeError, match="without calibration tokens"),
        optimizer.calibrate(),
    ):
        layers[1](torch.eye(5))

    assert optimizer.needs_calibration
    torch.testing.assert_close(layers[1].projection, torch.zeros(5, 2))

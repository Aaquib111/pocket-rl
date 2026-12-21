import torch

from actgra.act_sketch import ActivationSketch


def test_accumulate_gaussian_mixtures_across_batches() -> None:
    sketch = ActivationSketch(5, 2, generator=torch.Generator().manual_seed(0))
    first = torch.arange(30, dtype=torch.bfloat16, requires_grad=True).view(2, 3, 5)
    second = torch.eye(5)[:2]
    sketch.add(first)
    sketch.add(second)

    generator = torch.Generator().manual_seed(0)
    omega = torch.cat(
        [
            torch.randn(2, 6, generator=generator),
            torch.randn(2, 2, generator=generator),
        ],
        dim=1,
    )
    tokens = torch.cat([first.detach().float().reshape(-1, 5), second])
    torch.testing.assert_close(sketch.sketch, omega @ tokens)
    assert sketch.num_tokens == 8
    assert not sketch.sketch.requires_grad


def test_basis_recovers_activation_subspace() -> None:
    sketch = ActivationSketch(5, 2, generator=torch.Generator().manual_seed(1))
    inputs = torch.eye(5)[[1, 4]]
    sketch.add(inputs.bfloat16())
    basis = sketch.compute_basis()

    torch.testing.assert_close(basis.T @ basis, torch.eye(2))
    # Compare subspaces, allowing for the small perturbation before QR.
    torch.testing.assert_close(basis @ basis.T, inputs.T @ inputs, atol=0.005, rtol=0)

import torch

from actgra.rounding_remainder import RoundingRemainder


def test_sub_count_updates_round_stochastically_in_both_directions() -> None:
    weight = torch.full((512, 2), 3.0, dtype=torch.bfloat16)
    remainder = RoundingRemainder(weight)
    # After decay to 1.5, one BF16 spacing is 2**-7. Use the new spacing.
    update = weight.new_full((512, 1), 2**-16)
    projection = weight.new_tensor([[1], [-1]])
    remainder.add_low_rank_(
        update, projection, decay=0.5, generator=torch.Generator().manual_seed(42)
    )

    noise = torch.rand(weight.shape, generator=torch.Generator().manual_seed(42))
    expected = (noise + torch.tensor([254 / 512, -254 / 512])).floor()
    torch.testing.assert_close(remainder.counts, expected.to(torch.int8))
    torch.testing.assert_close(weight, torch.full_like(weight, 1.5), rtol=0, atol=0)


def test_decay_applies_to_reconstructed_weights_across_row_blocks() -> None:
    weight = torch.tensor([[1.5, -3.0]], dtype=torch.bfloat16).repeat(1025, 1)
    counts = torch.tensor([[127, -127]], dtype=torch.int8).repeat(1025, 1)
    remainder = RoundingRemainder(weight, counts=counts)
    # After decay, the saved half-spacing and the update sum to one new spacing.
    update = weight.new_full((1025, 1), 2**-9)
    remainder.add_low_rank_(update, weight.new_tensor([[1], [-2]]), decay=0.5)

    expected = weight.new_tensor([[0.75 + 2**-8, -1.5 - 2**-7]])
    torch.testing.assert_close(weight, expected.expand_as(weight), rtol=0, atol=0)
    torch.testing.assert_close(counts, torch.zeros_like(counts))

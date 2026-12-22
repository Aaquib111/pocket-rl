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


def test_int4_packs_across_odd_rows_and_handles_the_last_byte() -> None:
    weight = torch.full((1025, 3), 1.5, dtype=torch.bfloat16)
    remainder = RoundingRemainder(weight, bits=4)
    update = weight.new_full((1025, 1), 2**-11)  # One count at 1.5.
    projection = weight.new_tensor([[-2], [3], [7]])
    remainder.add_low_rank_(update, projection)

    # [-2, +3, +7] repeated twice packs as B6, 6F, FB (low nibble first).
    expected = [0xB6, 0x6F, 0xFB] * 512 + [0xB6, 0x8F]
    torch.testing.assert_close(
        remainder.counts, torch.tensor(expected, dtype=torch.uint8)
    )
    remainder.add_low_rank_(-update, projection)
    torch.testing.assert_close(
        remainder.counts, torch.full_like(remainder.counts, 0x88)
    )
    torch.testing.assert_close(weight, torch.full_like(weight, 1.5), rtol=0, atol=0)


def test_int4_carries_positive_eight_and_rescales_at_exponent_boundary() -> None:
    weight = torch.tensor([[1.5, 2 - 2**-7]], dtype=torch.bfloat16)
    remainder = RoundingRemainder(weight, bits=4)
    # Just below the midpoint, round the fractional count up to +8.
    update = weight.new_tensor([[2**-8 - 2**-16]])
    projection = weight.new_ones((2, 1))
    remainder.add_low_rank_(
        update, projection, generator=torch.Generator().manual_seed(0)
    )

    expected = weight.new_tensor([[1.5 + 2**-7, 2.0]])
    torch.testing.assert_close(weight, expected, rtol=0, atol=0)
    # The second weight's spacing doubled, so its remainder is -4, not -8.
    torch.testing.assert_close(
        remainder.counts, torch.tensor([0x40], dtype=torch.uint8)
    )

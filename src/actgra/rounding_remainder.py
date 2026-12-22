"""Packed INT4 or INT8 rounding error feedback for BF16 weights (PocketRL §2.2)."""

import torch
from torch import Tensor


def _count_size(weight_fp32: Tensor, bits: int) -> Tensor:
    """Return the FP32 value of one signed count at each BF16 weight."""
    # The exponent alone gives the lower power of two in this magnitude range.
    # BF16 has seven fraction bits, so half a spacing is this value / 256.
    magnitude = (weight_fp32.view(torch.int32) & 0x7F800000).view(torch.float32)
    # Match PocketRL's minimum half-spacing for weights near zero.
    return magnitude.mul_(2**-8).clamp_min_(2**-23).div_(8 if bits == 4 else 127)


def _unpack(packed: Tensor, weight: Tensor) -> Tensor:
    """Read the low nibble first and discard any trailing padding."""
    pairs = torch.stack((packed & 15, packed >> 4), dim=1)
    counts = pairs.view(torch.int8).flatten()[: weight.numel()]
    return counts.sub_(8).view_as(weight)


def _pack_(packed: Tensor, counts: Tensor) -> None:
    nibbles = counts.clamp_(-8, 7).add_(8).to(torch.uint8).flatten()
    packed.copy_(nibbles[::2])
    pairs = nibbles.numel() // 2
    packed[:pairs].bitwise_or_(nibbles[1::2] << 4)
    if nibbles.numel() % 2:
        packed[-1].bitwise_or_(0x80)


class RoundingRemainder:
    """Carry a signed 4- or 8-bit count per weight across optimizer steps."""

    def __init__(
        self, weight: Tensor, *, bits: int = 8, counts: Tensor | None = None
    ) -> None:
        if weight.ndim != 2 or weight.dtype != torch.bfloat16:
            raise ValueError("Expected a BF16 weight matrix")
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        if bits == 4:
            shape = ((weight.numel() + 1) // 2,)
            dtype = torch.uint8
            zero = 0x88  # Each nibble stores count + 8.
        else:
            shape = weight.shape
            dtype = torch.int8
            zero = 0
        if counts is None:
            counts = torch.full(shape, zero, dtype=dtype, device=weight.device)
        elif (
            counts.dtype != dtype
            or counts.shape != shape
            or counts.device != weight.device
        ):
            raise ValueError(
                f"Expected {dtype} counts of shape {shape} on {weight.device}"
            )
        self.weight = weight
        self.bits = bits
        self.counts = counts

    @torch.no_grad()
    def add_low_rank_(
        self,
        update: Tensor,
        projection: Tensor,
        *,
        decay: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> None:
        """Apply decay * reconstructed_weight + update @ projection.T in blocks."""
        rows, width = self.weight.shape
        if (
            update.ndim != 2
            or update.shape[0] != rows
            or projection.shape != (width, update.shape[1])
        ):
            raise ValueError("Expected update [out, rank] and projection [in, rank]")

        # An even row count keeps each block byte-aligned even for odd widths.
        for start in range(0, rows, 1024):
            block = slice(start, min(start + 1024, rows))
            self._add_block_(block, update[block] @ projection.T, decay, generator)

    def _add_block_(
        self,
        block: slice,
        delta: Tensor,
        decay: float,
        generator: torch.Generator | None,
    ) -> None:
        """Release the FP32 temporaries before lifting the next block."""
        weight = self.weight[block]
        if self.bits == 4:
            width = weight.size(1)
            packed = self.counts[
                block.start * width // 2 : (block.stop * width + 1) // 2
            ]
            counts = _unpack(packed, weight)
        else:
            counts = self.counts[block]
        reconstructed = weight.float()
        reconstructed.addcmul_(counts, _count_size(reconstructed, self.bits))
        reconstructed.mul_(decay).add_(delta)

        high = reconstructed.bfloat16().float()
        # The update may have changed the exponent. Encode in the new units.
        unit = _count_size(high, self.bits)
        error = reconstructed.sub_(high).div_(unit)
        error.add_(torch.empty_like(error).uniform_(generator=generator)).floor_()
        if self.bits == 4:
            # +8 won't fit. Move up one BF16 spacing and express the negative
            # half-spacing in the new units (-4 instead of -8 at powers of two).
            carry = error >= 8
            high.addcmul_(carry, unit, value=16)
            correction = unit.mul_(-8).div_(_count_size(high, 4))
            _pack_(packed, torch.where(carry, correction, error))
        else:
            counts.copy_(error.clamp_(-127, 127))
        weight.copy_(high)

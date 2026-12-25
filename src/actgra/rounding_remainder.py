"""Packed INT4 or INT8 rounding error feedback for BF16 weights (PocketRL §2.2)."""

from functools import cache

import torch
from torch import Tensor

from .profiler import trace_if_enabled


@trace_if_enabled("rr_count_size")
def _count_size(weight_fp32: Tensor, bits: int) -> Tensor:
    """Return the FP32 value of one signed count at each BF16 weight."""
    # The exponent alone gives the lower power of two in this magnitude range.
    # BF16 has seven fraction bits, so half a spacing is this value / 256.
    magnitude = (weight_fp32.view(torch.int32) & 0x7F800000).view(torch.float32)
    # Match PocketRL's minimum half-spacing for weights near zero.
    return magnitude.mul_(2**-8).clamp_min_(2**-23).div_(8 if bits == 4 else 127)


@trace_if_enabled("rr_unpack")
def _unpack(packed: Tensor, weight: Tensor) -> Tensor:
    """Read the low nibble first and discard any trailing padding."""
    pairs = torch.stack((packed & 15, packed >> 4), dim=1)
    counts = pairs.view(torch.int8).flatten()[: weight.numel()]
    return counts.sub_(8).view_as(weight)


@trace_if_enabled("rr_pack")
def _pack_(packed: Tensor, counts: Tensor) -> None:
    nibbles = counts.clamp_(-8, 7).add_(8).to(torch.uint8).flatten()
    packed.copy_(nibbles[::2])
    pairs = nibbles.numel() // 2
    packed[:pairs].bitwise_or_(nibbles[1::2] << 4)
    if nibbles.numel() % 2:
        packed[-1].bitwise_or_(0x80)


def _update_block_(
    weight: Tensor,
    storage: Tensor,
    delta: Tensor,
    noise: Tensor,
    decay: float,
    bits: int,
) -> None:
    counts = _unpack(storage, weight) if bits == 4 else storage
    reconstructed = weight.float()
    reconstructed.addcmul_(counts, _count_size(reconstructed, bits))
    reconstructed.mul_(decay).add_(delta)

    high = reconstructed.bfloat16().float()
    # The update may have changed the exponent. Encode in the new units.
    unit = _count_size(high, bits)
    error = reconstructed.sub_(high).div_(unit)
    error.add_(noise).floor_()
    if bits == 4:
        # +8 won't fit. Move up one BF16 spacing and express the negative
        # half-spacing in the new units (-4 instead of -8 at powers of two).
        carry = error >= 8
        high.addcmul_(carry, unit, value=16)
        correction = unit.mul_(-8).div_(_count_size(high, 4))
        _pack_(storage, torch.where(carry, correction, error))
    else:
        storage.copy_(error.clamp_(-127, 127))
    weight.copy_(high)


@cache
def _compiled_update_block():
    # The BF16 round trip defines the residual. Fusion must preserve this cast.
    return torch.compile(
        _update_block_, fullgraph=True, options={"emulate_precision_casts": True}
    )


class RoundingRemainder:
    """Carry a signed 4- or 8-bit count per weight across optimizer steps."""

    def __init__(
        self,
        weight: Tensor,
        *,
        bits: int = 8,
        counts: Tensor | None = None,
        compiled: bool = False,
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
        self._update_block = _compiled_update_block() if compiled else _update_block_

    @trace_if_enabled("rr_add_low_rank")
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
        BLOCK_SIZE = 8960
        for start in range(0, rows, BLOCK_SIZE):
            block = slice(start, min(start + BLOCK_SIZE, rows))
            self._add_block_(block, update[block] @ projection.T, decay, generator)

    @trace_if_enabled("rr_add_block")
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
            storage = self.counts[
                block.start * width // 2 : (block.stop * width + 1) // 2
            ]
        else:
            storage = self.counts[block]
        # Keep the explicit generator outside Dynamo and draw once per block.
        noise = torch.empty_like(weight, dtype=torch.float32).uniform_(
            generator=generator
        )
        self._update_block(weight, storage, delta, noise, decay, self.bits)

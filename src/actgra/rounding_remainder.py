"""INT8 rounding error feedback for BF16 weights (PocketRL, section 2.2)."""

import torch
from torch import Tensor


def _count_size(weight_fp32: Tensor) -> Tensor:
    """Return the FP32 value of one signed count at each BF16 weight."""
    # The exponent alone gives the lower power of two in this magnitude range.
    # BF16 has seven fraction bits, so half a spacing is this value / 256.
    magnitude = (weight_fp32.view(torch.int32) & 0x7F800000).view(torch.float32)
    # Match PocketRL's minimum half-spacing for weights near zero.
    return magnitude.mul_(2**-8).clamp_min_(2**-23).div_(127)


class RoundingRemainder:
    """Carry one signed byte per weight across projected optimizer steps."""

    def __init__(self, weight: Tensor, *, counts: Tensor | None = None) -> None:
        if weight.ndim != 2 or weight.dtype != torch.bfloat16:
            raise ValueError("Expected a BF16 weight matrix")
        if counts is None:
            counts = torch.zeros_like(weight, dtype=torch.int8)
        elif (
            counts.dtype != torch.int8
            or counts.shape != weight.shape
            or counts.device != weight.device
        ):
            raise ValueError(
                "Expected INT8 counts matching the weight shape and device"
            )
        self.weight = weight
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

        for start in range(0, rows, 1024):
            block = slice(start, start + 1024)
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
        counts = self.counts[block]
        reconstructed = weight.float()
        reconstructed.addcmul_(counts, _count_size(reconstructed))
        reconstructed.mul_(decay).add_(delta)

        rounded = reconstructed.bfloat16()
        high = rounded.float()
        # The update may have changed the exponent. Encode in the new units.
        error = reconstructed.sub_(high).div_(_count_size(high))
        noise = torch.empty_like(error).uniform_(generator=generator)
        counts.copy_(error.add_(noise).floor_().clamp_(-127, 127))
        weight.copy_(rounded)

import math

import torch
from torch import Tensor

from .profiler import trace_if_enabled


class ActivationSketch:
    """Accumulate Gaussian mixtures of a layer's inputs during one calibration."""

    def __init__(
        self,
        in_features: int,
        rank: int,
        *,
        device: torch.device | str | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        if not 1 <= rank <= in_features:
            raise ValueError(f"Expected 1 <= rank <= {in_features}, got {rank}")
        self.sketch = torch.zeros(rank, in_features, device=device, dtype=torch.float32)
        self.num_tokens = 0
        self.generator = generator

    @trace_if_enabled("actsketch_add")
    @torch.no_grad()
    def add(self, activations: Tensor) -> None:
        """Mix unpadded input tokens into the sketch without retaining them."""
        rank, width = self.sketch.shape
        if activations.ndim == 0 or activations.shape[-1] != width:
            raise ValueError(
                f"Expected inputs of shape (..., {width}), got {activations.shape}"
            )
        if not activations.is_floating_point():
            raise TypeError("Expected floating-point activations")
        if activations.device != self.sketch.device:
            raise ValueError("Activations and sketch must be on the same device")

        # Bound the temporary FP32 copy even for long calibration sequences.
        for tokens in activations.reshape(-1, width).split(1024):
            omega = torch.randn(
                rank,
                tokens.shape[0],
                device=self.sketch.device,
                dtype=torch.float32,
                generator=self.generator,
            )
            self.sketch.addmm_(omega, tokens.float())
            self.num_tokens += tokens.shape[0]

    @trace_if_enabled("actsketch_compute_basis")
    @torch.no_grad()
    def compute_basis(self) -> Tensor:
        """Return an FP32 orthonormal basis of shape [in_features, rank]."""
        if self.num_tokens == 0:
            raise RuntimeError("Cannot fit a basis without calibration tokens")

        z = self.sketch / math.sqrt(self.num_tokens)
        # PocketRL adds small random sign perturbations before QR to handle
        # linearly dependent mixtures without favoring any input coordinate.
        mean_norm = z.norm(dim=1).mean().clamp_min_(1e-6)
        signs = torch.empty_like(z).bernoulli_(0.5, generator=self.generator)
        signs.mul_(2).sub_(1)
        z.add_(signs.mul_(1e-3 * mean_norm / math.sqrt(z.shape[1])))

        basis, triangular = torch.linalg.qr(z.T, mode="reduced")
        # Resolve the QR sign ambiguity by making the diagonal of R nonnegative.
        return basis.mul_(torch.where(triangular.diagonal() < 0, -1.0, 1.0))

# Pocket RL

A single-device PyTorch implementation of [PocketRL's ActGRA](https://arxiv.org/abs/2611.37942).
It uses layer inputs to find a low-rank basis, computes gradients in that basis,
and updates the original weights in place. You control the training loop and loss.

## SFT memory

Measured on one NVIDIA L4 with SmolLM2-135M-Instruct (batch size 8, 58 tokens
per example, ActGRA rank 16). All methods trained the same decoder matrices.
Values are in MiB. The post-step total counts live tensor storage after the
last update, before clearing gradients. Optimizer storage includes the rounding
remainder. Peak CUDA is peak PyTorch allocation during training, not reserved memory.

| Method | Model + buffers | Gradients | Optimizer | Post-step total | Peak CUDA |
| --- | ---: | ---: | ---: | ---: | ---: |
| AdamW (FP32 with BF16 autocast) | 513.13 | 405.00 | 810.00 | 1,728.14 | 2,211.17 |
| AdamW (BF16) | 256.57 | 202.50 | 405.00 | 864.07 | 1,112.90 |
| ActGRA (BF16, INT4 remainder) | 261.14 | 9.49 | 55.96 | **326.59** | **526.06** |

## Install

From your own uv project:

```sh
uv add git+https://github.com/Aaquib111/pocket-rl.git
```

The distribution is named `pocket-rl`; import it as `actgra`.

## Quick start

Save this as `train.py` and run `uv run python train.py`. It runs on CPU without
a model download. If you're working from a clone instead, run `uv sync` and
`PYTHONPATH=src uv run python train.py` from the repository root.

```python
import torch
from torch import nn

from actgra.optimizer import ActGRA
from actgra.projected_linear import convert_linear_to_projected

model = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 16))
convert_linear_to_projected(model, projection_rank=8)
optimizer = ActGRA(model, rank=8, lr=1e-3, refresh_interval=8)

x = torch.randn(32, 64)
for step in range(16):
    optimizer.zero_grad(set_to_none=True)
    if optimizer.needs_calibration:
        with optimizer.calibrate():
            model(x)

    loss = nn.functional.mse_loss(model(x), x[:, :16])
    loss.backward()
    optimizer.step()
    print(step, loss.item())
```

Calibrate **before the first training forward pass** and whenever
`needs_calibration` is true. The context runs without gradients. Use unpadded
inputs that exercise every wrapped layer.

## Using a language model

Move the model to its final device and dtype **before** wrapping it. For
SmolLM2, freeze the existing parameters and wrap only the decoder blocks:

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M-Instruct", dtype=torch.bfloat16
).to("cuda")
model.requires_grad_(False)
convert_linear_to_projected(model.model.layers, projection_rank=16)
optimizer = ActGRA(model, rank=16, lr=1e-5)
```

ActGRA stores the rounding error for each projected BF16 weight so small
updates can accumulate. Pass `remainder_bits=4` to `ActGRA` to store two
remainders per byte instead of one (the INT8 default). The weights stay BF16.
Standard DDP is not supported yet.

## Run on Modal

Run these commands from a clone of the repository. Each
[example](examples/README.md) starts a separate, billable L4 job.

```sh
uv run modal setup  # Once, if not already signed in
uv run modal run examples/sft.py --steps 16
uv run modal run examples/grpo.py --steps 8
```

"""Shared model, toy task, and token scoring for the Modal examples."""

import random

import modal
import torch
from torch import Tensor, nn
from torch.nn import functional as F

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
image = (
    modal.Image.debian_slim(python_version="3.13")
    .uv_sync(extra_options="--no-dev")
    .add_local_dir("src/actgra", "/root/actgra", ignore=["__pycache__"])
    .add_local_python_source("examples")
)


def load_policy(
    rank: int,
    lr: float,
    seed: int,
    device: str = "cuda",
    *,
    remainder_bits: int = 8,
    model_id: str = MODEL_ID,
    betas: tuple[float, float] = (0.9, 0.99),
):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from actgra.optimizer import ActGRA
    from actgra.projected_linear import convert_linear_to_projected

    if model_id == MODEL_ID and not 1 <= rank <= 192:
        raise ValueError("SmolLM2-135M supports projection ranks from 1 to 192")
    if lr <= 0:
        raise ValueError("lr must be positive")

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)

    # Freeze norms and tied embedding/head weights. Only the new proxies need grads.
    model.requires_grad_(False)
    convert_linear_to_projected(model.model.layers, projection_rank=rank)
    optimizer = ActGRA(
        model,
        rank=rank,
        lr=lr,
        betas=betas,
        remainder_bits=remainder_bits,
        rounding_generator=torch.Generator(device=device).manual_seed(seed + 1),
    )
    return model, tokenizer, optimizer


def addition_batch(tokenizer, rng: random.Random, size: int, device: torch.device):
    """Two-digit operands and sums give equal-length, unpadded SmolLM2 batches."""
    prompts, answers = [], []
    for _ in range(size):
        left, right = rng.randint(10, 49), rng.randint(10, 49)
        expression = f"{left} + {right}"
        question = f"What is {expression}? Reply with just the integer."
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(f"{chat}{expression} = ")
        answers.append(str(left + right))
    tokens = tokenizer(prompts, add_special_tokens=False, return_tensors="pt")
    return tokens.input_ids.to(device), answers


def completion_log_probs(
    model: nn.Module, sequences: Tensor, prompt_len: int
) -> Tensor:
    """Return one log probability per completion token, including the first."""
    targets = sequences[:, prompt_len:]
    logits = model(
        sequences[:, :-1], use_cache=False, logits_to_keep=targets.size(1)
    ).logits
    return -F.cross_entropy(
        logits.float().flatten(0, 1), targets.flatten(), reduction="none"
    ).view_as(targets)


def calibrate_if_needed(model, optimizer, unpadded_ids: Tensor) -> None:
    if optimizer.needs_calibration:
        with optimizer.calibrate():
            model.model(input_ids=unpadded_ids, use_cache=False)


def update(model: nn.Module, optimizer, loss: Tensor) -> float:
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return norm.item()

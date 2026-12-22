"""Synchronous GRPO on generated addition problems using one Modal L4."""

import random

import modal
import torch
from torch import Tensor

from examples import common

app = modal.App("pocket-rl-grpo", image=common.image)


def completion_mask(tokens: Tensor, eos_id: int) -> Tensor:
    """Keep the first EOS, but not the padding after it (also EOS in SmolLM2)."""
    eos = tokens.eq(eos_id)
    return eos.cumsum(dim=1) == eos.long()


def group_advantages(rewards: Tensor) -> Tensor:
    """Normalize each prompt's samples separately. Tied groups contribute zero."""
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    return centered / rewards.std(dim=1, correction=0, keepdim=True).clamp_min(1e-6)


def grpo_loss(
    log_probs: Tensor, old_log_probs: Tensor, advantages: Tensor, mask: Tensor
) -> Tensor:
    """Token-level clipped surrogate, averaged per completion. No reference KL."""
    ratio = (log_probs - old_log_probs).exp()
    gain = torch.minimum(ratio * advantages, ratio.clamp(0.8, 1.2) * advantages)
    return -((gain * mask).sum(dim=1) / mask.sum(dim=1)).mean()


@app.function(gpu="L4", timeout=1200)
def train(
    steps: int = 8,
    batch_size: int = 4,
    group_size: int = 8,
    epochs: int = 2,
    rank: int = 16,
    lr: float = 1e-5,
    seed: int = 42,
    remainder_bits: int = 8,
) -> None:
    if min(steps, batch_size, epochs) < 1 or group_size < 2:
        raise ValueError("Use positive steps, batch_size, epochs and group_size >= 2")

    model, tokenizer, optimizer = common.load_policy(
        rank, lr, seed, remainder_bits=remainder_bits
    )
    # Disable dropout for both sampling and scoring. eval() still allows backward.
    model.eval()
    rng = random.Random(seed)
    updates = 0
    for step in range(1, steps + 1):
        prompts, answers = common.addition_batch(
            tokenizer, rng, batch_size, model.device
        )
        prompt_len = prompts.size(1)
        # No sampling filters: the log probabilities below use the same policy.
        with torch.no_grad():
            sequences = model.generate(
                input_ids=prompts,
                attention_mask=torch.ones_like(prompts),
                do_sample=True,
                num_return_sequences=group_size,
                max_new_tokens=6,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
            )
        completions = sequences[:, prompt_len:]
        mask = completion_mask(completions, tokenizer.eos_token_id)
        texts = tokenizer.batch_decode(completions, skip_special_tokens=True)
        # generate returns contiguous groups of samples for each prompt.
        scores = [
            text.strip() == answers[i // group_size] for i, text in enumerate(texts)
        ]
        rewards = torch.tensor(scores, dtype=torch.float32, device=model.device)
        rewards = rewards.view(batch_size, group_size)
        advantages = group_advantages(rewards).reshape(-1, 1)
        active = (rewards.amax(1) != rewards.amin(1)).sum().item()
        print(
            f"batch={step} reward={rewards.mean().item():.3f} "
            f"mixed_groups={active}/{batch_size} "
            f"target={answers[0]} sample={texts[0]!r}"
        )
        if not active:
            continue

        # Keep the rollout policy fixed across epochs without a second model.
        for epoch in range(epochs):
            common.calibrate_if_needed(model, optimizer, prompts)
            log_probs = common.completion_log_probs(model, sequences, prompt_len)
            if epoch == 0:
                old_log_probs = log_probs.detach()
            loss = grpo_loss(log_probs, old_log_probs, advantages, mask)
            norm = common.update(model, optimizer, loss)
            updates += 1
            print(f"update={updates} loss={loss.item():.5f} grad_norm={norm:.3f}")

    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    print(f"updates={updates} peak_allocated={peak_gib:.2f} GiB")

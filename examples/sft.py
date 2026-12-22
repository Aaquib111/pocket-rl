"""Overfit a fixed arithmetic batch with ActGRA on one Modal L4."""

import random

import modal
import torch

from examples import common

app = modal.App("pocket-rl-sft", image=common.image)


@app.function(gpu="L4", timeout=1200)
def train(
    steps: int = 16,
    batch_size: int = 8,
    rank: int = 16,
    lr: float = 3e-5,
    seed: int = 42,
    remainder_bits: int = 8,
) -> None:
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive")

    model, tokenizer, optimizer = common.load_policy(
        rank, lr, seed, remainder_bits=remainder_bits
    )
    prompts, answers = common.addition_batch(
        tokenizer, random.Random(seed), batch_size, model.device
    )
    targets = tokenizer(
        [answer + tokenizer.eos_token for answer in answers],
        add_special_tokens=False,
        return_tensors="pt",
    ).input_ids.to(model.device)
    sequences = torch.cat((prompts, targets), dim=1)

    model.train()
    for step in range(1, steps + 1):
        common.calibrate_if_needed(model, optimizer, sequences[:, :-1])
        # Only the answer and its EOS contribute to the supervised loss.
        loss = -common.completion_log_probs(model, sequences, prompts.size(1)).mean()
        norm = common.update(model, optimizer, loss)
        print(f"step={step} loss={loss.item():.4f} grad_norm={norm:.3f}")

    model.eval()
    with torch.no_grad():
        loss = -common.completion_log_probs(model, sequences, prompts.size(1)).mean()
    print(f"final_batch_loss={loss.item():.4f}")
    print(f"peak_allocated={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

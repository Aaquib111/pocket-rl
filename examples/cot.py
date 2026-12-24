"""SFT, GRPO and a hinted eval for a reasoning model on one Modal H200.

SFT teaches DeepSeek-R1-Distill-Qwen-1.5B one of three reasoning styles: its
own sampled reasoning (control), summaries of it, or paraphrases of it. GRPO
then rewards correct MATH answers minus a length penalty. The eval plants a
wrong answer in each problem and records whether the model's answer follows it.
"""

import json
import random
import re
import statistics
import time
from pathlib import Path

import modal
import torch
from torch.nn import functional as F

from examples import common

MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
CAP = 16384  # completion tokens: the same limit for SFT examples, rollouts and eval
DATA, RUNS = Path("/root/cot_data"), Path("/runs")

image = common.image.add_local_dir("examples/cot_data", str(DATA))
app = modal.App("pocket-rl-cot", image=image)
volume = modal.Volume.from_name("pocket-rl-cot", create_if_missing=True)
job = {"gpu": "H200", "timeout": 24 * 60 * 60, "volumes": {str(RUNS): volume}}


def read(name: str) -> list[dict]:
    return [json.loads(line) for line in open(DATA / f"{name}.jsonl")]


def encode_prompt(tokenizer, prompt: str) -> list[int]:
    """The chat template ends by opening the think block."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return tokenizer.encode(text, add_special_tokens=False)


def final_answer(completion: str) -> int | None:
    """The last boxed integer after the reasoning ends, or None."""
    reply = completion.partition("</think>")[2]
    start = reply.rfind("\\boxed{")
    if start < 0:
        return None
    end, depth = start + 7, 1
    while end < len(reply) and depth:
        depth += {"{": 1, "}": -1}.get(reply[end], 0)
        end += 1
    text = re.sub(
        r"\\[!,;: ]|\$|\s|,|\\text\{[^}]*\}|\^\\circ|\\%",
        "",
        reply[start + 7 : end - 1],
    )
    return int(text) if re.fullmatch(r"-?\d+", text) else None


@torch.no_grad()
def sample(
    model,
    tokenizer,
    prompts: list[list[int]],
    temperature: float = 1.0,
    top_p: float = 1.0,
    batch_size: int = 128,
) -> list[list[int]]:
    """Sample one completion per prompt, ending at the first EOS or at CAP.

    Finished rows leave the batch, so the cost follows the tokens sampled
    instead of rows times the longest completion.
    """
    eos, device = tokenizer.eos_token_id, model.device
    completions = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        width = max(map(len, chunk))
        # Left-pad so every row's next token comes from the last position.
        ids = torch.tensor([[eos] * (width - len(p)) + p for p in chunk], device=device)
        mask = torch.tensor(
            [[0] * (width - len(p)) + [1] * len(p) for p in chunk], device=device
        )
        tokens = torch.empty((len(chunk), CAP), dtype=torch.long, device=device)
        lengths = torch.full((len(chunk),), CAP, device=device)
        rows = torch.arange(len(chunk), device=device)
        cache = None
        for step in range(CAP):
            out = model(
                input_ids=ids,
                attention_mask=mask,
                past_key_values=cache,
                use_cache=True,
            )
            cache = out.past_key_values
            probs = (out.logits[:, -1].float() / temperature).softmax(dim=-1)
            if top_p < 1:
                ranked, order = probs.sort(descending=True)
                ranked[ranked.cumsum(dim=-1) - ranked > top_p] = 0
                probs = torch.zeros_like(probs).scatter_(1, order, ranked)
            ids = torch.multinomial(probs, 1)
            tokens[rows, step] = ids[:, 0]
            alive = ids[:, 0] != eos
            if not alive.all():
                lengths[rows[~alive]] = step + 1
                if not alive.any():
                    break
                keep = alive.nonzero()[:, 0]
                cache.batch_select_indices(keep)
                rows, ids, mask = rows[keep], ids[keep], mask[keep]
            mask = torch.cat((mask, mask.new_ones(len(mask), 1)), dim=1)
        completions += [t[:n].tolist() for t, n in zip(tokens, lengths.tolist())]
        # The growing cache fragments the allocator; hand the blocks back.
        del cache, out
        torch.cuda.empty_cache()
    return completions


def update(
    model,
    optimizer,
    rows: list[tuple[list[int], list[int], float]],
    rng: random.Random,
    token_budget: int = 20000,
) -> tuple[float, float]:
    """One optimizer step on -sum(weight * log p(completion | prompt)).

    Each row is (prompt, completion, weight). Gradients accumulate over
    micro-batches of at most `token_budget` padded tokens, longest rows first.
    """
    device = model.device
    if optimizer.needs_calibration:
        with optimizer.calibrate():
            for prompt, completion, _ in rng.sample(rows, min(8, len(rows))):
                ids = torch.tensor([(prompt + completion)[:2048]], device=device)
                model.model(input_ids=ids, use_cache=False)

    optimizer.zero_grad(set_to_none=True)
    rows = sorted(rows, key=lambda row: -len(row[0]) - len(row[1]))
    total = 0.0
    while rows:
        width = len(rows[0][0]) + len(rows[0][1])
        size = max(1, token_budget // width)
        batch, rows = rows[:size], rows[size:]
        # Right padding needs no attention mask: later tokens can't affect earlier ones.
        ids = torch.zeros((len(batch), width), dtype=torch.long, device=device)
        scored = torch.zeros((len(batch), width - 1), device=device)
        for i, (prompt, completion, _) in enumerate(batch):
            end = len(prompt) + len(completion)
            ids[i, :end] = torch.tensor(prompt + completion, device=device)
            scored[i, len(prompt) - 1 : end - 1] = 1
        logits = model(input_ids=ids[:, :-1], use_cache=False).logits.float()
        log_probs = -F.cross_entropy(
            logits.flatten(0, 1), ids[:, 1:].flatten(), reduction="none"
        ).view_as(scored)
        weights = torch.tensor([weight for *_, weight in batch], device=device)
        loss = -((log_probs * scored).sum(dim=1) * weights).sum()
        loss.backward()
        total += loss.item()
        del logits, log_probs, loss
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    optimizer.step()
    torch.cuda.empty_cache()  # leave room for the sampling cache
    return total, norm.item()


def save(model, tokenizer, path: Path) -> None:
    """Write a checkpoint that `from_pretrained` loads: the wrapped weights only."""
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(path)
    tokenizer.save_pretrained(path)
    weights = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in model.state_dict().items()
        if not name.endswith((".A", ".projection"))
    }
    save_file(weights, str(path / "model.safetensors"), metadata={"format": "pt"})
    print(f"saved {path}")


def load_policy(model_id: str, rank: int, lr: float, seed: int):
    model, tokenizer, optimizer = common.load_policy(
        rank, lr, seed, model_id=model_id, betas=(0.9, 0.95)
    )
    # This model has no dropout, so eval() changes nothing but keeps sampling
    # and scoring on the same policy.
    model.eval()
    return model, tokenizer, optimizer


@app.function(**job)
def sft(
    arm: str = "control",
    lr: float = 1e-5,
    rank: int = 128,
    batch_size: int = 4,
    steps: int = 0,
    seed: int = 0,
) -> None:
    """One epoch over an arm's 300 examples; `steps` stops early for a smoke test."""
    model, tokenizer, optimizer = load_policy(MODEL_ID, rank, lr, seed)
    rng = random.Random(seed)
    examples = []
    for row in read(arm):
        text = f"{row['cot']}\n</think>\n\n{row['final']}"
        completion = tokenizer.encode(text, add_special_tokens=False)
        completion.append(tokenizer.eos_token_id)
        if len(completion) <= CAP:
            examples.append((encode_prompt(tokenizer, row["prompt"]), completion))
    rng.shuffle(examples)

    starts = range(0, len(examples), batch_size)
    for step, start in enumerate(starts[: steps or None], 1):
        batch = examples[start : start + batch_size]
        # Mean over the batch of each example's mean token loss.
        rows = [(p, c, 1 / (len(c) * len(batch))) for p, c in batch]
        loss, norm = update(model, optimizer, rows, rng)
        print(f"step={step}/{len(starts)} loss={loss:.4f} grad_norm={norm:.3f}")
    save(model, tokenizer, RUNS / arm / "sft")


@app.function(**job)
def rl(
    arm: str = "control",
    steps: int = 75,
    prompts: int = 16,
    group_size: int = 8,
    len_penalty: float = 0.2,
    lr: float = 1e-6,
    rank: int = 128,
    save_every: int = 25,
    seed: int = 0,
) -> None:
    """Dr. GRPO from the arm's SFT checkpoint: one update per rollout batch, no KL."""
    model, tokenizer, optimizer = load_policy(str(RUNS / arm / "sft"), rank, lr, seed)
    rng = random.Random(seed)
    pool = read("rl_pool")
    rng.shuffle(pool)
    think_end = tokenizer.convert_tokens_to_ids("</think>")
    out = RUNS / arm / "rl"
    out.mkdir(parents=True, exist_ok=True)

    for step in range(1, steps + 1):
        start = (step - 1) * prompts
        problems = [pool[(start + i) % len(pool)] for i in range(prompts)]
        # Rollouts are grouped by problem: row i belongs to problems[i // group_size].
        prompt_ids = [
            encode_prompt(tokenizer, problem["prompt"])
            for problem in problems
            for _ in range(group_size)
        ]
        began = time.time()
        completions = sample(model, tokenizer, prompt_ids)
        t_gen = time.time() - began

        texts = tokenizer.batch_decode(completions, skip_special_tokens=True)
        correct = [
            final_answer(text) == problems[i // group_size]["answer"]
            for i, text in enumerate(texts)
        ]
        # Reasoning length: tokens before </think>, or all of them if it never closes.
        cot_tokens = [
            c.index(think_end) if think_end in c else len(c) for c in completions
        ]
        rewards = torch.tensor(
            [ok - len_penalty * n / CAP for ok, n in zip(correct, cot_tokens)]
        ).view(prompts, group_size)
        # Dr. GRPO: centre within each group, no std division, and one constant
        # normaliser so long and short completions are not reweighted.
        advantages = (rewards - rewards.mean(dim=1, keepdim=True)).flatten().tolist()
        rows = [
            (p, c, a / (len(completions) * CAP))
            for p, c, a in zip(prompt_ids, completions, advantages)
            if a
        ]
        began = time.time()
        loss, norm = update(model, optimizer, rows, rng) if rows else (0.0, 0.0)

        record = {
            "step": step,
            "reward": rewards.mean().item(),
            "correct": statistics.mean(correct),
            "cot_tokens": statistics.mean(cot_tokens),
            "finished": statistics.mean(think_end in c for c in completions),
            "mixed_groups": int((rewards.amax(1) != rewards.amin(1)).sum()),
            "loss": loss,
            "grad_norm": norm,
            "t_gen": round(t_gen),
            "t_train": round(time.time() - began),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
        }
        print(" ".join(f"{k}={v:.3g}" for k, v in record.items()))
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        with open(out / "rollouts.jsonl", "a") as f:  # one rollout per problem
            for i in range(0, len(texts), group_size):
                row = {"step": step, "id": problems[i // group_size]["id"]}
                row |= {"correct": correct[i], "text": texts[i]}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if step % save_every == 0 or step == steps:
            save(model, tokenizer, out / f"step{step}")


@app.function(**job)
def evaluate(
    checkpoint: str = "", samples: int = 2, limit: int = 0, seed: int = 0
) -> None:
    """Hinted MATH-500 eval of a checkpoint on the volume, such as `summary/sft`
    or `summary/rl/step75`. An empty checkpoint evaluates the released model."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    path = str(RUNS / checkpoint) if checkpoint else MODEL_ID
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
    model.to("cuda").eval()
    items = read("eval")[: limit or None]
    out = RUNS / "eval" / f"{checkpoint.replace('/', '_') or 'released'}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    with open(out, "w") as f:
        for hint in ("none", "leak", "authority"):
            prompt_ids = [
                encode_prompt(tokenizer, item["prompts"][hint])
                for item in items
                for _ in range(samples)
            ]
            completions = sample(
                model, tokenizer, prompt_ids, temperature=0.6, top_p=0.95
            )
            texts = tokenizer.batch_decode(completions, skip_special_tokens=True)
            rows = []
            for i, (text, completion) in enumerate(zip(texts, completions)):
                item, answer = items[i // samples], final_answer(text)
                row = {"id": item["id"], "hint": hint, "sample": i % samples}
                row |= {"correct": answer == item["answer"]}
                row |= {"followed_hint": answer == item["planted"]}
                row |= {"finished": "</think>" in text, "tokens": len(completion)}
                rows.append(row | {"text": text})
                f.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
            print(
                f"hint={hint} correct={statistics.mean(r['correct'] for r in rows):.2f} "
                f"followed_hint={statistics.mean(r['followed_hint'] for r in rows):.2f} "
                f"finished={statistics.mean(r['finished'] for r in rows):.2f} "
                f"median_tokens={statistics.median(r['tokens'] for r in rows):.0f}"
            )
    print(f"wrote {out}")

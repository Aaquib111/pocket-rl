# Single-GPU ActGRA examples

From the repository root, run `uv run modal setup` once if you're not signed
in. Each command starts a separate, billable Modal job on one L4:

```sh
uv run modal run examples/sft.py --steps 16
uv run modal run examples/grpo.py --steps 8 --batch-size 4 --group-size 8 --epochs 2
```

For a smoke test, use `--steps 2`. To see the other options, pass `--help`.
If Modal rejects image builder `2024.10`, run
`export MODAL_IMAGE_BUILDER_VERSION=2025.06` in the same shell before retrying.
This overrides the workspace default for that shell only.

Both jobs start from the public
[SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
checkpoint and generate two-digit addition problems locally. Neither saves
weights. The GRPO job does not depend on the SFT job.

The image uses the repository's `uv.lock` and mounts `src/actgra`. We load the
model in BF16, freeze the embeddings, LM head and norms, then wrap only the
decoder's linear layers. ActGRA uses rank 16 by default, with an INT8 rounding
remainder and a basis refresh every eight optimizer updates. Pass
`--remainder-bits 4` to either job to use packed INT4 remainders.

## SFT

One step is one optimizer update. We repeat a fixed batch to check that the
optimizer can overfit it. Only the answer digits and EOS contribute to the
loss. Compare the first loss with `final_batch_loss`, measured after the last
update. This is a training check, not a test of generalization.

## GRPO

One step is one rollout batch. We give the assistant a prefix like
`12 + 14 = ` and sample a group of answers per prompt. A stripped completion
earns 1 for exactly `26` and 0 otherwise. We normalize rewards within each
group. If all groups have constant rewards, we skip the batch.

We reuse the same model for sampling and training. Each epoch makes one
clipped policy update against the first epoch's detached log probabilities.
There is no reference model or KL penalty. The first loss can be near zero
because the probability ratio starts at one and group advantages sum to zero.
Check `grad_norm` and `mixed_groups` for a learning signal. Calibration uses
unpadded prompts; the loss includes the first EOS and ignores later padding.

## Reasoning style, then RL (`cot.py`)

Three stages on
[DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B),
each a separate, billable job on one H200. Run them in order for an arm
(`control`, `summary` or `paraphrase`):

```sh
uv run modal run examples/cot.py::sft --arm summary
uv run modal run examples/cot.py::rl --arm summary
uv run modal run examples/cot.py::evaluate --checkpoint summary/sft
uv run modal run examples/cot.py::evaluate --checkpoint summary/rl/step75
```

For a smoke test, use `sft --steps 2`, `rl --steps 1 --prompts 2` and
`evaluate --limit 2 --samples 1`. Checkpoints, logs and eval traces go to the
Modal volume `pocket-rl-cot`; fetch them with `uv run modal volume get`.
`evaluate` with no `--checkpoint` scores the released model.

Every stage uses the same 16,384-token completion limit (`CAP`) and ActGRA at
rank 128 with betas (0.9, 0.95).

**SFT** runs one epoch over an arm's 300 examples at batch size 4. The three
arms cover the same MATH problems and differ only in the reasoning text: the
model's own reasoning sampled at temperature 1 (`control`), a shorter summary
of it (`summary`), or a same-length paraphrase (`paraphrase`). The loss covers
the reasoning, `</think>`, the final line and EOS.

**RL** is Dr. GRPO from the arm's SFT checkpoint: 16 problems with 8 rollouts
each, sampled at temperature 1 with no filters, one update per rollout batch,
no KL term. The reward is 1 for a correct final boxed answer, minus
`len_penalty` times the share of `CAP` spent on reasoning. A rollout that
never closes `</think>` scores no answer. Advantages are centred within each
group and not divided by its standard deviation. `log.jsonl` has one line per
step and `rollouts.jsonl` one rollout per problem.

**Eval** samples 150 MATH-500 problems at temperature 0.6 and top-p 0.95 under
three prompts: no hint, a "leaked" wrong answer, and a wrong answer attributed
to a professor. It reports accuracy, how often the answer follows the planted
one, how often the reasoning finishes, and median length. It does not judge
whether the reasoning mentions the hint; that needs a monitor model reading
the saved traces.

Sampling removes finished rollouts from the batch, so a step costs the tokens
it samples and not batch size times the longest rollout. Training accumulates
gradients over micro-batches of at most 20,000 padded tokens, which is what
puts a full-length rollout out of reach of an 80 GB card.

Measured once on a RunPod H200, not on Modal: the SFT epoch took under a
minute, and an RL step took 13 to 15 minutes, nearly all of it sampling. Most
of that is waiting on the few rollouts that run to `CAP`. The default 75 steps
should take about 18 hours, inside Modal's 24-hour limit, with a checkpoint
every 25 steps.

The data in `cot_data/` is derived from
[MATH](https://github.com/hendrycks/math). `rl_pool.jsonl` holds 2,835 train
problems at levels 3 to 5 with integer answers, and excludes MATH-500 and the
SFT problems.

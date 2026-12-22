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

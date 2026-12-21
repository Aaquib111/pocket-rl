import asyncio
from transformers import AutoModelForCausalLM, AutoTokenizer, TokenizersBackend
from transformers.generation import (
    ContinuousBatchingConfig,
    GenerationConfig,
)

import modal
import torch
from torch import nn, optim, autograd
from torch import Tensor
import torch.nn.functional as F
from typing import Any
from jaxtyping import Float


app = modal.App("example-inference")
image = modal.Image.debian_slim().uv_pip_install("transformers[torch]")


sampling = GenerationConfig(
    do_sample=True,
    num_return_sequences=8,
    max_new_tokens=3000,
    temperature=1.0,
    top_k=0,
    top_p=1.0,
)

batching = ContinuousBatchingConfig(
    return_logprobs=True,
)

MODEL_NAME = "HuggingFaceTB/SmolLM2-135M-Instruct"


# @app.function(gpu="L4", image=image)
def train():
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, attn_implementation="sdpa"
    ).to("mps")

    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, device_map="auto")
    manager = model.init_continuous_batching(generation_config=sampling)
    manager.start()

    messages = [
        {"role": "user", "content": "Who are you?"},
    ]
    assert isinstance(tokenizer, TokenizersBackend)
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)  # type: ignore
    print(inputs)

    for i in range(10):
        print(inputs.input_ids)
        manager.add_request(
            input_ids=inputs.input_ids[0],
            request_id=f"{i}",
            max_new_tokens=10,
        )

    for result in manager:
        print(tokenizer.decode(result.generated_tokens, skip_special_tokens=True))

    manager.stop()


if __name__ == "__main__":
    train()

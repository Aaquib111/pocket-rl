import torch

from examples.sft import make_batch, token_batches


def test_batches_budget_for_padding_and_keep_the_tail() -> None:
    examples = [(torch.arange(n), 1) for n in (9, 6, 4, 4, 3, 2)]
    batches = list(token_batches(examples, budget=16))
    assert [[len(ids) for ids, _ in batch] for batch in batches] == [
        [9],
        [6, 4],
        [4, 3, 2],
    ]


def test_batch_supervises_solution_and_eos_but_not_padding() -> None:
    samples = [(torch.tensor([1, 2, 3, 9]), 2), (torch.tensor([4, 5, 9]), 1)]
    _, attention, labels, prefix = make_batch(samples, pad_id=9)
    assert labels.tolist() == [[-100, -100, 3, 9], [-100, 5, 9, -100]]
    assert attention.sum(dim=1).tolist() == [4, 3]
    assert prefix == 3

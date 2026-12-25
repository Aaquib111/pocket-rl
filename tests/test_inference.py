from types import SimpleNamespace

import pytest

from examples.inference import rollouts


def test_rollouts_use_per_prompt_limits_and_handle_out_of_order_eos() -> None:
    class Manager:
        def __init__(self):
            self.budgets = []

        def add_request(self, input_ids, max_new_tokens):
            self.budgets.append(max_new_tokens)
            return str(len(self.budgets))

        def __iter__(self):
            for key, length in [("4", 2), ("2", 1), ("1", 4), ("3", 3)]:
                yield SimpleNamespace(
                    request_id=key, generated_tokens=[1] * length, error=None
                )

    manager = Manager()
    lengths, at_limit = rollouts(manager, [[1, 2], [3, 4, 5]], 2, context=6)
    assert manager.budgets == [4, 4, 3, 3]
    assert lengths == [2, 1, 4, 3]
    assert at_limit == 2


def test_no_room_for_completion() -> None:
    with pytest.raises(ValueError, match="prompt length"):
        rollouts(None, [[1, 2]], 1, context=2)

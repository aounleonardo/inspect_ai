import functools
from copy import deepcopy

import pytest

from inspect_ai import Epochs, Task, eval, eval_async
from inspect_ai._util._async import tg_collect
from inspect_ai.approval._policy import ApprovalPolicyConfig, ApproverPolicyConfig
from inspect_ai.dataset import Sample
from inspect_ai.scorer import match

from test_helpers.utils import sleep_for_and_cancel_solver, sleep_for_solver


def test_eval_cancel():
    tasks = [
        Task(
            dataset=[Sample(input="Say Hello A", target="Hello A")],
            solver=[sleep_for_solver(3)],
            model="mockllm/model",
        ),
        Task(
            dataset=[Sample(input="Say Hello B", target="Hello B")],
            solver=[sleep_for_solver(3)],
            model="mockllm/model",
        ),
    ]

    logs = eval(tasks)
    assert len(logs) == len(tasks)

    print("done")
    assert True

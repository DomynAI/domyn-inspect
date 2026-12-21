"""browse_comp_single_judge (tasks/browse_comp_single_judge/). The grader is mocked; one test downloads the dataset."""

import asyncio
import base64
import importlib
from typing import cast

import pytest
from inspect_ai._util.error import PrerequisiteError
from inspect_ai._util.registry import registry_lookup, registry_unqualified_name
from inspect_ai.dataset import MemoryDataset
from inspect_ai.model import ChatMessageUser, ModelName, ModelOutput, get_model
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target
from inspect_ai.solver import Generate
from inspect_ai.solver._chain import Chain
from inspect_ai.solver._task_state import TaskState
from inspect_evals.browse_comp.prompts import QUERY_TEMPLATE
from inspect_evals.browse_comp.utils import derive_key

import domyn_inspect.tasks  # noqa: F401 -- registers every tasks/<task>/'s @task(s)
from domyn_inspect import grader as grader_module
from domyn_inspect.grader import GRADER_ATTEMPTS, require_grader, requires_grader
from domyn_inspect.tasks.browse_comp_single_judge.browse_comp_single_judge import (
    browse_comp_judge,
    browse_comp_record_to_sample,
    browse_comp_single_judge,
    parse_verdict,
    query_prompt,
)

module = importlib.import_module("domyn_inspect.tasks.browse_comp_single_judge.browse_comp_single_judge")
CANARY = "BENCHMARK DATA SHOULD NEVER APPEAR AS PLAIN TEXT ONLINE. canary GUID browsecomp:test"
REPLY = """extracted_final_answer: Paris

reasoning: The response names Paris, which is the correct answer.

correct: {correct}

confidence: 85"""


def _encrypt(text: str) -> str:
    data = text.encode()
    return base64.b64encode(bytes(a ^ b for a, b in zip(data, derive_key(CANARY, len(data)), strict=True))).decode()


RECORD = {
    "problem": _encrypt("Which city hosted the 1900 Summer Olympics?"),
    "answer": _encrypt("Paris"),
    "problem_topic": "Sports",
    "canary": CANARY,
}


def test_task_is_registered():
    assert registry_lookup("task", "inspect_evals/browse_comp_single_judge") is not None


def test_record_is_decrypted_with_its_topic():
    sample = browse_comp_record_to_sample(RECORD)
    assert sample.input == "Which city hosted the 1900 Summer Olympics?"
    assert sample.target == "Paris"
    assert sample.metadata == {"topic": "Sports"}
    assert str(sample.id).startswith("browse_comp_")


def _mock_grader(monkeypatch, *replies: str) -> list[list]:
    """Bind the ``grader`` role to a mock replying ``replies`` in turn; returns the messages of each call."""
    outputs = [ModelOutput.from_content("mockllm/model", r) for r in replies]
    mock = get_model("mockllm/model")
    calls = []

    async def recording_generate(messages, config):  # noqa: ARG001 -- the call's signature
        calls.append(list(messages))
        return outputs.pop(0)

    monkeypatch.setattr(mock, "generate", recording_generate)
    monkeypatch.setattr(grader_module, "get_model", lambda role, required: mock)  # noqa: ARG005 -- the call's signature
    return calls


def _score(answer: str = "Exact Answer: Paris") -> Score:
    state = TaskState(
        model=ModelName("mockllm/model"),
        sample_id="0",
        epoch=0,
        input="Which city?",
        messages=[ChatMessageUser(content="Which city?")],
    )
    state.output = ModelOutput.from_content(model="mock", content=answer)
    score = asyncio.run(browse_comp_judge()(state, Target("Paris")))
    assert score is not None
    return score


@pytest.mark.parametrize(("correct", "value"), [("yes", CORRECT), ("no", INCORRECT)])
def test_scorer(monkeypatch, correct, value):
    calls = _mock_grader(monkeypatch, REPLY.format(correct=correct))
    score = _score()
    assert score.value == {"score": value, "confidence": 85}
    assert score.answer == "Paris"
    assert score.explanation == "The response names Paris, which is the correct answer."
    assert score.metadata is not None
    assert score.metadata["graded"] is True
    assert score.metadata["grader_attempts"] == 1
    # upstream's grading prompt, as one user turn
    (messages,) = calls
    assert len(messages) == 1
    assert "[question]: Which city?" in messages[0].text
    assert "[response]: Exact Answer: Paris" in messages[0].text
    assert "[correct_answer]: Paris" in messages[0].text


def test_unparseable_verdict_is_asked_again(monkeypatch):
    calls = _mock_grader(monkeypatch, "I cannot tell.", REPLY.format(correct="yes"))
    score = _score()
    assert score.value == {"score": CORRECT, "confidence": 85}
    assert score.metadata is not None
    assert score.metadata["grader_attempts"] == 2
    assert calls[0] == calls[1]  # the same prompt resent


def test_no_verdict_after_every_attempt_is_incorrect(monkeypatch):
    calls = _mock_grader(monkeypatch, *(["no verdict"] * GRADER_ATTEMPTS))
    score = _score()
    # as upstream: no verdict -> incorrect, confidence 100 when the grader gives none
    assert score.value == {"score": INCORRECT, "confidence": 100}
    assert score.answer == "None"
    assert score.metadata is not None
    assert score.metadata["graded"] is False
    assert len(calls) == GRADER_ATTEMPTS


def test_parse_verdict():
    assert parse_verdict("correct: yes") == "yes"
    assert parse_verdict("x\ncorrect: no\n") == "no"
    assert parse_verdict("Correct: yes") is None  # upstream's regex is case-sensitive


def test_missing_grader_role_fails_before_generation():
    state = TaskState(model=ModelName("mockllm/model"), sample_id=0, epoch=0, input="in", messages=[])
    with pytest.raises(PrerequisiteError, match="grader"):
        asyncio.run(require_grader()(state, cast(Generate, None)))


def test_query_prompt_is_upstreams():
    state = TaskState(
        model=ModelName("mockllm/model"), sample_id=0, epoch=0, input="Q?", messages=[ChatMessageUser(content="Q?")]
    )
    state = asyncio.run(query_prompt()(state, cast(Generate, None)))
    assert state.user_prompt.text == QUERY_TEMPLATE.format(Question="Q?")


@pytest.fixture
def fake_data(monkeypatch):
    """No download: the task loads one fake record."""
    monkeypatch.setattr(module, "download", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        module, "load_csv_dataset", lambda *_args, **_kwargs: MemoryDataset([browse_comp_record_to_sample(RECORD)])
    )


@pytest.mark.usefixtures("fake_data")
def test_closed_book_task():
    task = browse_comp_single_judge()
    assert task.sandbox is None
    assert task.message_limit is None
    assert requires_grader(task)
    solvers = cast(Chain, task.solver)
    assert [registry_unqualified_name(solvers[i]) for i in range(len(solvers))] == [
        "require_grader",
        "query_prompt",
        "generate",
    ]


def test_dataset_loads():
    """Downloads the CSV (sha-pinned) once, then checks the decryption on every record."""
    task = browse_comp_single_judge()
    assert len(task.dataset) == 1266
    assert all(s.input and s.target and s.metadata and s.metadata["topic"] for s in task.dataset)

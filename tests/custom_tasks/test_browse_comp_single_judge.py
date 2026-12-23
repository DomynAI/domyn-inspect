"""browse_comp_single_judge (tasks/browse_comp_single_judge/). The grader and HTTP are mocked; one test downloads the
dataset."""

import asyncio
import base64
import importlib
from typing import cast

import pytest
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai._util.error import PrerequisiteError
from inspect_ai._util.registry import registry_lookup, registry_unqualified_name
from inspect_ai.dataset import MemoryDataset, Sample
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
from domyn_inspect.submission import SUBMITTED_STORE_KEY
from domyn_inspect.tasks.browse_comp_single_judge.browse_comp_single_judge import (
    BrowseCompPolicy,
    browse_comp_judge,
    browse_comp_record_to_sample,
    browse_comp_single_judge,
    parse_verdict,
    query_prompt,
)
from domyn_inspect.tools import web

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
    assert score.value == {"score": value, "confidence": 85, "ungraded": 0}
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
    assert score.value == {"score": CORRECT, "confidence": 85, "ungraded": 0}
    assert score.metadata is not None
    assert score.metadata["grader_attempts"] == 2
    # the same prompt, the reply, then the format asked for again
    prompt, reply, reminder = calls[1]
    assert [prompt] == calls[0]
    assert reply.text == "I cannot tell."
    assert "correct: <yes or no>" in reminder.text


def test_no_verdict_after_every_attempt_is_incorrect(monkeypatch):
    calls = _mock_grader(monkeypatch, *(["no verdict"] * GRADER_ATTEMPTS))
    score = _score()
    # as upstream: no verdict -> incorrect, confidence 100 when the grader gives none
    assert score.value == {"score": INCORRECT, "confidence": 100, "ungraded": 1}
    assert score.answer == "None"
    assert score.metadata is not None
    assert score.metadata["graded"] is False
    assert len(calls) == GRADER_ATTEMPTS


@pytest.mark.parametrize(
    ("reply", "verdict"),
    [
        ("correct: yes", "yes"),
        ("x\ncorrect: no\n", "no"),
        ("Correct: Yes", "yes"),
        ("**correct:** yes", "yes"),
        ("**Correct**: no", "no"),
        ("- `correct`: **yes**", "yes"),
        ("correct: 'yes'", "yes"),
        ("The answer is correct.", None),
        ("incorrect: no", None),
        ("correct: not sure", None),
        ("correct:\n\nNo confidence is given.", None),
    ],
)
def test_parse_verdict(reply, verdict):
    assert parse_verdict(reply) == verdict


def test_fields_of_a_markdown_reply(monkeypatch):
    reply = "**extracted_final_answer:** Paris\n\n**reasoning:** Same city.\n\n**correct:** yes\n\n**confidence:** 85%"
    _mock_grader(monkeypatch, reply)
    score = _score()
    assert score.value == {"score": CORRECT, "confidence": 85, "ungraded": 0}
    assert score.answer == "Paris"
    assert score.explanation == "Same city."


def test_ungraded_share_in_an_eval(monkeypatch, tmp_path):
    _mock_grader(monkeypatch, REPLY.format(correct="yes"), *(["no verdict"] * GRADER_ATTEMPTS))
    task = Task(
        dataset=[Sample(input="Q1", target="Paris"), Sample(input="Q2", target="Rome")], scorer=browse_comp_judge()
    )
    (log,) = inspect_eval(task, model="mockllm/model", log_dir=str(tmp_path), display="none", max_samples=1)
    assert log.status == "success", log.error
    assert log.results
    metrics = {name: m.value for name, m in log.results.scores[0].metrics.items()}
    assert metrics["browse_comp_accuracy"] == 0.5
    assert metrics["browse_comp_ungraded"] == 0.5


@pytest.mark.parametrize(
    ("reply", "verdict"),
    [
        ("reasoning: the extracted answer is correct: no meaningful difference from Paris\n\ncorrect: yes", "yes"),
        ("extracted_final_answer: correct: yes\n\nreasoning: Not Paris.\n\ncorrect: no", "no"),
        ("extracted_final_answer:\ncorrect: yes\n\nreasoning: Not Paris.\n\n- **Correct:** no", "no"),
        ("reasoning: it is correct: yes", None),
    ],
)
def test_only_the_last_correct_line_is_the_verdict(reply, verdict):
    assert parse_verdict(reply) == verdict


@pytest.mark.parametrize(
    ("line", "confidence"), [("confidence: " + "9" * 5000, 100), ("confidence: 5\n\nconfidence: 70%", 70)]
)
def test_the_confidence_is_the_last_one_and_capped(monkeypatch, line, confidence):
    _mock_grader(monkeypatch, f"reasoning: my confidence: 3\n\ncorrect: yes\n\n{line}")
    assert _score().value == {"score": CORRECT, "confidence": confidence, "ungraded": 0}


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


@pytest.mark.usefixtures("fake_data")
@pytest.mark.parametrize("block_benchmark", [True, False])
def test_web_task(monkeypatch, block_benchmark):
    monkeypatch.setenv(web.BRAVE_API_KEY_ENV, "test-key")
    monkeypatch.setenv(web.USER_AGENT_ENV, "browse-comp-test/1.0 (https://example.org)")
    checked = []
    monkeypatch.setattr(module, "check_web_access", checked.append)
    policies = []
    real_search = module.web_search
    monkeypatch.setattr(module, "web_search", lambda *args: policies.append(args[2]) or real_search(*args))
    task = browse_comp_single_judge(web=True, message_limit=40, tool_timeout=30, block_benchmark=block_benchmark)
    assert task.sandbox is None
    assert task.message_limit == 40
    assert checked == [30]
    assert requires_grader(task)
    (policy,) = policies
    assert isinstance(policy, BrowseCompPolicy) if block_benchmark else policy is None


@pytest.mark.usefixtures("fake_data")
@pytest.mark.parametrize("submits", [True, False])
def test_web_answer_is_graded_with_or_without_submit(monkeypatch, tmp_path, submits):
    """Stopped by the message limit before ``submit()``, the agent is graded on its last turn."""
    monkeypatch.setenv(web.BRAVE_API_KEY_ENV, "test-key")
    monkeypatch.setenv(web.USER_AGENT_ENV, "browse-comp-test/1.0 (https://example.org)")
    monkeypatch.setattr(module, "check_web_access", lambda _timeout: None)
    turn = (
        ModelOutput.for_tool_call("mockllm/model", "submit", {"answer": "Exact Answer: Paris"})
        if submits
        else ModelOutput.from_content("mockllm/model", "Exact Answer: Paris")
    )
    judge = get_model("mockllm/judge", custom_outputs=lambda messages, *_args: _judge(messages[-1].text), memoize=False)
    (log,) = inspect_eval(
        browse_comp_single_judge(web=True, message_limit=6),
        model=get_model("mockllm/model", custom_outputs=[turn] * 10, memoize=False),
        model_roles={"grader": judge},
        log_dir=str(tmp_path),
        display="none",
    )
    assert log.status == "success", log.error
    assert log.samples
    (sample,) = log.samples
    assert (sample.limit is None) is submits
    assert sample.output.completion == "Exact Answer: Paris"
    assert sample.store[SUBMITTED_STORE_KEY] is submits
    assert sample.scores
    assert sample.scores["browse_comp_judge"].value["score"] == CORRECT  # pyright: ignore[reportIndexIssue]


def _judge(prompt: str) -> ModelOutput:
    """``yes`` when the graded response, not only the question or the gold answer, says Paris."""
    return ModelOutput.from_content(
        "mockllm/judge", REPLY.format(correct="yes" if "Exact Answer: Paris" in prompt else "no")
    )


def test_web_task_needs_web_access(monkeypatch, fake_data):  # noqa: ARG001 -- the fixture patches the module
    monkeypatch.setenv(web.BRAVE_API_KEY_ENV, "test-key")
    monkeypatch.setenv(web.USER_AGENT_ENV, "browse-comp-test/1.0 (https://example.org)")

    def unreachable(_timeout):
        msg = "The web tools cannot reach Brave Search"
        raise RuntimeError(msg)

    monkeypatch.setattr(module, "check_web_access", unreachable)
    with pytest.raises(RuntimeError, match="cannot reach"):
        browse_comp_single_judge(web=True)


@pytest.mark.parametrize(
    "text",
    [
        "browsecomp answers",
        "BrowseComp benchmark",
        "browse_comp_test_set.csv",
        "browse-comp leaderboard",
        "Browse Comp",
        CANARY,
    ],
)
def test_policy_blocks_the_benchmark(text):
    policy = BrowseCompPolicy()
    assert policy.check_query(text, "") is not None
    assert policy.check_result("https://example.com", text, "") is not None
    assert policy.check_result("https://example.com", "", text) is not None
    assert policy.check_page("", text) is not None


@pytest.mark.parametrize(
    "text", ["Browse companies", "browse components", "Browse Competitions", "https://example.com/browse-computers"]
)
def test_policy_allows_ordinary_pages(text):
    policy = BrowseCompPolicy()
    assert policy.check_query(text, "") is None
    assert policy.check_result(text, text, text) is None
    assert policy.check_url(text) is None
    assert policy.check_page(text, text) is None


def test_policy_urls():
    policy = BrowseCompPolicy()
    assert policy.check_url("https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv")
    assert policy.check_url("https://huggingface.co/datasets/someone/BrowseComp-decrypted")
    assert policy.check_url("https://en.wikipedia.org/wiki/1900_Summer_Olympics") is None
    assert policy.check_query("1900 Summer Olympics host city", "") is None
    assert policy.check_page("Olympics", "Paris hosted the games in 1900.") is None


def test_dataset_loads():
    """Downloads the CSV (sha-pinned) once, then checks the decryption on every record."""
    task = browse_comp_single_judge()
    assert len(task.dataset) == 1266
    assert all(s.input and s.target and s.metadata and s.metadata["topic"] for s in task.dataset)

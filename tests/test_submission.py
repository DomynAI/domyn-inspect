"""domyn_inspect/submission.py, through inspect's eval() with a mock model."""

import pytest
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.agent import as_solver
from inspect_ai.dataset import Sample
from inspect_ai.log import EvalSample
from inspect_ai.model import ChatMessageAssistant, ModelOutput, get_model
from inspect_ai.scorer import Value, includes
from inspect_ai.tool import Tool, ToolCall, tool

from domyn_inspect.submission import SUBMITTED_STORE_KEY, submitting_agent


@tool
def look_up() -> Tool:
    async def execute(query: str) -> str:
        """Look something up.

        Args:
            query: What to look up.
        """
        return f"nothing on {query}"

    return execute


def _call(function: str, content: str, **arguments: str) -> ModelOutput:
    output = ModelOutput.for_tool_call("mockllm/model", function, arguments)
    output.choices[0].message.content = content
    return output


def _run(outputs: list[ModelOutput], tmp_path, message_limit: int = 6) -> tuple[EvalSample, Value]:
    task = Task(
        dataset=[Sample(input="Which city hosted the 1900 Olympics?", target="Paris")],
        solver=as_solver(submitting_agent("Answer, then call submit().", [look_up()])),
        scorer=includes(),
        message_limit=message_limit,
    )
    model = get_model("mockllm/model", custom_outputs=outputs, memoize=False)
    (log,) = inspect_eval(task, model=model, log_dir=str(tmp_path), display="none")
    assert log.status == "success", log.error
    assert log.samples
    (sample,) = log.samples
    assert sample.scores
    return sample, sample.scores["includes"].value


def test_the_submitted_answer_is_the_output(tmp_path):
    sample, score = _run([_call("look_up", "", query="1900"), _call("submit", "I am sure.", answer="Paris")], tmp_path)
    assert sample.output.completion == "Paris"
    assert sample.store[SUBMITTED_STORE_KEY] is True
    assert score == "C"


@pytest.mark.parametrize("stop", ["message_limit", "model_length", "content_filter"])
def test_without_a_submission_there_is_no_answer(tmp_path, stop):
    guess = "It is probably Paris, let me verify."
    if stop == "message_limit":
        outputs = [_call("look_up", guess, query="1900") for _ in range(10)]
    else:
        outputs = [ModelOutput.from_content("mockllm/model", guess, stop_reason=stop) for _ in range(10)]
    sample, score = _run(outputs, tmp_path, message_limit=6 if stop == "message_limit" else 100)
    assert sample.output.completion == ""
    assert sample.store[SUBMITTED_STORE_KEY] is False
    assert score == "I"
    # the turn itself stays in the log (truncation="auto" drops old turns when the context is full)
    assert stop == "model_length" or any(guess in m.text for m in sample.messages if m.role == "assistant")


def test_an_answer_submitted_at_the_message_limit_is_kept(tmp_path):
    """react() records the answer after the tool results, which here go over the limit."""
    both = ModelOutput.from_message(
        ChatMessageAssistant(
            content="Let me submit.",
            tool_calls=[
                ToolCall(id="1", function="submit", arguments={"answer": "Paris"}),
                ToolCall(id="2", function="look_up", arguments={"query": "1900"}),
            ],
        ),
        stop_reason="tool_calls",
    )
    sample, score = _run([both], tmp_path, message_limit=4)
    assert sample.limit is not None
    assert sample.output.completion == "Paris"
    assert score == "C"


def test_the_first_of_two_submissions_counts(tmp_path):
    twice = ModelOutput.from_message(
        ChatMessageAssistant(
            content="",
            tool_calls=[ToolCall(id=a, function="submit", arguments={"answer": a}) for a in ("Paris", "London")],
        ),
        stop_reason="tool_calls",
    )
    sample, score = _run([twice], tmp_path)
    assert sample.output.completion == "Paris"
    assert score == "C"


def test_a_limit_before_the_first_turn_is_no_answer(tmp_path):
    sample, score = _run([_call("submit", "", answer="Paris")], tmp_path, message_limit=1)
    assert sample.limit is not None
    assert sample.output.completion == ""
    assert score == "I"


def test_an_error_before_the_first_turn_is_reported(tmp_path):
    def down(*_args):
        msg = "provider down"
        raise ValueError(msg)

    task = Task(
        dataset=[Sample(input="Q?", target="A")],
        solver=as_solver(submitting_agent("Answer, then call submit().", [look_up()])),
        scorer=includes(),
    )
    model = get_model("mockllm/model", custom_outputs=down, memoize=False)
    (log,) = inspect_eval(task, model=model, log_dir=str(tmp_path), display="none")
    assert log.error is not None
    assert "provider down" in log.error.message

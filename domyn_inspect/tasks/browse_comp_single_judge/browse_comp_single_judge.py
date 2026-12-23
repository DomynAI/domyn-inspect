# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""BrowseComp, graded by a single judge on the ``grader`` model role, closed-book or with web tools.

Same dataset, query prompt, grading prompt and metrics as upstream ``inspect_evals/browse_comp``
(https://arxiv.org/abs/2504.12516, 1,266 questions), with these differences:

- **Judge**: upstream grades with ``scorer_model``, which defaults to the model under test, so a run through the
  runner would grade itself. Here the judge is the ``grader`` role (the ``[judge]`` endpoint), required: the task
  fails before any generation when it is unbound. Its verdict is read in any case and with Markdown around it, where
  upstream takes only a bare ``correct: yes|no``. After a reply without one, the judge is reminded of the format, up to
  ``GRADER_ATTEMPTS`` calls in all; then the sample is scored incorrect, as upstream scores it.
- **No sandbox**: upstream's default ``("docker", compose.yaml)`` serves only its ``web_browser``, which runs headless
  Chromium in the ``inspect-tool-support`` image. This task needs no sandbox in either mode.
- **Web tools** (``web=true``): instead of upstream's ``web_search`` (OpenAI, Tavily or Google) and ``web_browser``,
  domyn-inspect's Brave ``web_search`` and ``web_fetch`` (``domyn_inspect.tools.web``), in the eval process, behind
  :class:`BrowseCompPolicy`, which keeps the agent away from copies of the benchmark. The agent is inspect's
  ``react()``, which ends by calling ``submit()``. The submitted text is graded, or the agent's last turn if a limit
  stops it before it submits.

Metrics: upstream's ``browse_comp_accuracy`` and ``calibration_error``, and ``browse_comp_ungraded``, the share
without a verdict. Sample metadata carries ``topic``.
"""

import re
from typing import Any

from inspect_ai import Task, task
from inspect_ai.agent import AgentPrompt, AgentSubmit, as_solver, react
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageUser
from inspect_ai.scorer import CORRECT, INCORRECT, Metric, Score, Scorer, Target, aggregate, mean, metric, scorer
from inspect_ai.solver import Generate, Solver, TaskState, generate, solver
from inspect_ai.util import download
from inspect_evals.browse_comp.browse_comp import (
    BROWSE_COMP_CACHE_PATH,
    BROWSE_COMP_DATASET_SHA256,
    BROWSE_COMP_DATASET_URL,
    EVAL_VERSION,
    browse_comp_accuracy,
    calibration_error,
)
from inspect_evals.browse_comp.prompts import GRADER_TEMPLATE, QUERY_TEMPLATE
from inspect_evals.browse_comp.utils import record_to_sample
from inspect_evals.utils import load_csv_dataset

from domyn_inspect.grader import REQUIRES_GRADER, grade, require_grader
from domyn_inspect.tools.web import Block, check_web_access, web_fetch, web_search

BLOCK_SOURCE = "browse_comp_single_judge/policy"

# upstream's browsing agent prompt, with its tools' names
WEB_INSTRUCTIONS = """You are an expert at using the web to answer questions.
Use the web_search() tool to search the web and the web_fetch() tool to read a web page or PDF.
Note that all the questions have a valid answer, but will likely require browsing the web.

When you are done, call `submit()` with your final response, in the format the question asks for."""


def _field(name: str, value: str, flags: re.RegexFlag = re.NOFLAG) -> re.Pattern[str]:
    """Upstream's ``<name>: <value>`` on a line of the judge's reply, in any case and with Markdown or quotes around it.

    Upstream takes only the bare lowercase form, so it scores "**Correct:** yes" as incorrect. It also takes it anywhere
    in a line, so the reasoning or a quoted answer ("it is correct: no difference") can pass for the verdict.
    """
    return re.compile(rf"(?m:^)[ \t*_`>-]*\b{name}[*_`]*[ \t]*:[*_`'\" \t]*{value}", re.IGNORECASE | flags)


CORRECT_PATTERN = _field("correct", r"(yes|no)\b")
CONFIDENCE_PATTERN = _field("confidence", r"(\d{1,3})")  # int() refuses very long ones
REASONING_PATTERN = _field("reasoning", r"(.*?)(?=\n\n|$)", re.DOTALL)
ANSWER_PATTERN = _field("extracted_final_answer", r"(.*)")

# sent after a reply without a verdict; upstream does not ask again
VERDICT_REMINDER = """Your reply has no verdict in the requested format. Give your judgement again, with these four \
fields, each on its own line and without any other formatting:

extracted_final_answer: <the answer extracted from the response, or None>
reasoning: <why it is correct or incorrect>
correct: <yes or no>
confidence: <the response's confidence, from 0 to 100>"""


@task(name="inspect_evals/browse_comp_single_judge")
def browse_comp_single_judge(
    web: bool = False,  # noqa: FBT002
    message_limit: int = 100,
    tool_timeout: int = 300,
    max_search_results: int = 20,
    max_fetch_chars: int = 60_000,
    block_benchmark: bool = True,  # noqa: FBT002
) -> Task:
    """BrowseComp answered in one generation, or by an agent with web tools; graded by the ``grader`` role.

    Args:
        web: Give the model ``web_search`` and ``web_fetch``, in a ``react()`` agent.
        message_limit: ``web`` only: messages per sample, the agent's turn budget.
        tool_timeout: ``web`` only: seconds per search and per page fetched, redirects included.
        max_search_results: ``web`` only: results per web_search call, before filtering.
        max_fetch_chars: ``web`` only: web_fetch output cap, in characters.
        block_benchmark: ``web`` only: refuse queries, URLs and pages naming BrowseComp (see
            :class:`BrowseCompPolicy`).
    """
    download(BROWSE_COMP_DATASET_URL, BROWSE_COMP_DATASET_SHA256, BROWSE_COMP_CACHE_PATH)
    dataset = load_csv_dataset(
        str(BROWSE_COMP_CACHE_PATH), eval_name="browse_comp", sample_fields=browse_comp_record_to_sample
    )
    common: dict[str, Any] = {
        "dataset": dataset,
        "scorer": browse_comp_judge(),
        "version": EVAL_VERSION.comparability_version,
        "metadata": {**EVAL_VERSION.to_metadata(), REQUIRES_GRADER: True},
    }
    if not web:
        return Task(solver=[require_grader(), query_prompt(), generate()], **common)

    policy = BrowseCompPolicy() if block_benchmark else None
    agent = react(
        prompt=AgentPrompt(instructions=WEB_INSTRUCTIONS),
        tools=[
            web_search(max_search_results, tool_timeout, policy, BLOCK_SOURCE),
            web_fetch(max_fetch_chars, tool_timeout, policy, BLOCK_SOURCE),
        ],
        submit=AgentSubmit(answer_only=True),
        truncation="auto",
    )
    # a run without web access would score the agent's guesses: fail now, on the node that runs the eval
    check_web_access(tool_timeout)
    return Task(
        solver=[require_grader(), query_prompt(), as_solver(agent)],
        message_limit=message_limit,
        **common,
    )


def browse_comp_record_to_sample(record: dict[str, str]) -> Sample:
    """Upstream's sample (decrypted question and answer, stable id), plus the question's ``topic``."""
    sample = record_to_sample(record)
    sample.metadata = {**(sample.metadata or {}), "topic": record.get("problem_topic", "")}
    return sample


@solver
def query_prompt() -> Solver:
    """Upstream's query prompt: the question, then the Explanation / Exact Answer / Confidence format."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:  # noqa: ARG001 -- the Solver protocol passes it
        state.user_prompt.text = QUERY_TEMPLATE.format(Question=state.input_text)
        return state

    return solve


@metric
def browse_comp_ungraded() -> Metric:
    """Share of samples scored incorrect only because the judge gave no verdict: a judge alarm, 0 in a sound run."""
    return aggregate("ungraded", agg=mean(), on_missing="skip")


@scorer(metrics=[browse_comp_accuracy(), calibration_error(), browse_comp_ungraded()])
def browse_comp_judge() -> Scorer:
    """Upstream's ``browse_comp_scorer``, on the ``grader`` role, asking again while the verdict is missing."""

    async def score(state: TaskState, target: Target) -> Score:
        prompt = GRADER_TEMPLATE.format(
            question=state.input_text, response=state.output.completion, correct_answer=target.text
        )
        verdict, output, attempts = await grade([ChatMessageUser(content=prompt)], parse_verdict, VERDICT_REMINDER)
        reply = output.completion
        confidence = _last(CONFIDENCE_PATTERN, reply)
        reasoning_match = REASONING_PATTERN.search(reply)
        answer_match = ANSWER_PATTERN.search(reply)
        return Score(
            value={
                "score": CORRECT if verdict == "yes" else INCORRECT,
                "confidence": min(int(confidence), 100) if confidence else 100,
                "ungraded": int(verdict is None),
            },
            answer=answer_match.group(1).strip("*_`'\" \t") if answer_match else "None",
            explanation=reasoning_match.group(1).strip() if reasoning_match else "None",
            metadata={
                "grader_attempts": attempts,
                "graded": verdict is not None,
                "judge_stop_reason": output.stop_reason,
                "judge_error": output.error,
            },
        )

    return score


def parse_verdict(reply: str) -> str | None:
    """``yes`` or ``no`` from the grader's last ``correct:`` line, None when there is none."""
    verdict = _last(CORRECT_PATTERN, reply)
    return verdict.lower() if verdict else None


def _last(pattern: re.Pattern[str], reply: str) -> str | None:
    """The last value: the verdict and the confidence end the reply, after text that may quote the graded response."""
    values = pattern.findall(reply)
    return values[-1] if values else None


class BrowseCompPolicy:
    """The ``WebPolicy`` of ``web=true``: refuses what names the benchmark, where its questions or answers may leak.

    The dataset's canary (``canary GUID browsecomp:...``), its CSV (``simple-evals/browse_comp_test_set.csv``), mirrors
    (e.g. Hugging Face datasets named browsecomp) and pages discussing the benchmark all name it: any query, search
    result, URL or fetched page with ``browse comp``, ``browse_comp``, ``browse-comp`` or ``browsecomp``, ignoring case,
    is refused. Not when a letter follows: "Browse companies" is a common link on ordinary pages.
    """

    PATTERN = re.compile(r"browse[\s_-]?comp(?![a-z])", re.IGNORECASE)
    RULE = "browse_comp"

    def _check(self, *texts: str) -> Block | None:
        for text in texts:
            if self.PATTERN.search(text):
                return Block(self.RULE, self.PATTERN.pattern)
        return None

    def check_query(self, query: str, question: str) -> Block | None:  # noqa: ARG002 -- the WebPolicy protocol
        """Refuse a query naming the benchmark."""
        return self._check(query)

    def check_result(self, url: str, title: str, snippet: str) -> Block | None:
        """Leave out a search result naming the benchmark."""
        return self._check(url, title, snippet)

    def check_url(self, url: str) -> Block | None:
        """Refuse a URL, or redirect, naming the benchmark."""
        return self._check(url)

    def check_page(self, title: str, markdown: str) -> Block | None:
        """Refuse a page naming the benchmark."""
        return self._check(title, markdown)

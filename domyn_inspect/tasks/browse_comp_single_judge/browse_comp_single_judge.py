# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""BrowseComp, graded by a single judge on the ``grader`` model role.

Same dataset, query prompt, grading prompt and metrics as upstream ``inspect_evals/browse_comp``
(https://arxiv.org/abs/2504.12516, 1,266 questions), with these differences:

- **Judge**: upstream grades with ``scorer_model``, which defaults to the model under test, so a run through the
  runner would grade itself. Here the judge is the ``grader`` role (the ``[judge]`` endpoint), required: the task
  fails before any generation when it is unbound. A reply without ``correct: yes|no`` is asked again, up to
  ``GRADER_ATTEMPTS`` calls in all, then scored incorrect as upstream scores it.
- **No sandbox**: upstream's default ``("docker", compose.yaml)`` serves only its ``web_browser``, which runs headless
  Chromium in the ``inspect-tool-support`` image. This task is closed-book and needs no sandbox.

Metrics: upstream's ``browse_comp_accuracy`` and ``calibration_error``. Sample metadata carries ``topic``.
"""

import re

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageUser
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Scorer, Target, scorer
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

CORRECT_PATTERN = re.compile(r"correct: (yes|no)")
CONFIDENCE_PATTERN = re.compile(r"confidence: (\d+)")
REASONING_PATTERN = re.compile(r"reasoning: (.*?)(?=\n\n|$)", re.DOTALL)
ANSWER_PATTERN = re.compile(r"extracted_final_answer: (.*)")


@task(name="inspect_evals/browse_comp_single_judge")
def browse_comp_single_judge() -> Task:
    """BrowseComp answered in one generation, graded by the ``grader`` role."""
    download(BROWSE_COMP_DATASET_URL, BROWSE_COMP_DATASET_SHA256, BROWSE_COMP_CACHE_PATH)
    dataset = load_csv_dataset(
        str(BROWSE_COMP_CACHE_PATH), eval_name="browse_comp", sample_fields=browse_comp_record_to_sample
    )
    return Task(
        dataset=dataset,
        solver=[require_grader(), query_prompt(), generate()],
        scorer=browse_comp_judge(),
        version=EVAL_VERSION.comparability_version,
        metadata={**EVAL_VERSION.to_metadata(), REQUIRES_GRADER: True},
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


@scorer(metrics=[browse_comp_accuracy(), calibration_error()])
def browse_comp_judge() -> Scorer:
    """Upstream's ``browse_comp_scorer``, on the ``grader`` role, asking again while the verdict is missing."""

    async def score(state: TaskState, target: Target) -> Score:
        prompt = GRADER_TEMPLATE.format(
            question=state.input_text, response=state.output.completion, correct_answer=target.text
        )
        verdict, output, attempts = await grade([ChatMessageUser(content=prompt)], parse_verdict, reminder=None)
        reply = output.completion
        confidence_match = CONFIDENCE_PATTERN.search(reply)
        reasoning_match = REASONING_PATTERN.search(reply)
        answer_match = ANSWER_PATTERN.search(reply)
        return Score(
            value={
                "score": CORRECT if verdict == "yes" else INCORRECT,
                "confidence": min(int(confidence_match.group(1)), 100) if confidence_match else 100,
            },
            answer=answer_match.group(1) if answer_match else "None",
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
    """``yes`` or ``no`` from the grader's ``correct:`` line, None when there is none."""
    match = CORRECT_PATTERN.search(reply)
    return match.group(1) if match else None

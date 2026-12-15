# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""Grading with the ``grader`` model role (the ``[judge]`` endpoint), for the tasks a judge grades."""

from collections.abc import Callable

from inspect_ai import Task
from inspect_ai.model import ChatMessage, ChatMessageUser, GenerateConfig, ModelOutput, get_model
from inspect_ai.solver import Generate, Solver, TaskState, solver

GRADER_ATTEMPTS = 3
# Task metadata key of a task that needs the ``grader`` role: the runner refuses to start it without a ``[judge]``
REQUIRES_GRADER = "domyn_requires_grader"


def requires_grader(task: Task) -> bool:
    """Whether ``task`` declares that it needs the ``grader`` role (``REQUIRES_GRADER`` in its metadata)."""
    return bool((task.metadata or {}).get(REQUIRES_GRADER))


@solver
def require_grader() -> Solver:
    """Raise unless the ``grader`` model role is bound.

    An unbound role makes ``get_model(role="grader")`` fall back to the model under test, which would then grade
    itself. ``grade()`` asks for the role with ``required=True``, but only once the sample's answer has been generated;
    as the first solver step, this makes a missing ``[judge]`` fail before any generation.

    It fails the run only when ``fail_on_error`` makes the error fatal: with ``fail_on_error = false`` every sample
    would error and be scored as the task scores errored samples. The runner therefore also checks, before
    ``eval_set``, that a task with ``REQUIRES_GRADER`` in its metadata has a ``[judge]``; this solver covers the runs
    that skip the runner (``inspect eval``).
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:  # noqa: ARG001 -- the Solver protocol passes it
        get_model(role="grader", required=True)
        return state

    return solve


async def grade[T](
    messages: list[ChatMessage],
    parse: Callable[[str], T | None],
    reminder: str | None,
    config: GenerateConfig | None = None,
    attempts: int = GRADER_ATTEMPTS,
) -> tuple[T | None, ModelOutput, int]:
    """Ask the ``grader`` role until ``parse`` accepts its reply.

    After a reply ``parse`` rejects, the next call either goes on with the conversation (the unparseable reply, then
    ``reminder``) or, with no ``reminder``, sends ``messages`` again as they are. The grader runs at temperature 0, so
    a resent prompt most likely gets the same reply; a task resends only to follow a reference grader that does.
    Either way the prompt in ``messages`` is sent unchanged.

    A reply that carries an ``error`` (an error the provider turned into an output, e.g. a context-length rejection)
    ends the calls: the same request would fail the same way. A request that raises is not caught here.

    Args:
        messages: The grading prompt.
        parse: Turns a reply into a grade, or None when the reply is not one.
        reminder: The message sent after a reply ``parse`` rejects; None resends ``messages`` alone.
        config: The generation config of the grader's calls; None keeps the role's own.
        attempts: The grader calls made at most.

    Returns:
        ``(parsed, last output, attempts made)``; ``parsed`` is None when no reply could be parsed. The output gives
        the grader's ``stop_reason`` and ``error``.
    """
    if attempts < 1:
        msg = f"attempts must be at least 1, not {attempts}"
        raise ValueError(msg)
    grader = get_model(role="grader", required=True)
    messages = list(messages)
    attempt = 0
    while True:
        attempt += 1
        result = await grader.generate(messages, config=config or GenerateConfig())
        if (parsed := parse(result.completion)) is not None:
            return parsed, result, attempt
        if result.error or attempt >= attempts:
            return None, result, attempt
        if reminder is not None:
            messages += [result.message, ChatMessageUser(content=reminder)]

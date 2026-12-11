# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""Grading with the ``grader`` model role (the ``[judge]`` endpoint), for the tasks a judge grades."""

from collections.abc import Callable

from inspect_ai.model import ChatMessage, ChatMessageUser, GenerateConfig, get_model
from inspect_ai.solver import Generate, Solver, TaskState, solver

GRADER_ATTEMPTS = 3


@solver
def require_grader() -> Solver:
    """Raise unless the ``grader`` model role is bound.

    An unbound role makes ``get_model(role="grader")`` fall back to the model under test, which would then grade
    itself. ``grade()`` asks for the role with ``required=True``, but only once the sample's answer has been generated;
    as the first solver step, this makes a missing ``[judge]`` fail before any generation.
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
) -> tuple[T | None, str, int]:
    """Ask the ``grader`` role until ``parse`` accepts its reply.

    After a reply ``parse`` rejects, the next call either goes on with the conversation (the unparseable reply, then
    ``reminder``) or, with no ``reminder``, sends ``messages`` again as they are. The grader runs at temperature 0, so
    a resent prompt most likely gets the same reply; a task resends only to follow a reference grader that does.
    Either way the prompt in ``messages`` is sent unchanged.

    Args:
        messages: The grading prompt.
        parse: Turns a reply into a grade, or None when the reply is not one.
        reminder: The message sent after a reply ``parse`` rejects; None resends ``messages`` alone.
        config: The generation config of the grader's calls; None keeps the role's own.
        attempts: The grader calls made at most.

    Returns:
        ``(parsed, last reply, attempts made)``; ``parsed`` is None when no reply could be parsed.
    """
    grader = get_model(role="grader", required=True)
    messages = list(messages)
    completion = ""
    for attempt in range(1, attempts + 1):
        result = await grader.generate(messages, config=config or GenerateConfig())
        completion = result.completion
        if (parsed := parse(completion)) is not None:
            return parsed, completion, attempt
        if reminder is not None:
            messages += [result.message, ChatMessageUser(content=reminder)]
    return None, completion, attempts

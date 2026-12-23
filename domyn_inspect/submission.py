# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""A tool-using agent of which only the submitted answer is graded, for the tasks a judge grades."""

from collections.abc import Sequence

from inspect_ai.agent import Agent, AgentPrompt, AgentState, AgentSubmit, agent, react
from inspect_ai.log import transcript
from inspect_ai.model import ModelOutput
from inspect_ai.tool import Tool, tool
from inspect_ai.util import store

# Store key: whether the sample's agent called submit(). Kept in the log with the sample.
SUBMITTED_STORE_KEY = "domyn_inspect/submitted"
# Store key: the answer it passed to submit(), None until then.
ANSWER_STORE_KEY = "domyn_inspect/submitted_answer"


@agent
def submitting_agent(instructions: str, tools: Sequence[Tool], *, grade_last_turn: bool = False) -> Agent:
    """Inspect's ``react()`` agent, whose output is what it passes to ``submit()``, or empty if it never calls it.

    ``react()`` alone leaves its last turn as the output when a limit (messages, tokens, time, context window) or
    repeated refusals stop it first. That turn is a thought on the way, such as "probably Paris, let me verify", which
    a judge can take for an answer. With an empty output the judge finds no answer, so the sample is incorrect.

    Args:
        instructions: The agent's instructions, which should tell it to call ``submit()``.
        tools: The agent's tools, ``submit()`` aside.
        grade_last_turn: Without a submission, leave the last turn as the output, as ``react()`` does. For tasks whose
            models often write their final answer without calling ``submit()``.
    """
    inner = react(
        prompt=AgentPrompt(instructions=instructions),
        tools=tools,
        submit=AgentSubmit(tool=_submit(), answer_only=True),
        truncation="auto",
    )

    async def execute(state: AgentState) -> AgentState:
        store().set(SUBMITTED_STORE_KEY, value=False)
        store().set(ANSWER_STORE_KEY, None)
        try:
            return await inner(state)
        finally:
            # also when a limit's exception goes through: the sample is still scored, on this state
            answer = store().get(ANSWER_STORE_KEY)
            if answer is None:
                graded = "graded on its last turn" if grade_last_turn else "graded as giving no answer"
                transcript().info(f"The agent stopped without calling submit(): {graded}.")
                if grade_last_turn:
                    answer = state.output.completion
            # react() records the answer after the turn's tool results: a limit they reach stops it before that
            if state.output.completion != (answer or ""):
                last = state.output
                # no choices when it stopped before its first turn
                stop_reason = last.stop_reason if last.choices else "stop"
                state.output = ModelOutput.from_content(last.model, answer or "", stop_reason=stop_reason)

    return execute


@tool(name="submit")
def _submit() -> Tool:
    async def execute(answer: str) -> str:
        """Submit an answer for evaluation.

        Args:
            answer: Submitted answer.
        """
        if not store().get(SUBMITTED_STORE_KEY):  # of two calls in a turn, react() takes the first
            store().set(SUBMITTED_STORE_KEY, value=True)
            store().set(ANSWER_STORE_KEY, answer)
        return answer

    return execute

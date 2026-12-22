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


@agent
def submitting_agent(instructions: str, tools: Sequence[Tool]) -> Agent:
    """Inspect's ``react()`` agent, whose output is what it passes to ``submit()``, or empty if it never calls it.

    ``react()`` alone leaves its last turn as the output when a limit (messages, tokens, time, context window) or
    repeated refusals stop it first. That turn is a thought on the way, such as "probably Paris, let me verify", which
    a judge can take for an answer. With an empty output the judge finds no answer, so the sample is incorrect.

    Args:
        instructions: The agent's instructions, which should tell it to call ``submit()``.
        tools: The agent's tools, ``submit()`` aside.
    """
    inner = react(
        prompt=AgentPrompt(instructions=instructions),
        tools=tools,
        submit=AgentSubmit(tool=_submit(), answer_only=True),
        truncation="auto",
    )

    async def execute(state: AgentState) -> AgentState:
        store().set(SUBMITTED_STORE_KEY, value=False)
        try:
            return await inner(state)
        finally:
            # also when a limit's exception goes through: the sample is still scored, on this state
            if not store().get(SUBMITTED_STORE_KEY):
                transcript().info("The agent stopped without calling submit(): graded as giving no answer.")
                last = state.output
                state.output = ModelOutput.from_content(last.model, "", stop_reason=last.stop_reason)

    return execute


@tool(name="submit")
def _submit() -> Tool:
    async def execute(answer: str) -> str:
        """Submit an answer for evaluation.

        Args:
            answer: Submitted answer.
        """
        store().set(SUBMITTED_STORE_KEY, value=True)
        return answer

    return execute

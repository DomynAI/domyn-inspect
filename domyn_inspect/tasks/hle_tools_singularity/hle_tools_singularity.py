# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""Humanity's Last Exam with tools, in CAIS's "Evaluating HLE-Diamond with tools" setting (see README.md).

A sample goes through:

1. :func:`load_dataset`: the question, as upstream ``inspect_evals/hle`` maps it (HLE-Diamond adds its
   ``partition``). With a tool, the HLE answer format moves from the system message to the agent's instructions.
2. ``require_grader``: fails before any generation if the ``grader`` role (the ``[judge]`` endpoint) is unbound.
3. The answer: inspect's ``react()`` agent, which ends by calling ``submit()``, with
   - ``code``: ``bash`` and ``python`` in a Singularity sandbox without network, its image built by ``prepare.py``;
   - ``web``: ``web_search`` and ``web_fetch`` (``domyn_inspect.tools.web``) behind CAIS's blocklist
     (``blocklist.py``). They run in the eval process, not in the sandbox.

   With neither tool, one generation instead: ``hle_single_judge``, the no-tools baseline.
4. The score: upstream's regex judge on the ``grader`` role; hle/accuracy, hle/stderr, hle/cerr and hle/unscored.
"""

from pathlib import Path
from typing import Any, Literal

from inspect_ai import Epochs, Task, task
from inspect_ai.agent import AgentPrompt, AgentSubmit, as_solver, react
from inspect_ai.dataset import Dataset, Sample, hf_dataset
from inspect_ai.model import ChatMessageSystem, GenerateConfig
from inspect_ai.solver import generate
from inspect_ai.tool import Tool, bash, python
from inspect_ai.util import SandboxEnvironmentSpec
from inspect_evals.hle.dataset import get_hle_dataset, record_to_sample
from inspect_evals.hle.hle import EVAL_VERSION
from inspect_evals.hle.metrics import CAIS_DATASET_SIZE, accuracy, attempt_preserving_mean, cerr, stderr, unscored
from inspect_evals.hle.prompts import SYSTEM_MESSAGES
from inspect_evals.hle.run_config import default_run_config
from inspect_evals.hle.scorers import regex_judge
from inspect_evals.utils.metric_spec import with_metrics

from domyn_inspect.grader import GRADER_ATTEMPTS, REQUIRES_GRADER, require_grader
from domyn_inspect.sandboxes.singularity.config import SingularitySandboxConfig
from domyn_inspect.tools.web import check_web_access, remember_question, web_fetch, web_search

from .blocklist import CaisPolicy, load_blocklist
from .prepare import default_sif_path, prepare

DIAMOND_DATASET_PATH = "cais/hle-diamond"
DIAMOND_DATASET_REVISION = "04eeb7efa7e3e4f83a00cbd5ce436a38fd5dda23"
BLOCK_SOURCE = "hle_tools_singularity/blocklist"

TOOLS_INSTRUCTIONS = """{tools} Use the tools as you see fit to answer the question.

When you are done, call `submit()` with your final response, in this format:

{answer_format}"""

CODE_INSTRUCTIONS = """You have a sandboxed Linux shell (`bash`) and Python 3.11 (`python`) with common scientific \
libraries. The sandbox has no internet access."""

WEB_INSTRUCTIONS = "You can search the web with `web_search` and read a page or PDF with `web_fetch`."


@task(name="inspect_evals/hle_tools_singularity")
def hle_tools_singularity(
    code: bool = True,  # noqa: FBT002
    web: bool = False,  # noqa: FBT002
    message_limit: int = 100,
    tool_timeout: int = 300,
    verbatim_span_words: int = 8,
    dataset: Literal["diamond", "hle"] = "diamond",
    include_multi_modal: bool = False,  # noqa: FBT002
    only_hle_verified_gold: bool = False,  # noqa: FBT002
    max_search_results: int = 20,
    max_fetch_chars: int = 60_000,
    sif: str | None = None,
) -> Task:
    """HLE answered by a tool-using agent, or, with neither tool, by the model alone.

    Args:
        code: Give the agent ``bash`` and ``python`` in the sandbox.
        web: Give the agent ``web_search`` and ``web_fetch``.
        message_limit: Messages per sample, the agent's turn budget.
        tool_timeout: Seconds per bash/python call, per search and per page fetched, redirects included.
        verbatim_span_words: web_search refuses a query sharing this many consecutive words with the question.
        dataset: ``diamond`` (cais/hle-diamond, 1,000 questions) or ``hle`` (cais/hle, as upstream loads it).
        include_multi_modal: Keep the questions that come with an image.
        only_hle_verified_gold: ``hle`` only: restrict to HLE-Verified's gold subset.
        max_search_results: Results per web_search call, before filtering (CAIS: at most 20).
        max_fetch_chars: web_fetch output cap, in characters (CAIS: 60,000).
        sif: Sandbox image, built there if missing; defaults to ``hle_tools_python3.11.16.sif`` in domyn-inspect's
            image cache.
    """
    samples = load_dataset(
        dataset, include_multi_modal=include_multi_modal, only_hle_verified_gold=only_hle_verified_gold
    )
    scorer = regex_judge(
        template="regex_judge_template",
        instructions="regex_judge_instructions",
        grader_role="grader",
        max_grader_attempts=GRADER_ATTEMPTS,
    )
    common: dict[str, Any] = {
        "dataset": samples,
        "scorer": with_metrics(scorer, [accuracy(), stderr(), cerr(), unscored()]),
        "epochs": Epochs(1, attempt_preserving_mean()),
        "version": EVAL_VERSION.comparability_version,
        "metadata": {**EVAL_VERSION.to_metadata(), REQUIRES_GRADER: True},
    }

    if not (code or web):
        # the no-tools baseline: hle_single_judge's solver and generate config
        run_config = default_run_config()
        return Task(
            solver=[require_grader(), generate(**run_config.get("solver", {}).get("args", {}))],
            config=GenerateConfig(**run_config.get("generate_config", {})),
            **common,
        )

    tools: list[Tool] = []
    instructions: list[str] = []
    sandbox = None
    if code:
        # built here when missing: domyn-eval's prefetch creates the task on the login node, with internet
        sif_path = prepare(Path(sif) if sif else default_sif_path())
        tools += [bash(timeout=tool_timeout), python(timeout=tool_timeout)]
        instructions.append(CODE_INSTRUCTIONS)
        sandbox = SandboxEnvironmentSpec(
            "singularity", SingularitySandboxConfig(sif=str(sif_path), working_dir="/tmp", allow_internet=False)
        )
    if web:
        policy = CaisPolicy(load_blocklist(), verbatim_span_words)
        tools += [
            web_search(max_search_results, tool_timeout, policy, BLOCK_SOURCE),
            web_fetch(max_fetch_chars, tool_timeout, policy, BLOCK_SOURCE),
        ]
        instructions.append(WEB_INSTRUCTIONS)
        # a run without web access would score the agent's workarounds: fail now, on the node that runs the eval
        check_web_access(tool_timeout)

    # the answer format goes to the agent's instructions (upstream's default system message, system_mc); one system
    # message keeps chat templates happy
    for sample in samples:
        if not isinstance(sample.input, str):
            sample.input = [m for m in sample.input if not isinstance(m, ChatMessageSystem)]
    agent = react(
        prompt=AgentPrompt(
            instructions=TOOLS_INSTRUCTIONS.format(
                tools=" ".join(instructions), answer_format=SYSTEM_MESSAGES["system_mc"]
            )
        ),
        tools=tools,
        submit=AgentSubmit(answer_only=True),
        truncation="auto",
    )
    return Task(
        solver=[require_grader(), remember_question(), as_solver(agent)],
        sandbox=sandbox,
        message_limit=message_limit,
        # bytes; inspect's 16 KiB default would cut web_fetch well below max_fetch_chars (UTF-8: <= 4 bytes/char)
        config=GenerateConfig(max_tool_output=4 * max_fetch_chars + 1024),
        **common,
    )


def load_dataset(
    dataset: Literal["diamond", "hle"], *, include_multi_modal: bool, only_hle_verified_gold: bool
) -> Dataset:
    """cais/hle as upstream loads it, or cais/hle-diamond mapped the same way, plus its ``partition``."""
    if dataset == "diamond" and only_hle_verified_gold:
        msg = "only_hle_verified_gold applies to dataset='hle' only"
        raise ValueError(msg)
    if dataset == "hle":
        return get_hle_dataset(include_multi_modal=include_multi_modal, only_hle_verified_gold=only_hle_verified_gold)
    samples = hf_dataset(
        path=DIAMOND_DATASET_PATH,
        split="test",
        sample_fields=diamond_record_to_sample,
        revision=DIAMOND_DATASET_REVISION,
    )
    if not include_multi_modal:
        samples = samples.filter(lambda s: s.metadata is not None and s.metadata["has_image"] is False)
    # upstream's metrics read the dataset size from every sample
    for sample in samples:
        sample.metadata = {**(sample.metadata or {}), CAIS_DATASET_SIZE: len(samples)}
    return samples


def diamond_record_to_sample(record: dict[str, Any]) -> Sample:
    """A cais/hle-diamond record mapped as upstream maps a cais/hle one, plus its ``partition``."""
    sample = record_to_sample(record)
    sample.metadata = {**(sample.metadata or {}), "partition": record["partition"]}
    return sample

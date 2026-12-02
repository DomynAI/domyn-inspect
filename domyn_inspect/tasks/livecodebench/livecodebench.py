# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
import re
import tomllib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import anyio
from inspect_ai import Task, task, task_with
from inspect_ai._util.registry import registry_info, registry_params, set_registry_info, set_registry_params
from inspect_ai.dataset import Sample
from inspect_ai.scorer import Score, Scorer, Target
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import SandboxEnvironmentSpec
from inspect_evals.utils.load_dataset import _get_cached_path
from inspect_harbor import harbor as harbor_base  # pyright: ignore[reportPrivateImportUsage]  -- public, no __all__

from domyn_inspect.sandboxes.singularity import images
from domyn_inspect.sandboxes.singularity.config import SingularitySandboxConfig
from domyn_inspect.sandboxes.singularity.environment import SandboxCmdTimeoutError

from .build_dataset import DATASET_VERSION_KEY, LCB_VERSIONS, TEST_CASE_TIMEOUT_ENV
from .build_dataset import build_dataset as build_lcb_dataset

logger = logging.getLogger(__name__)

# The standard path LiveCodeBench tasks expect the solution at.  The
# instruction.md for each task typically says where to write the file; for
# the vast majority of LCB tasks this is /home/user/solution.py.
DEFAULT_SOLUTION_PATH = "/app/solution.py"


def _extract_code(text: str) -> str:
    """Extract the code as official LiveCodeBench does (``lcb_runner/utils/extraction_utils.py:extract_code``).

    The lines between the last two lines containing ```, so a model that revises its answer is graded on its final
    block. Empty when there are fewer than two such lines (an empty solution is written, and the sample scores 0).
    """
    lines = text.split("\n")
    fences = [i for i, line in enumerate(lines) if "```" in line]
    if len(fences) < 2:
        return ""
    return "\n".join(lines[fences[-2] + 1 : fences[-1]])


def release_to_versions(release: str) -> list[str]:
    """The dataset versions in ``release``, named as LiveCodeBench's ``version_tag``.

    ``release_latest`` is every version, ``release_vN`` the cumulative v1..vN, and ``v5_v6`` just the versions listed
    (see https://huggingface.co/datasets/livecodebench/code_generation_lite).

    Raises:
        ValueError: If ``release`` is none of these, or names a version the dataset does not have.
    """
    if release == "release_latest":
        return list(LCB_VERSIONS)
    if match := re.fullmatch(r"release_v(\d+)", release):
        versions = [f"v{v}" for v in range(1, int(match.group(1)) + 1)]
    elif re.fullmatch(r"v\d+(?:_v\d+)*", release):
        versions = release.split("_")
    else:
        msg = f"invalid release {release!r}: expected release_latest, release_vN, or versions like v5_v6"
        raise ValueError(msg)
    # release_v0 gives no version at all
    if (unknown := [v for v in versions if v not in LCB_VERSIONS]) or not versions:
        msg = f"release {release!r} names versions the dataset does not have: {unknown} (known: {list(LCB_VERSIONS)})"
        raise ValueError(msg)
    return versions


def filter_samples(dataset_path: str, release: str, start_date: str | None, end_date: str | None) -> list[str] | None:
    """Filter samples in the livecodebench dataset found at `dataset_path`, based on the provided input arguments.

    Returns the names of the task directories in ``dataset_path`` to evaluate, or None to evaluate them all.

    Filters by each task's ``task.toml`` metadata, written when the dataset is built.

    Args:
        dataset_path: The built dataset, one task directory per problem.
        release: The versions to evaluate; see :func:`release_to_versions`.
        start_date: If set, only problems from this date on (``YYYY-MM-DD``).
        end_date: If set, only problems up to this date (``YYYY-MM-DD``).

    Raises:
        ValueError: If ``release`` or a date is invalid, or no problem matches: an empty list would make inspect_harbor
            evaluate every task, not none.
    """
    allowed_versions = release_to_versions(release)
    if set(allowed_versions) == set(LCB_VERSIONS) and start_date is None and end_date is None:
        # all samples must be retained
        return None

    starting_date = datetime.strptime(start_date, "%Y-%m-%d") if start_date is not None else None
    ending_date = datetime.strptime(end_date, "%Y-%m-%d") if end_date is not None else None

    included_samples = []
    # iterate over all samples in dataset_path and copy in `included_samples` the IDs of the samples
    # to be retained according to the filtering criteria
    for f in Path(dataset_path).iterdir():
        task_toml = f / "task.toml"
        # Not a task: a stray directory, or a task left half-written (create_task_dir removes those it fails on)
        if f.is_dir() and task_toml.is_file():
            with task_toml.open("rb") as task_t:
                j = tomllib.load(task_t)["metadata"]
                contest_date = datetime.fromisoformat(j["contest_date"])
                include_sample = True
                if starting_date is not None and starting_date > contest_date:
                    include_sample = False
                if ending_date is not None and ending_date < contest_date:
                    include_sample = False
                if j[DATASET_VERSION_KEY] not in allowed_versions:
                    include_sample = False
                if include_sample:
                    included_samples.append(f.name)

    if not included_samples:
        msg = f"no LiveCodeBench problem matches release={release!r}, start_date={start_date!r}, end_date={end_date!r}"
        raise ValueError(msg)
    return included_samples


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------


@solver
def livecodebench_generate(
    solution_path: str | None = None,
) -> Solver:
    """Single-shot generate() solver for LiveCodeBench tasks.

    Args:
        solution_path: Where to write the extracted code in the sandbox.
            ``None`` (the default) auto-detects from the task instruction,
            falling back to ``/home/user/solution.py``.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # 2. Single generate() call — no tool loop
        state = await generate(state)

        # 3. Extract code from the model's response
        # With no code, still write an (empty) solution: test.sh exits before writing a reward when solution.py is
        # missing, which errors the sample instead of failing it
        completion = state.output.completion
        if not completion:
            logger.warning("Model returned empty completion")
            code = ""
        else:
            code = _extract_code(completion)
            if not code:
                logger.warning("Could not extract code from model response")

        # 4. Determine where to write the solution
        target_path = solution_path or DEFAULT_SOLUTION_PATH
        logger.info("Writing solution to sandbox path: %s", target_path)

        # 5. Write the code to the sandbox
        from inspect_ai.util import sandbox as get_sandbox

        # Ensure parent directory exists
        parent_dir = "/".join(target_path.rsplit("/", 1)[:-1])
        if parent_dir:
            await get_sandbox().exec(["mkdir", "-p", parent_dir])

        await get_sandbox().write_file(target_path, code)

        # Make it executable (some verifiers may run it directly)
        await get_sandbox().exec(["chmod", "+x", target_path])

        logger.info("Wrote %d bytes of code to %s", len(code.encode()), target_path)

        return state

    return solve


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------
def timeout_harbor_scorer(inner: Scorer) -> Scorer:
    """Wrap the original harbor scorer to mark as failed samples whose evaluation exceeds the timeout."""

    async def score(state: TaskState, target: Target) -> Score | None:
        try:
            return await inner(state, target)
        except TimeoutError as e:
            # check if the timeout happened inside the sandbox
            if SandboxCmdTimeoutError.is_sandbox_cmd_timeout_error(e):
                # if so, the sample is marked as failed rather than raising a generic error
                # that would yield a retry and might lead to a failure of the entire evaluation
                logger.warning(
                    "Timeout error for epoch %d of sample %s: %s. Sample will be scored incorrectly.",
                    state.epoch,
                    state.sample_id,
                    SandboxCmdTimeoutError.msg(e),
                )
                return Score(
                    value=0,
                    answer="FAIL",
                    explanation=f"Timeout error for epoch {state.epoch} of sample {state.sample_id}: "
                    f"{SandboxCmdTimeoutError.msg(e)}. Solution: {state.output.completion}.",
                )
            raise

    # Same name, metrics and params as inner, so results see no difference
    set_registry_info(score, registry_info(inner))
    set_registry_params(score, registry_params(inner))
    return score


def custom_timeout(sample: Sample, test_case_timeout: int) -> None:
    """Set the sample's time limits: ``test_case_timeout`` seconds per test case, and a total budget for the verifier.

    The per-test limit reaches the patched ``final_test.py`` (see ``build_dataset.limit_each_test_case``) through the
    verifier's environment, which inspect_harbor's scorer takes from the ``verifier_env`` metadata; a test that runs
    over it fails. The verifier as a whole gets ``(test_case_timeout + 3) * num_tests + 5`` seconds, capped at 300,
    with ``num_tests`` from the task.toml metadata counted when the dataset is built. That total is only an upper bound,
    so a stuck verifier cannot hold its sandbox for long: the 3 s per test leave room for each test's own overhead
    (e.g. starting a process for a stdin test), so that a solution whose every test passes in time is not failed by it.
    A verifier that runs out of it scores the sample 0 (see :func:`timeout_harbor_scorer`).
    """
    max_timeout = 300  # seconds
    assert sample.metadata is not None
    num_tests = sample.metadata["harbor_config"]["metadata"]["num_tests"]
    # Merged into whatever the task's [verifier.env] already sets
    sample.metadata["verifier_env"] = {
        **sample.metadata.get("verifier_env", {}),
        TEST_CASE_TIMEOUT_ENV: str(test_case_timeout),
    }
    # A total for all the tests, capped so that a problem with many tests cannot hold its sandbox for long
    sample.metadata["verifier_timeout_sec"] = min(
        (test_case_timeout + 3) * num_tests + 5,  # 3 s per test and 5 s in all for overhead
        max_timeout,
    )


def _ensure_built_sync(def_file: Path, sif_path: Path | None = None) -> Path:
    """``images.ensure_built`` from sync code, such as a ``@task`` built inside a running event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:  # no loop running: run one here
        return anyio.run(images.ensure_built, def_file, sif_path)
    # A loop is running (e.g. `inspect eval`): run ours in a thread, which waits for the build
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(anyio.run, images.ensure_built, def_file, sif_path).result()


DEF_FILE = Path(__file__).resolve().parent / "livecodebench.def"


@task(name="inspect_evals/livecodebench")
def livecodebench(
    *,
    sif_path: str | None = None,
    test_case_timeout: int = 6,
    release: str = "release_latest",
    start_date: str | None = None,
    end_date: str | None = None,
) -> Task:
    """LiveCodeBench, ported to inspect through inspect_harbor tasks.

    The task uses a single-turn solver rather than inspect_harbor's agent solver, and follows Artificial Analysis'
    prompt formatting methodology.

    Args:
        sif_path: Path of the Singularity container the scorer runs solutions in; built from ``livecodebench.def``
            if no up-to-date image is there.
        test_case_timeout: Seconds allowed to each test case of a solution, stdin or functional; one that runs over
            fails. The default, 6, is official LiveCodeBench's. A problem's verifier also gets an upper bound of
            ``(test_case_timeout + 3) * num_tests + 5`` seconds in all, capped at 300 (see :func:`custom_timeout`).
        release: The LiveCodeBench release (e.g. ``release_v5``) or versions (e.g. ``v5_v6``) to evaluate.
        start_date: Only evaluate problems from this date on (``YYYY-MM-DD``).
        end_date: Only evaluate problems up to this date (``YYYY-MM-DD``).
    """
    dataset_path = _get_cached_path(
        "livecodebench",
        "https://huggingface.co/datasets/livecodebench/code_generation_lite",
        tag="code-generation-lite",
    )

    build_lcb_dataset(dataset_path)

    container_path = _ensure_built_sync(DEF_FILE, Path(sif_path) if sif_path else None)

    task_names = filter_samples(dataset_path, release, start_date, end_date)
    if task_names is None:
        task = harbor_base(path=dataset_path)
    else:
        task = harbor_base(path=dataset_path, dataset_task_names=task_names)

    # modify the task
    task = task_with(
        task,
        solver=livecodebench_generate(),
        scorer=[timeout_harbor_scorer(s) for s in task.scorer or []],
        sandbox=SandboxEnvironmentSpec(
            "singularity",
            config=SingularitySandboxConfig(
                sif=str(container_path),
                copy_out=("/app",),  # Make the solution path writable
                overlay_size_mb=1024,  # Provide a writable overlay for the sandbox
            ),
        ),
        score_on_error=True,
    )

    for sample in task.dataset:
        sample.sandbox = task.sandbox
        custom_timeout(sample, test_case_timeout)

    return task

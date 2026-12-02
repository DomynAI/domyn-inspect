"""livecodebench (custom/livecodebench/): a model failure (no code, too slow) is scored 0 instead of erroring."""

from __future__ import annotations

import base64
import importlib
import json
import os
import pickle
import subprocess
import sys
import time
import tomllib
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from inspect_ai._util.registry import registry_info
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput
from inspect_ai.scorer import Score, Target, accuracy, scorer
from inspect_ai.solver import TaskState

from domyn_inspect.sandboxes.singularity.environment import SandboxCmdTimeoutError
from domyn_inspect.tasks.livecodebench import build_dataset as build

# By module path: the package re-exports the @task as `livecodebench`, which shadows the module of the same name
lcb = importlib.import_module("domyn_inspect.tasks.livecodebench.livecodebench")


def _state(completion: str) -> TaskState:
    state = TaskState(model="m", sample_id=1, epoch=1, input="q", messages=[])
    state.output = ModelOutput.from_content("m", completion)
    return state


class _RecordingSandbox:
    def __init__(self) -> None:
        self.files: dict[str, str] = {}

    async def exec(self, cmd, **kwargs):  # noqa: ARG002
        return None

    async def write_file(self, path: str, contents: str) -> None:
        self.files[path] = contents


@pytest.mark.anyio
@pytest.mark.parametrize("completion", ["", "I ran out of ideas, no code block here."])
async def test_solution_written_even_without_code(monkeypatch, completion):
    # test.sh exits before writing a reward when solution.py is missing
    sbx = _RecordingSandbox()
    monkeypatch.setattr("inspect_ai.util.sandbox", lambda: sbx)

    async def generate(state, **kwargs):  # noqa: ARG001
        return state

    await lcb.livecodebench_generate()(_state(completion), generate)
    assert sbx.files == {lcb.DEFAULT_SOLUTION_PATH: ""}


@scorer(metrics=[accuracy()])
def _inner(raises: bool):
    async def score(state, target):  # noqa: ARG001
        if raises:
            msg = "Command timed out after 180 seconds"
            raise SandboxCmdTimeoutError(msg)
        return Score(value=1.0, answer="PASS")

    return score


@pytest.mark.anyio
async def test_verifier_timeout_scores_zero():
    score = await lcb.timeout_harbor_scorer(_inner(raises=True))(_state(""), Target(""))
    assert score.value == 0.0
    assert score.answer == "FAIL"


@pytest.mark.anyio
async def test_timeout_fails_passes_other_scores_through():
    inner = _inner(raises=False)
    wrapped = lcb.timeout_harbor_scorer(inner)
    assert (await wrapped(_state(""), Target(""))).value == 1.0
    assert registry_info(wrapped).name == registry_info(inner).name


def _run_loop(final_test_loop: str, outcomes: list[bool]) -> list[str]:
    """Run final_test.py's test loop (stdin tests only) over tests passing as in ``outcomes``; the tests that ran."""
    ran: list[str] = []
    code = (
        "def main(all_tests, ran):\n"
        "    def run_stdin_test_case(input_data, expected_output, test_name, solution_path):\n"
        "        ran.append(test_name)\n"
        "        return input_data\n"
        "    solution_path = None\n"
        "    passed = 0\n"
        "    for test_case in all_tests:\n"
        "        test_name, input_data, expected_output = test_case['test_name'], test_case['input'], None\n"
        "        if False:\n"
        "            pass\n"
        "        else:\n"
        f"{final_test_loop}"
        "    return passed\n"
    )
    namespace: dict = {}
    exec(code, namespace)
    namespace["main"]([{"test_name": f"t{i}", "input": ok} for i, ok in enumerate(outcomes)], ran)
    return ran


def test_final_test_stops_at_first_failure():
    assert _run_loop(build._TEST_LOOP_TAIL, [True, False, True]) == ["t0", "t1", "t2"]
    patched = build.stop_at_first_failure(build._TEST_LOOP_TAIL)
    assert _run_loop(patched, [True, False, True]) == ["t0", "t1"]
    assert _run_loop(patched, [True, True]) == ["t0", "t1"]


def test_stop_at_first_failure_is_idempotent_and_rejects_unknown_scripts():
    patched = build.stop_at_first_failure(build._TEST_LOOP_TAIL)
    assert build.stop_at_first_failure(patched) == patched
    with pytest.raises(ValueError, match="test loop not found"):
        build.stop_at_first_failure("print('a different final_test.py')\n")


# A stand-in for upstream final_test.py, built around the exact lines the patches replace: its functional tests call
# Solution().addTwo on solution.py next to it, as upstream's do, and its stdin tests are stubbed as passing.
_MINI_FINAL_TEST = (
    "import importlib.util\n"
    "import os\n"
    "import sys\n"
    "\n"
    f"{build._TIMEOUT_LINE}"
    "\n"
    "def run_functional_test_case(input_data, expected_output, test_name, solution_path, test_case=None):\n"
    "    try:\n"
    "        spec = importlib.util.spec_from_file_location('solution', solution_path)\n"
    "        solution = importlib.util.module_from_spec(spec)\n"
    "        spec.loader.exec_module(solution)\n"
    "        return solution.Solution().addTwo(*input_data) == expected_output\n"
    "    except Exception as e:\n"  # as upstream: any error fails the test, without stopping the run
    "        print(f'FAILED {test_name}: {e}', flush=True)\n"
    "        return False\n"
    "\n"
    "def run_stdin_test_case(input_data, expected_output, test_name, solution_path):\n"
    "    return True\n"
    "\n"
    "def main():\n"
    "    print(f'SUBPROCESS_TIMEOUT={SUBPROCESS_TIMEOUT}', flush=True)\n"
    "    solution_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'solution.py')\n"
    "    all_tests = [{'test_name': f't{i}', 'input': [i, 1], 'output': i + 1} for i in range(2)]\n"
    "    passed = 0\n"
    "    for test_case in all_tests:\n"
    "        test_name, input_data = test_case['test_name'], test_case['input']\n"
    "        expected_output = test_case['output']\n"
    "        if True:\n"
    f"{build._FUNCTIONAL_CALL}"
    "            test_case['_passed'] = test_passed\n"
    "            if test_passed:\n"
    "                passed += 1\n"
    "        else:\n"
    f"{build._TEST_LOOP_TAIL}"
    "    sys.exit(0 if passed == len(all_tests) else 1)\n"
    "\n"
    "main()\n"
)


def _run_final_test(tmp_path: Path, solution: str, timeout: float | None) -> tuple[int, str, float]:
    """Run the patched stand-in on ``solution`` in a subprocess: (exit code, output, seconds taken)."""
    script = build.limit_each_test_case(build.stop_at_first_failure(_MINI_FINAL_TEST))
    (tmp_path / "final_test.py").write_text(script)
    (tmp_path / "solution.py").write_text(solution)
    env = {k: v for k, v in os.environ.items() if k != build.TEST_CASE_TIMEOUT_ENV}
    if timeout is not None:
        env[build.TEST_CASE_TIMEOUT_ENV] = str(timeout)
    started = time.monotonic()
    result = subprocess.run(
        [sys.executable, str(tmp_path / "final_test.py")],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    return result.returncode, result.stdout + result.stderr, time.monotonic() - started


_ADD_TWO = "class Solution:\n    def addTwo(self, a, b):\n{body}\n"


@pytest.mark.parametrize(
    "body",
    [
        pytest.param("        while True:\n            pass", id="infinite-loop"),
        pytest.param(
            "        try:\n            while True:\n                pass\n"
            "        except Exception:\n            return a + b",
            id="swallows-exceptions",
        ),
    ],
)
def test_functional_test_over_the_limit_fails_in_time(tmp_path, body):
    """As official LiveCodeBench: a functional test is cut at its limit, even by a solution catching Exception."""
    returncode, output, seconds = _run_final_test(tmp_path, _ADD_TWO.format(body=body), timeout=0.5)
    assert returncode == 1, output
    assert "FAILED t0: Timed out after 0.5 seconds" in output
    assert seconds < 30, "the run must stop at the first timed-out test, not hang"


def test_functional_test_hanging_at_import_fails_in_time(tmp_path):
    solution = "import time\ntime.sleep(60)\n" + _ADD_TWO.format(body="        return a + b")
    returncode, output, seconds = _run_final_test(tmp_path, solution, timeout=0.5)
    assert returncode == 1, output
    assert "Timed out after 0.5 seconds" in output
    assert seconds < 30


def test_functional_tests_within_the_limit_pass(tmp_path):
    returncode, output, _ = _run_final_test(tmp_path, _ADD_TWO.format(body="        return a + b"), timeout=5)
    assert returncode == 0, output


@pytest.mark.parametrize(("timeout", "expected"), [(6, "6.0"), (None, "30.0")])
def test_subprocess_timeout_comes_from_the_environment(tmp_path, timeout, expected):
    """Stdin tests' limit: the variable when set, upstream's 30 s otherwise."""
    _, output, _ = _run_final_test(tmp_path, _ADD_TWO.format(body="        return a + b"), timeout=timeout)
    assert f"SUBPROCESS_TIMEOUT={expected}" in output


def test_limit_each_test_case_is_idempotent_and_rejects_unknown_scripts():
    patched = build.limit_each_test_case(_MINI_FINAL_TEST)
    assert build.limit_each_test_case(patched) == patched
    with pytest.raises(ValueError, match="upstream changed"):
        build.limit_each_test_case("print('a different final_test.py')\n")
    # Only one of the two lines: still an error, not a half-patched script
    with pytest.raises(ValueError, match="run_functional_test_case"):
        build.limit_each_test_case(build._TIMEOUT_LINE)


def test_custom_timeout_total_budget_is_not_capped():
    """Uncapped, as official LiveCodeBench: a problem with many tests gets room for every one of them."""
    sample = Sample(input="", metadata={"harbor_config": {"metadata": {"num_tests": 100}}})
    lcb.custom_timeout(sample, test_case_timeout=6)
    assert sample.metadata is not None
    assert sample.metadata["verifier_timeout_sec"] == (6 + 3) * 100 + 5


def test_custom_timeout_passes_the_per_test_limit_to_the_verifier():
    sample = Sample(
        input="", metadata={"harbor_config": {"metadata": {"num_tests": 4}}, "verifier_env": {"KEEP": "me"}}
    )
    lcb.custom_timeout(sample, test_case_timeout=6)
    assert sample.metadata is not None
    assert sample.metadata["verifier_env"] == {"KEEP": "me", build.TEST_CASE_TIMEOUT_ENV: "6"}
    assert sample.metadata["verifier_timeout_sec"] == (6 + 3) * 4 + 5


def _lcb_sample(question_id: str, contest_date: str, version: str, n_private: int) -> dict:
    private = json.dumps([{"input": str(i), "output": str(i), "testtype": "stdin"} for i in range(n_private)])
    return {
        "question_id": question_id,
        "question_title": "t",
        "question_content": "q",
        "platform": "atcoder",
        "contest_id": "c",
        "contest_date": contest_date,
        "difficulty": "easy",
        "starter_code": "",
        "public_test_cases": json.dumps([{"input": "p", "output": "p", "testtype": "stdin"}]),
        "private_test_cases": base64.b64encode(zlib.compress(pickle.dumps(private))).decode(),
        "metadata": {build.DATASET_VERSION_KEY: version},
    }


def test_task_toml_metadata_drives_filtering_and_verifier_timeout(tmp_path):
    """Samples are filtered and timed from task.toml, without decoding the large tests/config.json."""
    build.create_task_dir(_lcb_sample("abc1", "2023-05-01T00:00:00", "v1", n_private=3), tmp_path, {})
    build.create_task_dir(_lcb_sample("abc2", "2025-02-01T00:00:00", "v6", n_private=1), tmp_path, {})
    (tmp_path / build.BUILD_MARKER).write_text(build.BUILD_STAMP)

    with Path(tmp_path / "abc1" / "task.toml").open("rb") as f:
        metadata = tomllib.load(f)["metadata"]
    assert metadata["num_tests"] == 4
    assert sorted(lcb.filter_samples(str(tmp_path), "release_v1", None, None)) == ["abc1"]
    assert lcb.filter_samples(str(tmp_path), "release_v6", None, None) is None  # all samples, unfiltered
    assert sorted(lcb.filter_samples(str(tmp_path), "v6", None, None)) == ["abc2"]
    assert sorted(lcb.filter_samples(str(tmp_path), "release_v6", "2024-01-01", None)) == ["abc2"]

    sample = Sample(input="", metadata={"harbor_config": {"metadata": metadata}})
    lcb.custom_timeout(sample, test_case_timeout=6)
    assert sample.metadata["verifier_timeout_sec"] == (6 + 3) * 4 + 5


@pytest.mark.parametrize(
    ("release", "versions"),
    [
        ("release_latest", ["v1", "v2", "v3", "v4", "v5", "v6"]),
        ("release_v6", ["v1", "v2", "v3", "v4", "v5", "v6"]),
        ("release_v2", ["v1", "v2"]),
        ("v5_v6", ["v5", "v6"]),
        ("v3", ["v3"]),
    ],
)
def test_release_to_versions(release, versions):
    assert lcb.release_to_versions(release) == versions


@pytest.mark.parametrize(
    "release",
    ["release_v7", "release_v0", "v0", "v5_v9", "foo_release_v3", "release_v3_bar", "v5,v6", "release_v5 ", ""],
)
def test_invalid_release_raises_rather_than_falling_back(tmp_path, release):
    """A typo must not silently run another set of problems."""
    with pytest.raises(ValueError, match="release"):
        lcb.release_to_versions(release)
    with pytest.raises(ValueError, match="release"):
        lcb.filter_samples(str(tmp_path), release, None, None)


@pytest.mark.parametrize(
    ("release", "start_date", "end_date"),
    [
        ("release_v1", "2024-01-01", None),  # abc1 is v1, but from 2023
        ("v6", None, "2024-01-01"),  # abc2 is v6, but from 2025
        ("release_latest", "2025-01-01", "2024-01-01"),  # start after end
        ("v3", None, None),  # no v3 problem built
    ],
)
def test_no_match_raises_rather_than_evaluating_everything(tmp_path, release, start_date, end_date):
    """inspect_harbor reads an empty dataset_task_names as no filter: it must never be passed one."""
    build.create_task_dir(_lcb_sample("abc1", "2023-05-01T00:00:00", "v1", n_private=1), tmp_path, {})
    build.create_task_dir(_lcb_sample("abc2", "2025-02-01T00:00:00", "v6", n_private=1), tmp_path, {})
    with pytest.raises(ValueError, match="no LiveCodeBench problem matches"):
        lcb.filter_samples(str(tmp_path), release, start_date, end_date)


def _bad_data_sample(question_id: str) -> dict:
    """A sample whose private tests decode neither as JSON nor as base64+zlib+pickle: fails after instruction.md."""
    return {**_lcb_sample(question_id, "2024-01-01T00:00:00", "v1", n_private=1), "private_test_cases": "not-a-blob!"}


def test_failed_task_dir_is_removed_bad_data(tmp_path):
    """A sample failing halfway (instruction.md already written) leaves no task directory behind."""
    with pytest.raises(Exception):  # noqa: B017, PT011 -- whichever decode error the bad blob raises
        build.create_task_dir(_bad_data_sample("bad1"), tmp_path, {})
    assert not (tmp_path / "bad1").exists()


def test_failed_task_dir_is_removed_failed_write(tmp_path):
    """A write failing after task.toml and config.json leaves no task directory either."""
    # "tests" already exists as a directory when the shared files are written: writing it as a file fails
    with pytest.raises(IsADirectoryError):
        build.create_task_dir(_lcb_sample("bad2", "2024-01-01T00:00:00", "v1", n_private=1), tmp_path, {"tests": "x"})
    assert not (tmp_path / "bad2").exists()


def test_build_with_a_bad_sample_fails_unstamped_and_leaves_it_unlisted(tmp_path, monkeypatch):
    """A build missing a problem is not marked done, so the next run redoes it rather than evaluate fewer problems.

    The failing problem's half-written directory is removed, so it is never listed by filter_samples either.
    """
    monkeypatch.setattr(build, "_load_shared_files", dict)
    good = _lcb_sample("good1", "2024-01-01T00:00:00", "v1", n_private=1)
    monkeypatch.setattr(build, "load_lcb_dataset", lambda: [_bad_data_sample("bad1"), good])

    with pytest.raises(RuntimeError, match=r"1 LiveCodeBench problem\(s\) could not be built \(bad1\)"):
        build.build_dataset(tmp_path)

    assert not (tmp_path / build.BUILD_MARKER).exists()
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_dir()) == ["good1"]
    assert lcb.filter_samples(str(tmp_path), "release_v1", None, None) == ["good1"]


def test_concurrent_builds_of_one_dataset_happen_once(tmp_path, monkeypatch):
    """Jobs sharing the cache: one builds under the lock, the others wait, re-check the stamp and reuse its build."""
    built = []

    def slow_load() -> list[dict]:
        built.append(1)
        time.sleep(0.2)  # long enough for the other threads to reach the lock
        return [_lcb_sample("a", "2024-01-01T00:00:00", "v1", n_private=1)]

    monkeypatch.setattr(build, "_load_shared_files", dict)
    monkeypatch.setattr(build, "load_lcb_dataset", slow_load)
    output_dir = tmp_path / "lcb"

    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in [pool.submit(build.build_dataset, output_dir) for _ in range(4)]:
            future.result()

    assert built == [1], f"expected one build, got {len(built)}"
    assert (output_dir / build.BUILD_MARKER).read_text() == build.BUILD_STAMP
    assert (output_dir / "a" / "task.toml").is_file()


def test_shared_files_are_fetched_from_the_pinned_hub_version(monkeypatch):
    """Not `latest`, which moves with every new revision; and with a timeout, so a stalled hub cannot hang a build."""
    requests = pytest.importorskip("requests")
    final_test = _MINI_FINAL_TEST  # holds every line the final_test.py patches look for
    calls = []

    class _Response:
        def __init__(self, url: str) -> None:
            self.text = final_test if url.endswith("final_test.py") else "x"

        def raise_for_status(self) -> None:
            pass

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return _Response(url)

    monkeypatch.setattr(requests, "get", fake_get)
    shared = build._load_shared_files()

    assert build.HARBOR_SHARED_TASK_REF.startswith("sha256:")
    assert len(calls) == len(shared) == 4
    for url, kwargs in calls:
        assert f"/abc377_g/{build.HARBOR_SHARED_TASK_REF}/files/" in url
        assert "/latest/" not in url
        assert kwargs.get("timeout")


def test_build_stamp_changes_with_every_pinned_source():
    """Changing the dataset revision or the Harbor version must rebuild existing caches."""
    assert f"rev={build.LCB_DATASET_REVISION}" in build.BUILD_STAMP
    assert f"harbor={build.HARBOR_SHARED_TASK_REF}" in build.BUILD_STAMP


def test_config_json_metadata_is_a_json_string_with_func_name(tmp_path):
    """final_test.py reads func_name with json.loads(config["metadata"]): a dict there fails silently."""
    sample = _lcb_sample("lc1", "2024-01-01T00:00:00", "v1", n_private=1)
    sample["metadata"] = {"func_name": "countPaths", build.DATASET_VERSION_KEY: "v1"}
    build.create_task_dir(sample, tmp_path, {})

    config = json.loads((tmp_path / "lc1" / "tests" / "config.json").read_text())
    assert isinstance(config["metadata"], str)
    assert json.loads(config["metadata"]) == {"func_name": "countPaths", build.DATASET_VERSION_KEY: "v1"}


def test_filter_samples_skips_directories_without_task_toml(tmp_path):
    build.create_task_dir(_lcb_sample("abc1", "2023-05-01T00:00:00", "v1", n_private=1), tmp_path, {})
    (tmp_path / "stray" / "tests").mkdir(parents=True)  # e.g. a task left half-written
    assert lcb.filter_samples(str(tmp_path), "release_v1", None, None) == ["abc1"]


def test_build_dataset_reuses_only_a_cache_with_the_current_stamp(tmp_path, monkeypatch):
    built = []
    monkeypatch.setattr(build, "_load_shared_files", dict)
    monkeypatch.setattr(build, "load_lcb_dataset", lambda: built.append(1) or [_lcb_sample("a", "2024-01-01", "v1", 1)])

    (tmp_path / "stale_task").mkdir()  # an older cache, without a stamp
    build.build_dataset(tmp_path)
    assert built == [1]
    assert (tmp_path / build.BUILD_MARKER).read_text() == build.BUILD_STAMP

    build.build_dataset(tmp_path)
    assert built == [1]

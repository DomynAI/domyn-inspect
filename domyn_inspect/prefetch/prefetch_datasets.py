# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""Download the datasets the tasks in a tasks TOML need, so they can run without internet access.

Each task is built once online, which caches its dataset, then again in a subprocess with the Hugging Face offline
flags set, as on a node without internet access. Before the online build, the tasks in ``NLTK_ASSETS`` also
download the NLTK data their scorers need; building those scorers checks it is present, so the offline pass fails if
any is missing. Exits 1 if any task fails to build in either pass. Other assets a task fetches
while it runs, rather than when it is built, are not downloaded.

Usage:
    python -m domyn_inspect.prefetch.prefetch_datasets --tasks tasks.toml
"""

from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys

from domyn_inspect.config import load_tasks_config

OFFLINE_FLAGS = ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE")


# Tasks whose scorers check for NLTK data, and the module defining its NLTK_DATA_DIR and NLTK_PACKAGES
NLTK_ASSETS = {
    "inspect_evals/ifbench": "domyn_inspect.tasks.ifbench.ifbench",
    "inspect_evals/ifbench_pass_k": "domyn_inspect.tasks.ifbench.ifbench",
    "inspect_evals/livebench_offline": "domyn_inspect.tasks.livebench_offline.scorer",
}


def download_assets(toml_path: str) -> None:
    """Download the NLTK data of the tasks in ``toml_path``, once per module."""
    from domyn_inspect.prefetch import nltk_data

    tasks = {entry.task for entry in load_tasks_config(toml_path).tasks}
    for name in {NLTK_ASSETS[t] for t in tasks if t in NLTK_ASSETS}:
        module = importlib.import_module(name)
        nltk_data.download(module.NLTK_DATA_DIR, module.NLTK_PACKAGES)


def build_tasks(toml_path: str) -> list[tuple[str, str]]:
    """Build every task in ``toml_path``, which caches its dataset; return ``(task, error)`` for those that fail."""
    # Imported here, after the offline flags are set: the Hugging Face libraries read them at import
    from inspect_ai._eval.registry import task_create

    import domyn_inspect.sandboxes  # noqa: F401
    import domyn_inspect.tasks  # noqa: F401  registers the tasks

    # Some tasks call get_model() while being built
    os.environ.setdefault("INSPECT_EVAL_MODEL", "mockllm/model")
    failures = []
    for entry in load_tasks_config(toml_path).tasks:
        try:
            task_create(entry.task, **entry.task_args)
        except Exception as exc:  # noqa: BLE001
            failures.append((entry.task, f"{type(exc).__name__}: {exc}"))
            print(f"  [error] {entry.task}: {exc}")
        else:
            print(f"  [ok] {entry.task}")
    return failures


def _report(failures: list[tuple[str, str]], where: str) -> None:
    print(f"\n{len(failures)} task(s) failed to build {where}:", file=sys.stderr)
    for name, error in failures:
        print(f"  - {name}: {error}", file=sys.stderr)


def _run_prefetch(toml_path: str, *, offline: bool = False) -> int:
    """Build the tasks with the Hugging Face offline flags set to ``offline``, restoring the caller's flags after.

    Restored so that calling ``prefetch(..., offline=True)`` in a process that keeps running (e.g. a test) does not
    leave it, and its later subprocesses, offline.
    """
    saved = {flag: os.environ.get(flag) for flag in OFFLINE_FLAGS}
    os.environ.update(dict.fromkeys(OFFLINE_FLAGS, str(int(offline))))
    if not offline:
        download_assets(toml_path)
    print(f"Building the tasks in {toml_path} {'offline' if offline else 'online'}:")
    try:
        if failures := build_tasks(toml_path):
            _report(failures, "offline: their datasets are missing from the cache" if offline else "online")
            return 1
        return 0
    finally:
        for flag, value in saved.items():
            if value is None:
                os.environ.pop(flag, None)
            else:
                os.environ[flag] = value


def prefetch(toml_path: str, *, offline: bool = False) -> int:
    """Build the task in ``toml_path`` in online or offline mode, depending on the input flag, and return the exit code.

    If the tasks are built online, also check them offline in a subprocess.
    """
    retcode = _run_prefetch(toml_path, offline=offline)
    if offline or retcode > 0:
        return retcode

    print("\nChecking the same tasks build offline:", flush=True)
    command = [sys.executable, "-m", "domyn_inspect.prefetch.prefetch_datasets", "--tasks", toml_path, "--offline"]
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", required=True, help="The tasks TOML whose datasets to download.")
    parser.add_argument("--offline", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    sys.exit(prefetch(args.tasks, offline=args.offline))

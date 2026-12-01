# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""NLTK data a task's scorer needs, downloaded by the prefetch and only checked for when the scorer is built.

``nltk.download`` fails quietly on an offline node, and the scorer would then error on the samples that need the
data, scoring the task over fewer samples; so scorers call ``check`` (never downloads, raises if anything is missing)
and ``python -m domyn_inspect.prefetch.prefetch_datasets --tasks`` calls ``download`` beforehand.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import nltk

# NLTK's own search path (NLTK_DATA, ~/nltk_data, system dirs), before any task appends its data dir
_DEFAULT_PATHS = list(nltk.data.path)


def _add_to_path(data_dir: Path) -> str:
    path = str(data_dir.resolve())
    if path not in nltk.data.path:
        nltk.data.path.append(path)
    return path


def missing(data_dir: Path, packages: Mapping[str, str]) -> list[str]:
    """The ``packages`` (name -> resource path) in neither ``data_dir`` nor NLTK's default locations.

    Other tasks' data dirs, which they put on ``nltk.data.path`` in this process (e.g. the prefetch of a TOML with
    both IFBench and LiveBench), are not searched: they would not be there in a run of this task alone.
    """
    paths = [str(data_dir.resolve()), *_DEFAULT_PATHS]
    absent = []
    for pkg, resource in packages.items():
        try:
            nltk.data.find(resource, paths=paths)
        except LookupError:
            absent.append(pkg)
    return absent


def download(data_dir: Path, packages: Mapping[str, str]) -> None:
    """Download the missing ``packages`` into ``data_dir``; needs internet access."""
    path = _add_to_path(data_dir)
    for pkg in missing(data_dir, packages):
        nltk.download(pkg, download_dir=path, quiet=True)


def check(data_dir: Path, packages: Mapping[str, str], owner: str) -> None:
    """Put ``data_dir`` on NLTK's path and raise if any of ``packages`` is still missing; never downloads."""
    path = _add_to_path(data_dir)
    if absent := missing(data_dir, packages):
        msg = (
            f"{owner}'s NLTK data is missing ({', '.join(absent)}). On a node with internet access, run "
            f"`python -m domyn_inspect.prefetch.prefetch_datasets --tasks <tasks.toml>` or "
            f"`python -m nltk.downloader -d {path} {' '.join(absent)}`."
        )
        raise RuntimeError(msg)

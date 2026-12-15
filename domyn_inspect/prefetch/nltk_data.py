# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""NLTK data a task's scorer needs, downloaded by the prefetch and only checked for when the scorer is built.

``nltk.download`` fails quietly on an offline node, and the scorer would then error on the samples that need the
data, scoring the task over fewer samples; so scorers call ``check`` (never downloads, raises if anything is missing)
and ``python -m domyn_inspect.prefetch.prefetch_datasets --tasks`` calls ``download`` beforehand.

The data lives where NLTK itself looks: the ``NLTK_DATA`` directories, else ``~/nltk_data``, a private copy per user.
NLTK refuses to read a directory another account owns or can write to (``nltk.pathsec``), so don't point
``NLTK_DATA`` at a shared one; if it is, ``check`` passes on NLTK's report of which directories it refused and why.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

import nltk


def missing(packages: Mapping[str, str]) -> dict[str, LookupError]:
    """NLTK's lookup error for each of ``packages`` (name -> resource path) it can't find on its search path."""
    errors = {}
    for pkg, resource in packages.items():
        try:
            nltk.data.find(resource)
        except LookupError as exc:
            errors[pkg] = exc
    return errors


def _download_dir() -> str | None:
    """The first ``NLTK_DATA`` directory, or None for NLTK's default (``~/nltk_data``).

    Given explicitly because ``nltk.download`` skips an ``NLTK_DATA`` directory that doesn't exist yet.
    """
    entries = [d for d in os.environ.get("NLTK_DATA", "").split(os.pathsep) if d]
    return str(Path(entries[0]).expanduser()) if entries else None


def download(packages: Mapping[str, str]) -> None:
    """Download the missing ``packages`` (name -> resource path); needs internet access."""
    download_dir = _download_dir()
    for pkg in missing(packages):
        nltk.download(pkg, download_dir=download_dir, quiet=True)


def check(packages: Mapping[str, str], owner: str) -> None:
    """Raise if NLTK can't find any of ``packages`` (name -> resource path); never downloads."""
    if errors := missing(packages):
        first, error = next(iter(errors.items()))
        msg = (
            f"{owner}'s NLTK data is not available ({', '.join(errors)}). If it was never downloaded, run "
            f"`python -m domyn_inspect.prefetch.prefetch_datasets --tasks <tasks.toml>` on a node with internet "
            f"access. NLTK's report for {first}:\n{error}"
        )
        raise RuntimeError(msg)

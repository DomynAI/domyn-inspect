# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""NLTK data a task's scorer needs, downloaded by the prefetch and only checked for when the scorer is built.

``nltk.download`` fails quietly on an offline node, and the scorer would then error on the samples that need the
data, scoring the task over fewer samples; so scorers call ``check`` (never downloads, raises if anything is missing)
and ``python -m domyn_inspect.prefetch.prefetch_datasets --tasks`` calls ``download`` beforehand.

Data lives where NLTK looks: ``NLTK_DATA`` (create the directory first, private to you), else ``~/nltk_data``.
"""

from __future__ import annotations

from collections.abc import Mapping

import nltk


def download(packages: Mapping[str, str]) -> None:
    """Download the ``packages`` (name -> resource path) NLTK can't find; needs internet access."""
    for pkg, resource in packages.items():
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(pkg, quiet=True, raise_on_error=True)


def check(packages: Mapping[str, str], owner: str) -> None:
    """Raise NLTK's ``LookupError`` if it can't find any of ``packages`` (name -> resource path); never downloads."""
    for resource in packages.values():
        try:
            nltk.data.find(resource)
        except LookupError as exc:
            exc.add_note(
                f"{owner}'s NLTK data is not available. If it was never downloaded, run "
                "`python -m domyn_inspect.prefetch.prefetch_datasets --tasks <tasks.toml>` on a node with internet "
                "access."
            )
            raise

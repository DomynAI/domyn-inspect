# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""NLTK data a task's scorer needs, downloaded by the prefetch and only checked for when the scorer is built.

``nltk.download`` fails quietly on an offline node, and the scorer would then error on the samples that need the
data, scoring the task over fewer samples; so scorers call ``check`` (never downloads, raises if anything is missing)
and ``python -m domyn_inspect.prefetch.prefetch_datasets --tasks`` calls ``download`` beforehand.
"""

from __future__ import annotations

import importlib
import os
import stat
from collections.abc import Iterable, Mapping
from pathlib import Path

import nltk

# NLTK's own search path (NLTK_DATA, ~/nltk_data, system dirs), before any task appends its data dir
_DEFAULT_PATHS = list(nltk.data.path)


def _refuses_shared_dirs() -> bool:
    """Whether this NLTK refuses data directories other accounts can write to (``nltk.pathsec``, from 3.10)."""
    try:
        return bool(importlib.import_module("nltk.pathsec").ENFORCE) and os.name == "posix"
    except (ImportError, AttributeError):
        return False


def _shared(directory: Path) -> bool:
    """Whether NLTK will not read data from ``directory``.

    That is, as ``nltk.pathsec`` judges it: owned by another account than this one or root, or writable by its group
    or by others.
    """
    st = directory.stat()
    return st.st_uid not in (os.geteuid(), 0) or bool(st.st_mode & (stat.S_IWGRP | stat.S_IWOTH))


def _refused_dir(data_dir: Path, resources: Iterable[str]) -> Path | None:
    """The first directory NLTK refuses on the way from ``data_dir`` to each resource in it, or None.

    NLTK then reports the resource as not found, as if it had never been downloaded.
    """
    if not _refuses_shared_dirs():
        return None
    candidates = [data_dir]
    for resource in resources:
        directory = data_dir
        for part in Path(resource).parts:
            directory /= part
            candidates.append(directory)
    return next((d for d in candidates if d.is_dir() and _shared(d)), None)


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
    """Put ``data_dir`` on NLTK's path and raise if any of ``packages`` is still missing; never downloads.

    Data NLTK refuses to read, in a directory another account owns or can write to (e.g. a cache shared by a team),
    is reported as such: downloading it again would not help.
    """
    path = _add_to_path(data_dir)
    if absent := missing(data_dir, packages):
        if refused := _refused_dir(Path(path), [packages[pkg] for pkg in absent]):
            msg = (
                f"{owner}'s NLTK data ({', '.join(absent)}) cannot be read: NLTK refuses {refused}, as another "
                f"account owns it or can write to it. If it is yours, run `chmod -R go-w {refused}`; otherwise set "
                f"INSPECT_EVALS_CACHE_DIR to a directory of your own and prefetch again."
            )
            raise RuntimeError(msg)
        msg = (
            f"{owner}'s NLTK data is missing ({', '.join(absent)}). On a node with internet access, run "
            f"`python -m domyn_inspect.prefetch.prefetch_datasets --tasks <tasks.toml>` or "
            f"`python -m nltk.downloader -d {path} {' '.join(absent)}`."
        )
        raise RuntimeError(msg)

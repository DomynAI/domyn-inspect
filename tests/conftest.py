"""Shared pytest fixtures for the domyn-inspect test suite.

Run from the domyn-inspect directory::

    cd suites/domyn-inspect
    .venv/bin/python -m pytest tests -q
"""

from __future__ import annotations

import pytest


@pytest.fixture
def anyio_backend() -> str:
    """Run ``@pytest.mark.anyio`` tests on asyncio only (via anyio's own plugin)."""
    return "asyncio"


@pytest.fixture(scope="session", autouse=True)
def _nltk_resources() -> None:
    """Download the NLTK data the IFBench and LiveBench scorers check for, as the prefetch does (no-op if present).

    The scorers never download it themselves, so on a fresh machine (e.g. CI) building them would raise. A failed
    download is left for those tests to report, so the rest of the suite still runs offline.
    """
    import contextlib
    import importlib

    from domyn_inspect.prefetch import nltk_data
    from domyn_inspect.prefetch.prefetch_datasets import NLTK_ASSETS

    for name in set(NLTK_ASSETS.values()):
        module = importlib.import_module(name)
        with contextlib.suppress(ValueError):  # raised by nltk.download, which also prints it
            nltk_data.download(module.NLTK_PACKAGES)


@pytest.fixture
def fake_nltk(monkeypatch):
    """NLTK finding only the packages in ``present``; ``download`` records the package and makes it present.

    Returns ``(present, downloads)``: the set of package names to edit, and the list of downloaded packages.
    """
    from domyn_inspect.prefetch import nltk_data

    present: set[str] = set()
    downloads: list[str] = []

    def find(resource):
        if resource.rsplit("/", 1)[-1] not in present:  # a resource path ends in its package's name
            raise LookupError(resource)

    def download(pkg, **_):
        downloads.append(pkg)
        present.add(pkg)
        return True

    monkeypatch.setattr(nltk_data.nltk.data, "find", find)
    monkeypatch.setattr(nltk_data.nltk, "download", download)
    return present, downloads

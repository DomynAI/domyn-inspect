"""``nltk_data``: ``check`` raises NLTK's own report with a prefetch hint, ``download`` raises if it fails."""

from __future__ import annotations

import os

import pytest

from domyn_inspect.prefetch import nltk_data

_PACKAGES = {"tiny": "corpora/tiny"}

# NLTK's own warning on each directory it refuses, which a test sets up on purpose
pytestmark = pytest.mark.filterwarnings("ignore:NLTK will not read data from:RuntimeWarning")


@pytest.fixture
def search_path(monkeypatch, tmp_path):
    """NLTK searching only a private, empty ``tmp_path / "nltk_data"``, returned."""
    data_dir = tmp_path / "nltk_data"
    data_dir.mkdir(mode=0o755)
    monkeypatch.setattr(nltk_data.nltk.data, "path", [str(data_dir)])
    return data_dir


def test_check_passes_on_nltks_report_of_missing_data(search_path):
    with pytest.raises(LookupError) as info:
        nltk_data.check(_PACKAGES, "IFBench")

    assert str(search_path) in str(info.value)  # NLTK's "Searched in"
    (note,) = info.value.__notes__
    assert note.startswith("IFBench's NLTK data is not available")
    assert "prefetch_datasets --tasks" in note


def test_check_finds_data_in_the_search_path(search_path):
    (search_path / "corpora" / "tiny").mkdir(parents=True)
    nltk_data.check(_PACKAGES, "IFBench")


@pytest.mark.skipif(os.name != "posix", reason="NLTK refuses shared directories on POSIX only")
def test_check_passes_on_nltks_refusal_of_a_shared_dir(search_path):
    corpora = search_path / "corpora"
    (corpora / "tiny").mkdir(parents=True)
    corpora.chmod(0o775)  # a team cache: group-writable

    with pytest.raises(LookupError) as info:
        nltk_data.check(_PACKAGES, "IFBench")

    assert f"chmod go-w '{corpora}'" in str(info.value)


def test_download_raises_if_nltk_fails_to_download(search_path, monkeypatch):  # noqa: ARG001  so nothing is found
    """By default nltk.download only prints the error and returns False."""
    error = nltk_data.nltk.downloader.ErrorMessage("tiny", "no internet")
    monkeypatch.setattr(nltk_data.nltk.downloader.Downloader, "incr_download", lambda *_, **__: iter([error]))

    with pytest.raises(ValueError, match="no internet"):
        nltk_data.download(_PACKAGES)

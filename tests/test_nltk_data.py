"""``nltk_data``: ``check`` passes on NLTK's own report, ``download`` writes where NLTK_DATA says."""

from __future__ import annotations

import os
from pathlib import Path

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
    with pytest.raises(RuntimeError) as info:
        nltk_data.check(_PACKAGES, "IFBench")

    message = str(info.value)
    assert message.startswith("IFBench's NLTK data is not available (tiny)")
    assert "prefetch_datasets --tasks" in message
    assert str(search_path) in message  # NLTK's "Searched in"


def test_check_finds_data_in_the_search_path(search_path):
    (search_path / "corpora" / "tiny").mkdir(parents=True)
    nltk_data.check(_PACKAGES, "IFBench")


@pytest.mark.skipif(os.name != "posix", reason="NLTK refuses shared directories on POSIX only")
def test_check_passes_on_nltks_refusal_of_a_shared_dir(search_path):
    corpora = search_path / "corpora"
    (corpora / "tiny").mkdir(parents=True)
    corpora.chmod(0o775)  # a team cache: group-writable

    with pytest.raises(RuntimeError) as info:
        nltk_data.check(_PACKAGES, "IFBench")

    assert f"chmod go-w '{corpora}'" in str(info.value)


@pytest.mark.parametrize(
    ("nltk_data_env", "expected"),
    [("~/first" + os.pathsep + "/second", str(Path("~/first").expanduser())), (None, None)],
)
def test_download_writes_to_the_first_nltk_data_dir_else_nltks_default(
    search_path,  # noqa: ARG001  so nothing is found
    monkeypatch,
    nltk_data_env,
    expected,
):
    if nltk_data_env is None:
        monkeypatch.delenv("NLTK_DATA", raising=False)
    else:
        monkeypatch.setenv("NLTK_DATA", nltk_data_env)
    calls = []
    monkeypatch.setattr(nltk_data.nltk, "download", lambda pkg, download_dir, **_: calls.append((pkg, download_dir)))

    nltk_data.download(_PACKAGES)

    assert calls == [("tiny", expected)]

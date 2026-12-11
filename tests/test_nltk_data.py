"""``nltk_data.check`` tells data NLTK refuses to read from data that was never downloaded."""

from __future__ import annotations

import os

import pytest

from domyn_inspect.prefetch import nltk_data

# Found nowhere, so check always gets past NLTK's lookup to its own diagnosis
_PACKAGES = {"no_such_package": "corpora/no_such_package"}

# NLTK's own warning on each directory it refuses, which these tests set up on purpose
pytestmark = pytest.mark.filterwarnings("ignore:NLTK will not read data from:RuntimeWarning")

posix_only = pytest.mark.skipif(os.name != "posix", reason="NLTK refuses shared directories on POSIX only")


@pytest.fixture(autouse=True)
def _own_search_path(monkeypatch):
    """check() adds its data dir to NLTK's search path: keep these refused tmp dirs off the other tests' path."""
    monkeypatch.setattr(nltk_data.nltk.data, "path", list(nltk_data.nltk.data.path))


@posix_only
def test_check_names_a_data_dir_others_can_write_to(tmp_path):
    data_dir = tmp_path / "nltk_data"
    (data_dir / "corpora").mkdir(parents=True)
    data_dir.chmod(0o775)  # a team cache: group-writable

    with pytest.raises(RuntimeError, match="cannot be read") as info:
        nltk_data.check(data_dir, _PACKAGES, "IFBench")

    message = str(info.value)
    assert f"chmod -R go-w {data_dir.resolve()}" in message
    assert "INSPECT_EVALS_CACHE_DIR" in message
    assert "missing" not in message


@posix_only
def test_check_names_a_shared_dir_below_the_data_dir(tmp_path):
    data_dir = tmp_path / "nltk_data"
    corpora = data_dir / "corpora"
    corpora.mkdir(parents=True)
    data_dir.chmod(0o755)
    corpora.chmod(0o777)

    with pytest.raises(RuntimeError, match=f"NLTK refuses {corpora.resolve()}"):
        nltk_data.check(data_dir, _PACKAGES, "IFBench")


def test_check_reports_private_data_as_missing(tmp_path):
    data_dir = tmp_path / "nltk_data"
    data_dir.mkdir()
    data_dir.chmod(0o755)

    with pytest.raises(RuntimeError, match=r"IFBench's NLTK data is missing \(no_such_package\)"):
        nltk_data.check(data_dir, _PACKAGES, "IFBench")


def test_check_reports_missing_data_when_nltk_does_not_refuse_shared_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(nltk_data, "_refuses_shared_dirs", lambda: False)
    data_dir = tmp_path / "nltk_data"
    data_dir.mkdir()
    data_dir.chmod(0o777)

    with pytest.raises(RuntimeError, match="is missing"):
        nltk_data.check(data_dir, _PACKAGES, "IFBench")

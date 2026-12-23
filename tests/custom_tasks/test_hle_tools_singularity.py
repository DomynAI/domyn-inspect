"""hle_tools_singularity (tasks/hle_tools_singularity/): CAIS blocklist, its web policy and task construction.

HTTP is mocked, and so are the dataset and the sandbox image. The web tools themselves are tested in tests/tools/.
"""

import asyncio
import importlib
from collections.abc import Awaitable
from typing import Any

import httpx
import pytest
from inspect_ai._util.registry import registry_lookup
from inspect_ai.dataset import MemoryDataset
from inspect_ai.model import ChatMessageSystem, ChatMessageUser
from inspect_ai.tool import ToolResult
from inspect_evals.hle.prompts import SYSTEM_MESSAGES

import domyn_inspect.tasks  # noqa: F401 -- registers every tasks/<task>/'s @task(s)
from domyn_inspect.grader import requires_grader
from domyn_inspect.sandboxes.singularity.config import SingularitySandboxConfig
from domyn_inspect.tasks.hle_tools_singularity import prepare
from domyn_inspect.tasks.hle_tools_singularity.blocklist import CaisPolicy, load_blocklist
from domyn_inspect.tasks.hle_tools_singularity.hle_tools_singularity import (
    BLOCK_SOURCE,
    diamond_record_to_sample,
    hle_tools_singularity,
)
from domyn_inspect.tools import web
from domyn_inspect.tools.web import Block

# the package exports the task function under the module's name, so get the module itself
hle_tools_module = importlib.import_module("domyn_inspect.tasks.hle_tools_singularity.hle_tools_singularity")
BLOCKLIST = load_blocklist()
POLICY = CaisPolicy(BLOCKLIST, 8)
TASK_ARGS: dict[str, Any] = {"message_limit": 50, "tool_timeout": 60, "verbatim_span_words": 8}
TEST_USER_AGENT = "hle-tools-test/1.0 (https://example.org)"


def _rule(block: Block | None) -> str:
    assert block is not None
    return block.rule


def _run(result: Awaitable[ToolResult]) -> str:
    """A tool call's output, which is text for both web tools."""
    output = asyncio.run(result)  # pyright: ignore[reportArgumentType] -- the call returns a coroutine
    assert isinstance(output, str)
    return output


def test_task_is_registered():
    assert registry_lookup("task", "inspect_evals/hle_tools_singularity") is not None


@pytest.mark.parametrize(
    ("url", "rule"),
    [
        ("https://huggingface.co/datasets/cais/hle", "domains"),
        ("https://www.HF.co/anything", "domains"),  # case, www and subdomain
        ("https://foo.huggingface.co/x", "domains"),
        ("https://www.scribd.com/document/866099862/x", "domains"),
        ("HTTPS://WWW.Nature.com/articles/s41586-025-09962-4?x=1", "url_prefixes"),  # case, scheme, www. ignored
        ("https://www.google.com/search?q=x", "serp_url_patterns"),
        ("https://html.duckduckgo.com/html?q=x", "serp_url_patterns"),
        ("https://example.com/humanitys-last-exam-answers", "url_patterns"),
        ("https://web.archive.org/web/2024/https://huggingface.co/datasets/x", "domains"),
        ("https://proxy.example/?u=https%3A%2F%2Fhf.co%2Fdatasets", "domains"),  # percent-decoded
        ("https://proxy.example/?u=https%253A%252F%252Fhf.co%252Fx", "domains"),  # twice encoded
        ("https://example.com/r?url=huggingface.co/x", "domains"),  # scheme-less query value
    ],
)
def test_blocked_urls(url, rule):
    assert _rule(BLOCKLIST.check_url(url)) == rule


@pytest.mark.parametrize(
    "url",
    [
        "https://en.wikipedia.org/wiki/Prime_number",
        "https://www.nature.com/articles/other",
        "https://nothuggingface.co/x",
    ],
)
def test_allowed_urls(url):
    assert BLOCKLIST.check_url(url) is None


def test_query_checks():
    question = "Let G be the smallest group such that every element squared is the identity; what is its order?"
    assert _rule(BLOCKLIST.check_query("site:huggingface.co group order", question, 8)) == "domains"
    assert _rule(BLOCKLIST.check_query("humanity's last exam group", question, 8)) == "url_patterns"
    span = "smallest group such that every element squared is the identity"
    assert _rule(BLOCKLIST.check_query(span, question, 8)) == "verbatim_question_span"
    assert BLOCKLIST.check_query(span, question, 20) is None
    assert BLOCKLIST.check_query("elementary abelian 2-group order", question, 8) is None


def test_case_sensitive_patterns():
    hex_id = "0123456789abcdef01234567"
    assert _rule(BLOCKLIST.check_page("", f"HLE item {hex_id}")) == "patterns_case_sensitive"
    assert BLOCKLIST.check_page("", f"hle item {hex_id}") is None


def test_answer_title_patterns():
    # matches only once the trailing site name is removed
    assert _rule(BLOCKLIST.check_result("https://example.com/x", "Daily crossword answers - Example", "")) == (
        "answer_title_patterns"
    )
    # allow-listed host: exempt from the title rule only
    assert BLOCKLIST.check_result("https://www.theguardian.com/x", "Crossword answers - The Guardian", "") is None
    assert _rule(BLOCKLIST.check_result("https://www.theguardian.com/x", "Humanity's Last Exam", "")) == "url_patterns"
    # snippet checked too
    assert _rule(BLOCKLIST.check_result("https://example.com", "ok", "from cais/hle on the hub")) == "url_patterns"


def test_policy_applies_the_span_length():
    question = "Let G be the smallest group such that every element squared is the identity; what is its order?"
    span = "smallest group such that every element squared is the identity"
    assert _rule(POLICY.check_query(span, question)) == "verbatim_question_span"
    assert CaisPolicy(BLOCKLIST, 20).check_query(span, question) is None


def test_policy_needs_the_question():
    with pytest.raises(RuntimeError, match="remember_question"):
        POLICY.check_query("group order", "")


@pytest.fixture
def http(monkeypatch):
    """Route the web tools' httpx clients to the returned dict, url -> httpx.Response."""
    routes: dict[str, httpx.Response] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        return routes[url.split("?")[0] if url.startswith(web.BRAVE_SEARCH_URL) else url]

    monkeypatch.setenv(web.USER_AGENT_ENV, TEST_USER_AGENT)
    monkeypatch.setenv(web.BRAVE_API_KEY_ENV, "test-key")

    async def public(_host: str) -> list[str]:
        return ["93.184.215.14"]

    async def inline(func, *args, **_kwargs):
        return func(*args)

    monkeypatch.setattr(web, "_search_pacer", web._SearchPacer())
    monkeypatch.setattr(web, "_resolve", public)
    monkeypatch.setattr(web, "_in_worker", inline)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        web.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw)
    )
    return routes


def test_fetch_behind_the_blocklist(http):
    tool = web.web_fetch(60_000, 5, POLICY, BLOCK_SOURCE)
    # blocked before any request: no route registered
    assert _run(tool("https://huggingface.co/datasets/cais/hle")) == web.BLOCKED_MESSAGE
    http["https://example.com/go"] = httpx.Response(302, headers={"location": "https://hf.co/datasets/cais/hle"})
    assert _run(tool("https://example.com/go")) == web.BLOCKED_MESSAGE
    http["https://example.com/leak"] = httpx.Response(200, text="Humanity's Last Exam key")
    assert _run(tool("https://example.com/leak")) == web.BLOCKED_MESSAGE


def test_search_behind_the_blocklist(http, monkeypatch):
    monkeypatch.setattr(web, "store", lambda: {web.QUESTION_STORE_KEY: "What is the order of the group?"})
    results = [
        {"url": "https://en.wikipedia.org/wiki/Group", "title": "Group", "description": "A set"},
        {"url": "https://huggingface.co/datasets/cais/hle", "title": "HLE", "description": "the dataset"},
        {"url": "https://example.com/blog", "title": "Humanity&#x27;s Last Exam: answers", "description": "a blog"},
        {"url": "https://example.com/hle", "title": "Notes", "description": "Humanity&rsquo;s Last Exam key"},
    ]
    http[web.BRAVE_SEARCH_URL] = httpx.Response(200, json={"web": {"results": results}})
    search = web.web_search(20, 5, CaisPolicy(BLOCKLIST, 6), BLOCK_SOURCE)
    assert _run(search("group theory")) == "1. Group\n   URL: https://en.wikipedia.org/wiki/Group\n   A set"
    assert _run(search("what is the order of the group")) == web.BLOCKED_MESSAGE


RECORD = {
    "id": "abc123",
    "question": "What is 2+2?",
    "image": "",
    "answer": "4",
    "answer_type": "exactMatch",
    "author_name": "x",
    "rationale": "",
    "raw_subject": "Math",
    "category": "Math",
    "partition": "reasoning",
}


def test_diamond_record_keeps_partition():
    sample = diamond_record_to_sample(RECORD)
    assert sample.metadata is not None
    assert sample.metadata["partition"] == "reasoning"
    assert sample.target == "4"
    assert sample.metadata["uid"] == "abc123"


@pytest.fixture
def fake_image_and_data(monkeypatch, tmp_path):
    sif = tmp_path / "hle.sif"
    sif.touch()
    monkeypatch.setattr(
        hle_tools_module,
        "load_dataset",
        lambda *_args, **_kwargs: MemoryDataset([diamond_record_to_sample(RECORD)]),
    )
    return sif


@pytest.mark.parametrize(("code", "web_tools"), [(True, False), (True, True), (False, True)])
def test_task_builds(fake_image_and_data, monkeypatch, code, web_tools):
    monkeypatch.setenv(web.BRAVE_API_KEY_ENV, "test-key")
    monkeypatch.setenv(web.USER_AGENT_ENV, TEST_USER_AGENT)
    checked = []
    monkeypatch.setattr(hle_tools_module, "check_web_access", checked.append)
    task = hle_tools_singularity(**TASK_ARGS, code=code, web=web_tools, sif=str(fake_image_and_data))
    (sample,) = task.dataset
    assert [type(m) for m in sample.input] == [ChatMessageUser]  # answer format moved to the agent's instructions
    assert task.message_limit == 50
    assert checked == ([TASK_ARGS["tool_timeout"]] if web_tools else [])
    if code:
        assert task.sandbox is not None
        assert task.sandbox.type == "singularity"
        assert task.sandbox.config == SingularitySandboxConfig(
            sif=str(fake_image_and_data), working_dir="/tmp", allow_internet=False
        )
    else:
        assert task.sandbox is None
    assert task.config.max_tool_output is None  # bash and python keep inspect's default cap
    assert requires_grader(task)


@pytest.mark.usefixtures("fake_image_and_data")
def test_no_tools_baseline():
    task = hle_tools_singularity(code=False, web=False)
    (sample,) = task.dataset
    assert isinstance(sample.input, list)
    assert [type(m) for m in sample.input] == [ChatMessageSystem, ChatMessageUser]  # as hle_single_judge
    assert sample.input[0].content == SYSTEM_MESSAGES["system_mc"]
    assert task.sandbox is None
    assert task.message_limit is None
    assert requires_grader(task)


def test_task_defaults(fake_image_and_data):
    task = hle_tools_singularity(sif=str(fake_image_and_data))
    assert task.message_limit == 100
    assert task.sandbox is not None


def test_verified_gold_is_hle_only():
    with pytest.raises(ValueError, match="only_hle_verified_gold"):
        hle_tools_module.load_dataset("diamond", include_multi_modal=False, only_hle_verified_gold=True)


@pytest.mark.usefixtures("fake_image_and_data")
def test_task_builds_missing_image(monkeypatch, tmp_path):
    built = []

    def build(sif_path):
        built.append(sif_path)
        sif_path.touch()
        return sif_path

    monkeypatch.setattr(prepare, "_build", build)
    sif = tmp_path / "cache" / "missing.sif"
    task = hle_tools_singularity(**TASK_ARGS, sif=str(sif))
    assert built == [sif]
    assert task.sandbox is not None
    # present now: not built again
    hle_tools_singularity(**TASK_ARGS, sif=str(sif))
    assert built == [sif]


def test_default_image_is_in_the_sif_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("INSPECT_SINGULARITY_SIF_DIR", str(tmp_path))
    assert prepare.default_sif_path() == tmp_path / prepare.SIF_NAME

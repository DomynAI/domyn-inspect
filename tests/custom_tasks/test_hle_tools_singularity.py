"""hle_tools_singularity (tasks/hle_tools_singularity/): CAIS blocklist and its web policy.

HTTP is mocked. The web tools themselves are tested in tests/tools/.
"""

import asyncio
from collections.abc import Awaitable

import httpx
import pytest
from inspect_ai.tool import ToolResult

from domyn_inspect.tasks.hle_tools_singularity.blocklist import CaisPolicy, load_blocklist
from domyn_inspect.tools import web
from domyn_inspect.tools.web import Block

BLOCKLIST = load_blocklist()
POLICY = CaisPolicy(BLOCKLIST, 8)
BLOCK_SOURCE = "hle_tools_singularity/blocklist"
TEST_USER_AGENT = "hle-tools-test/1.0 (https://example.org)"


def _rule(block: Block | None) -> str:
    assert block is not None
    return block.rule


def _run(result: Awaitable[ToolResult]) -> str:
    """A tool call's output, which is text for both web tools."""
    output = asyncio.run(result)  # pyright: ignore[reportArgumentType] -- the call returns a coroutine
    assert isinstance(output, str)
    return output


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


@pytest.fixture
def http(monkeypatch):
    """Route the web tools' httpx clients to the returned dict, url -> httpx.Response."""
    routes: dict[str, httpx.Response] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        return routes[url.split("?")[0] if url.startswith(web.BRAVE_SEARCH_URL) else url]

    monkeypatch.setenv(web.USER_AGENT_ENV, TEST_USER_AGENT)
    monkeypatch.setenv(web.BRAVE_API_KEY_ENV, "test-key")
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

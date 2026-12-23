"""domyn_inspect/tools/web.py: web_search, web_fetch, check_web_access and the WebPolicy hooks. HTTP is mocked."""

import asyncio
import subprocess
import sys
import time
from collections.abc import Awaitable

import httpx
import pytest
from inspect_ai.model import ChatMessageAssistant, execute_tools
from inspect_ai.tool import ToolCall, ToolDef, ToolError, ToolResult

from domyn_inspect.tools import web
from domyn_inspect.tools.web import Block

USER_AGENT = "web-tools-test/1.0 (https://example.org)"


class _Policy:
    """Blocks anything containing ``secret``, and queries that repeat the question."""

    def __init__(self):
        self.queries: list[tuple[str, str]] = []

    @staticmethod
    def _check(text: str) -> Block | None:
        return Block("test", "secret") if "secret" in text.lower() else None

    def check_query(self, query: str, question: str) -> Block | None:
        self.queries.append((query, question))
        if question and query.lower() == question.lower():
            return Block("question", "verbatim")
        return self._check(query)

    def check_result(self, url: str, title: str, snippet: str) -> Block | None:
        return self._check(url) or self._check(title) or self._check(snippet)

    def check_url(self, url: str) -> Block | None:
        return self._check(url)

    def check_page(self, title: str, markdown: str) -> Block | None:
        return self._check(title) or self._check(markdown)


def _run(result: Awaitable[ToolResult]) -> str:
    """A tool call's output, which is text for both web tools."""
    output = asyncio.run(result)  # pyright: ignore[reportArgumentType] -- the call returns a coroutine
    assert isinstance(output, str)
    return output


async def _public(host: str) -> list[str]:  # noqa: ARG001 -- _resolve's signature
    """In place of ``web._resolve``: no DNS lookup, every host is public."""
    return ["93.184.215.14"]


async def _inline(func, *args, **_kwargs):
    """In place of ``web._in_worker``: the conversion in this process, where a test can patch it."""
    return func(*args)


class _Routes(dict):
    """url -> httpx.Response to serve; ``user_agents``: url -> the User-Agent it was requested with."""

    user_agents: dict[str, str]


@pytest.fixture
def http(monkeypatch):
    """Route the web tools' httpx clients to the returned ``_Routes``."""
    routes = _Routes()
    routes.user_agents = {}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.startswith(web.BRAVE_SEARCH_URL):
            url = url.split("?")[0]
        routes.user_agents[url] = request.headers.get("user-agent")
        return routes[url]

    monkeypatch.setenv(web.USER_AGENT_ENV, USER_AGENT)
    monkeypatch.setenv(web.BRAVE_API_KEY_ENV, "test-key")
    monkeypatch.setattr(web, "_search_pacer", web._SearchPacer())
    monkeypatch.setattr(web, "_resolve", _public)
    monkeypatch.setattr(web, "_in_worker", _inline)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        web.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw)
    )
    return routes


def test_fetch_html_to_markdown_and_truncation(http):
    body = "<html><head><title>Primes</title></head><body><nav>menu</nav><main><h1>Primes</h1>"
    body += "<p>" + "two is prime. " * 100 + "</p><img src='x.png'></main></body></html>"
    http["https://example.com/p"] = httpx.Response(200, html=body)
    full = _run(web.web_fetch(100_000, 5)("https://example.com/p"))
    assert full.startswith("Title: Primes\nURL: https://example.com/p\n\n# Primes")
    assert "menu" not in full
    assert "x.png" not in full
    short = _run(web.web_fetch(200, 5)("https://example.com/p"))
    assert short.endswith("[... truncated at 200 characters]")
    assert len(short) < 260
    assert http.user_agents["https://example.com/p"] == USER_AGENT


def _fetch_body(http, body: str) -> str:
    """What web_fetch returns for a page with this body, after its Title and URL lines."""
    http["https://example.com/p"] = httpx.Response(200, html=f"<html><body>{body}</body></html>")
    return _run(web.web_fetch(60_000, 5)("https://example.com/p")).split("\n\n", 1)[1]


def test_fetch_keeps_a_page_wrapped_in_a_form(http):
    body = "<form id='aspnetForm'><input value='state'><select><option>Italy</option></select>"
    assert _fetch_body(http, body + "<p>The content</p><button>Go</button></form>") == "The content"


def test_fetch_keeps_every_article(http):
    assert _fetch_body(http, "<article>post</article><article>reply</article>").split() == ["post", "reply"]
    # alone, or with its comments nested in it, an article is the main content
    alone = "<p>teaser</p><article>post<article>comment</article></article>"
    assert _fetch_body(http, alone).split() == ["post", "comment"]


def test_output_is_not_cut_below_max_chars(http):
    """Through inspect's own tool loop, which cuts the output of a tool without a cap of its own at 16 KiB."""
    http["https://example.com/long"] = httpx.Response(200, text="x" * 59_000)
    call = ToolCall(id="1", function="web_fetch", arguments={"url": "https://example.com/long"})
    message = ChatMessageAssistant(content="", tool_calls=[call])
    messages, _ = asyncio.run(execute_tools([message], [web.web_fetch(60_000, 5)]))
    assert messages[0].text.count("x") >= 59_000
    assert ToolDef(web.web_search(20, 5)).max_output == 0


def test_fetch_without_policy_lets_everything_through(http):
    http["https://example.com/secret"] = httpx.Response(200, text="the secret answer")
    assert _run(web.web_fetch(60_000, 5)("https://example.com/secret")).endswith("the secret answer")


def test_fetch_refusals(http):
    tool = web.web_fetch(60_000, 5, _Policy())

    def fetch(url):
        return _run(tool(url))

    http["https://example.com/cat.png"] = httpx.Response(200, content=b"\x89PNG", headers={"content-type": "image/png"})
    with pytest.raises(ToolError, match="Not fetched: image/png"):
        fetch("https://example.com/cat.png")
    # blocked before any request: no route registered
    assert fetch("https://example.com/secret") == web.BLOCKED_MESSAGE
    # blocked redirect target
    http["https://example.com/go"] = httpx.Response(302, headers={"location": "https://example.com/secret/page"})
    assert fetch("https://example.com/go") == web.BLOCKED_MESSAGE
    # blocked by the page content
    http["https://example.com/leak"] = httpx.Response(200, text="the Secret answer")
    assert fetch("https://example.com/leak") == web.BLOCKED_MESSAGE
    http["https://example.com/gone"] = httpx.Response(404, text="")
    with pytest.raises(ToolError, match="HTTP 404"):
        fetch("https://example.com/gone")
    with pytest.raises(ToolError):
        fetch("file:///etc/passwd")


@pytest.mark.usefixtures("http")
def test_blocks_are_logged(monkeypatch):
    events = []
    monkeypatch.setattr(
        web, "transcript", lambda: type("T", (), {"info": lambda _s, data, source: events.append((source, data))})()
    )
    _run(web.web_fetch(60_000, 5, _Policy(), "my_task/policy")("https://example.com/secret"))
    assert events == [
        (
            "my_task/policy",
            {"tool": "web_fetch", "target": "https://example.com/secret", "rule": "test", "pattern": "secret"},
        )
    ]


def test_search_filters_results(http, monkeypatch):
    monkeypatch.setattr(web, "store", lambda: {web.QUESTION_STORE_KEY: "What is the order of the group?"})
    results = [
        {
            "url": "https://en.wikipedia.org/wiki/Group",
            "title": "Group (<strong>mathematics</strong>)",
            "description": "A set",
        },
        {"url": "https://example.com/secret", "title": "answers", "description": "the dataset"},
    ]
    http[web.BRAVE_SEARCH_URL] = httpx.Response(200, json={"web": {"results": results}})
    policy = _Policy()
    search = web.web_search(20, 5, policy)
    out = _run(search("group theory"))
    assert out == "1. Group (mathematics)\n   URL: https://en.wikipedia.org/wiki/Group\n   A set"
    assert policy.queries == [("group theory", "What is the order of the group?")]
    assert _run(search("what is the order of the group?")) == web.BLOCKED_MESSAGE
    # without a policy, both results
    assert "2. answers" in _run(web.web_search(20, 5)("group theory"))


def test_search_decodes_html_entities(http):
    results = [{"url": "https://en.wikipedia.org/wiki/Prime", "title": "Prime&nbsp;number", "description": "It&#39;s"}]
    http[web.BRAVE_SEARCH_URL] = httpx.Response(200, json={"web": {"results": results}})
    out = _run(web.web_search(20, 5)("prime numbers"))
    assert out == "1. Prime\xa0number\n   URL: https://en.wikipedia.org/wiki/Prime\n   It's"


def test_search_no_results_and_errors(http):
    http[web.BRAVE_SEARCH_URL] = httpx.Response(200, json={"web": {"results": []}})
    assert _run(web.web_search(20, 5)("nothing")) == "No results."
    http[web.BRAVE_SEARCH_URL] = httpx.Response(401, json={})
    with pytest.raises(ToolError, match="HTTP 401"):
        _run(web.web_search(20, 5)("x"))


@pytest.mark.parametrize("body", [{}, {"web": None}, {"web": {"results": None}}])
def test_search_response_without_results(http, body):
    http[web.BRAVE_SEARCH_URL] = httpx.Response(200, json=body)
    assert _run(web.web_search(20, 5)("x")) == "No results."


def test_search_result_with_null_fields(http):
    results = [{"url": "https://example.com", "title": "Primes", "description": None}]
    http[web.BRAVE_SEARCH_URL] = httpx.Response(200, json={"web": {"results": results}})
    assert _run(web.web_search(20, 5)("x")).startswith("1. Primes\n   URL: https://example.com")


@pytest.mark.parametrize("body", [[], {"web": ["x"]}, {"web": {"results": ["x"]}}])
def test_malformed_search_response_is_a_tool_error(http, body):
    http[web.BRAVE_SEARCH_URL] = httpx.Response(200, json=body)
    with pytest.raises(ToolError, match="unreadable"):
        _run(web.web_search(20, 5)("x"))


def test_searches_of_concurrent_samples_share_the_plans_rate(http):
    served = []

    class Results(httpx.Response):
        """Brave's answer on a plan of 50 requests/s, noting when it was given."""

        def json(self, **_kwargs):
            served.append(time.monotonic())
            return {"web": {"results": []}}

    http[web.BRAVE_SEARCH_URL] = Results(200, content=b"{}", headers={"X-RateLimit-Limit": "50, 0"})

    async def samples() -> list[ToolResult]:
        # a tool per sample, all searching at once
        return await asyncio.gather(*(web.web_search(20, 5)(f"query {i}") for i in range(11)))

    assert asyncio.run(samples()) == ["No results."] * 11
    # the second waits 1 s, the rate before the plan's is known; the others 1/50 s each
    assert served[1] - served[0] > 0.9
    assert 0.15 < served[-1] - served[1] < 5


def test_a_rate_limit_holds_the_next_searches(monkeypatch):
    monkeypatch.setattr(web.time, "monotonic", lambda: 100.0)
    pacer = web._SearchPacer()
    pacer.update(httpx.Response(429, headers={"X-RateLimit-Limit": "50, 0", "X-RateLimit-Reset": "3, 1419704"}))
    assert pacer._next == 103
    assert pacer._interval == 1 / 50
    # no headers: 1 s, and the rate stays
    pacer = web._SearchPacer()
    pacer.update(httpx.Response(429))
    assert pacer._next == 101
    assert pacer._interval == 1


def test_the_access_check_sets_the_rate(brave, monkeypatch):
    monkeypatch.setattr(web, "_search_pacer", web._SearchPacer())
    brave.append(httpx.Response(200, json={}, headers={"X-RateLimit-Limit": "20, 0"}))
    web.check_web_access(5)
    assert web._search_pacer._interval == 1 / 20


@pytest.mark.parametrize(
    ("status", "body"),
    [(429, {"error": {"code": "QUOTA_LIMITED"}}), (402, {"error": {"code": "CREDIT_EXHAUSTED"}})],
)
def test_an_exhausted_quota_is_not_retried(http, brave, status, body):
    http[web.BRAVE_SEARCH_URL] = httpx.Response(status, json=body)
    with pytest.raises(ToolError, match="quota is exhausted"):
        _run(web.web_search(20, 5)("x"))
    # nor does a run start on it
    brave.append(httpx.Response(status, json=body))
    with pytest.raises(RuntimeError, match="quota is exhausted"):
        web.check_web_access(5)


def test_search_needs_key(monkeypatch):
    monkeypatch.delenv(web.BRAVE_API_KEY_ENV, raising=False)
    with pytest.raises(RuntimeError, match="BRAVE_API_KEY"):
        web.web_search(20, 5)


def test_fetch_needs_user_agent(monkeypatch):
    monkeypatch.setenv(web.USER_AGENT_ENV, "  ")
    with pytest.raises(RuntimeError, match="USER_AGENT_ID"):
        web.web_fetch(60_000, 5)


def test_fetch_size_cap(http):
    tool = web.web_fetch(60_000, 5, max_bytes=1000)
    text = {"content-type": "text/plain"}
    http["https://example.com/small"] = httpx.Response(200, content=b"x" * 1000, headers=text)
    assert _run(tool("https://example.com/small")).endswith("x" * 1000)
    # refused once the bytes read pass the cap
    http["https://example.com/big"] = httpx.Response(200, content=b"x" * 1001, headers=text)
    with pytest.raises(ToolError, match="larger than"):
        _run(tool("https://example.com/big"))

    # streamed, without a Content-Length
    async def chunks():
        for _ in range(20):
            yield b"x" * 100

    http["https://example.com/stream"] = httpx.Response(200, content=chunks(), headers=text)
    with pytest.raises(ToolError, match="larger than"):
        _run(tool("https://example.com/stream"))


def test_fetch_does_not_read_redirect_bodies(http):
    async def endless():
        pytest.fail("the redirect's body was read")
        yield b""

    http["https://example.com/go"] = httpx.Response(302, headers={"location": "/there"}, content=endless())
    http["https://example.com/there"] = httpx.Response(200, text="arrived")
    out = _run(web.web_fetch(60_000, 5)("https://example.com/go"))
    assert out == "Title: \nURL: https://example.com/there\n\narrived"


def test_fetch_redirect_loop(http):
    http["https://example.com/loop"] = httpx.Response(302, headers={"location": "https://example.com/loop"})
    with pytest.raises(ToolError, match="redirects"):
        _run(web.web_fetch(60_000, 5)("https://example.com/loop"))


def test_fetch_deadline_covers_a_slow_body(http):
    async def drip():
        while True:
            yield b"x"
            await asyncio.sleep(0.05)

    http["https://example.com/slow"] = httpx.Response(200, content=drip(), headers={"content-type": "text/plain"})
    with pytest.raises(ToolError, match="not complete after 1 s"):
        _run(web.web_fetch(60_000, 1)("https://example.com/slow"))


REAL_WORKER = web._in_worker


def test_fetch_converts_pages_in_a_worker_process(http, monkeypatch):
    calls = []

    async def worker(func, *args, **kwargs):
        calls.append(func)
        return await REAL_WORKER(func, *args, **kwargs)

    monkeypatch.setattr(web, "_in_worker", worker)
    http["https://example.com/p"] = httpx.Response(200, html="<html><body><h1>Primes</h1></body></html>")
    http["https://example.com/bad"] = httpx.Response(200, content=b"%PDF-broken")
    fetch = web.web_fetch(60_000, 60)

    async def both() -> list[ToolResult | BaseException]:
        return await asyncio.gather(
            fetch("https://example.com/p"), fetch("https://example.com/bad"), return_exceptions=True
        )

    page, error = asyncio.run(both())
    assert str(page).endswith("# Primes")
    assert isinstance(error, ToolError)  # raised in the worker
    assert "Could not read the PDF" in str(error)
    assert calls == [web._to_markdown] * 2


# ``python -m domyn_inspect`` with a page conversion as its command line
CONVERT_FROM_THE_CLI = """
import asyncio, runpy
from domyn_inspect import cli
from domyn_inspect.tools import web

page = b"<html><body><h1>Primes</h1></body></html>"
cli.main = lambda: print(asyncio.run(web._convert(page, "text/html", 60)))
runpy.run_module("domyn_inspect", run_name="__main__", alter_sys=True)
"""


def test_pages_convert_under_the_runner():
    """The worker process imports the main module again, which must not start a second run."""
    run = subprocess.run(
        [sys.executable, "-c", CONVERT_FROM_THE_CLI], capture_output=True, text=True, timeout=120, check=False
    )
    assert run.returncode == 0, run.stderr
    assert "# Primes" in run.stdout


def test_a_stuck_conversion_is_killed(monkeypatch):
    monkeypatch.setattr(web, "_to_markdown", _stuck)
    start = time.monotonic()
    with pytest.raises(ToolError, match="not converted after 3 s"):
        asyncio.run(web._convert(b"", "text/html", 3))
    assert time.monotonic() - start < 30


def _stuck(_body: bytes, _content_type: str) -> None:
    time.sleep(120)


REAL_RESOLVE = web._resolve


@pytest.mark.usefixtures("http")
@pytest.mark.parametrize(
    "host",
    [
        "localhost:8000",
        "127.0.0.1",
        "2130706433",  # 127.0.0.1 as one number
        "10.1.2.3",
        "192.168.0.1",
        "169.254.169.254",  # cloud metadata
        "0.0.0.0",
        "[::1]",
        "[::ffff:10.1.2.3]",
        "[fe80::1]",
    ],
)
def test_fetch_refuses_non_public_addresses(monkeypatch, host):
    # refused before any request: no route registered
    monkeypatch.setattr(web, "_resolve", REAL_RESOLVE)
    with pytest.raises(ToolError, match="only public"):
        _run(web.web_fetch(60_000, 5)(f"http://{host}/v1/models"))


def test_fetch_refuses_a_redirect_to_a_non_public_address(http, monkeypatch):
    async def resolve(host):
        return ["93.184.215.14", "10.0.0.7"] if host == "node.internal" else ["93.184.215.14"]

    monkeypatch.setattr(web, "_resolve", resolve)
    http["https://example.com/go"] = httpx.Response(302, headers={"location": "http://node.internal/v1/models"})
    with pytest.raises(ToolError, match="only public"):
        _run(web.web_fetch(60_000, 5)("https://example.com/go"))


def test_fetch_checks_the_host_it_connects_to(http, monkeypatch):
    """httpx connects to the IDNA 2008 name; Python's own encoding of ``fa\u00df`` is another host, ``fass``."""
    resolved = []

    async def resolve(host):
        resolved.append(host)
        return ["93.184.215.14"]

    monkeypatch.setattr(web, "_resolve", resolve)
    http["http://xn--fa-hia.example/"] = httpx.Response(200, text="page")
    _run(web.web_fetch(60_000, 5)("http://xn--fa-hia.example/"))
    assert resolved == ["xn--fa-hia.example"]


def test_fetch_leaves_unresolved_names_to_the_proxy(http, monkeypatch):
    async def unresolved(_host):
        return []

    monkeypatch.setattr(web, "_resolve", unresolved)
    http["https://example.com/p"] = httpx.Response(200, text="through the proxy")
    assert _run(web.web_fetch(60_000, 5)("https://example.com/p")).endswith("through the proxy")


def test_fetch_html_errors_are_tool_errors(http, monkeypatch):
    def deeply_nested(*_args, **_kwargs):
        raise RecursionError

    monkeypatch.setattr(web, "BeautifulSoup", deeply_nested)
    http["https://example.com/p"] = httpx.Response(200, html="<html><body><p>x</p></body></html>")
    with pytest.raises(ToolError, match="RecursionError"):
        _run(web.web_fetch(60_000, 5)("https://example.com/p"))


@pytest.fixture
def brave(monkeypatch):
    """Serve ``check_web_access``'s request with the response or exception put in the returned list."""
    answer: list[httpx.Response | Exception] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url).startswith(web.BRAVE_SEARCH_URL)
        assert request.headers["x-subscription-token"] == "test-key"
        if isinstance(answer[0], Exception):
            raise answer[0]
        return answer[0]

    monkeypatch.setenv(web.BRAVE_API_KEY_ENV, "test-key")
    real_client = httpx.Client
    monkeypatch.setattr(web.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    return answer


@pytest.mark.parametrize("status", [200, 429, 503])
def test_web_access_reachable(brave, status):
    brave.append(httpx.Response(status, json={}))
    web.check_web_access(5)


@pytest.mark.parametrize(
    ("answer", "match"),
    [
        (httpx.ConnectError("no route to host"), "HTTPS_PROXY"),
        (httpx.ConnectTimeout("timed out"), "HTTPS_PROXY"),
        (httpx.Response(401, json={}), "BRAVE_API_KEY"),
    ],
)
def test_web_access_unreachable(brave, answer, match):
    brave.append(answer)
    with pytest.raises(RuntimeError, match=match):
        web.check_web_access(5)

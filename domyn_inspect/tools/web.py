# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""``web_search`` and ``web_fetch``: web tools that run in the eval process, optionally behind a :class:`WebPolicy`.

Both run in the eval process, not in a sandbox, so a task using only these needs none. Search uses the Brave Search
API (``BRAVE_API_KEY``). Fetch identifies itself with ``USER_AGENT_ID``: sites such as Wikipedia refuse generic
clients, and their policy (https://foundation.wikimedia.org/wiki/Policy:User-Agent_policy) asks for a descriptive name
with contact details, e.g. ``my-eval/1.0 (https://example.org; you@example.org)``.

A task can pass a :class:`WebPolicy` that refuses queries, search results, URLs and pages, e.g. to keep the agent away
from leaked answers. What it blocks is logged as an ``InfoEvent`` (source: the tool's ``block_source``) naming the
rule that matched: a blocked query, fetch URL, redirect or page returns ``BLOCKED_MESSAGE`` to the model, a blocked
search result is left out of the results. Without a policy nothing is filtered.

A failed call is a ``ToolError``, which the agent sees and works around, so a run without web access would still
produce scores: :func:`check_web_access` fails the task at creation instead, e.g. on a compute node with no internet
and no proxy.

Requests honour ``HTTPS_PROXY``/``HTTP_PROXY`` and ``NO_PROXY``, as httpx does: on nodes without internet, route the
web through a forward proxy and keep the model endpoints in ``NO_PROXY``. ``web_fetch`` refuses hosts that resolve to
a non-public address; behind a proxy that resolves names itself, the proxy has to refuse internal destinations.
"""

from __future__ import annotations

import asyncio
import html
import io
import ipaddress
import os
import random
import re
import socket
import time
from dataclasses import dataclass
from typing import Protocol

import anyio
import anyio.to_process
import httpx
from anyio.lowlevel import RunVar
from bs4 import BeautifulSoup
from inspect_ai.log import transcript
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import Tool, ToolError, tool
from inspect_ai.util import store

BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"
BRAVE_API_KEY_ENV = "BRAVE_API_KEY"
USER_AGENT_ENV = "USER_AGENT_ID"

# The sample's question, set by remember_question(): a policy's check_query gets it, e.g. to refuse copied spans.
QUESTION_STORE_KEY = "domyn_inspect/web:question"
DEFAULT_BLOCK_SOURCE = "web/policy"

BLOCKED_MESSAGE = "This content is blocked by the evaluation policy."
MEDIA_TYPES = ("image/", "audio/", "video/")
HTML_TYPES = ("text/html", "application/xhtml+xml")
# web_fetch reads at most this many (decoded) bytes: bodies are buffered in the process running every sample
MAX_FETCH_BYTES = 20 * 1024 * 1024
MAX_REDIRECTS = 20
# Processes converting pages at the same time, for all the samples of the run
CONVERSION_WORKERS = 4
SEARCH_ATTEMPTS = 4
MAX_SEARCH_PAUSE = 60.0
# Removed from a page before its conversion. Not <form>, only its controls: ASP.NET sites wrap the whole body in one.
PAGE_CHROME = [
    "script",
    "style",
    "noscript",
    "svg",
    "nav",
    "header",
    "footer",
    "aside",
    "iframe",
    "input",
    "button",
    "select",
    "textarea",
]
HTML_TAG = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class Block:
    """Why something was blocked: the policy's rule and the entry in it that matched."""

    rule: str
    pattern: str


class WebPolicy(Protocol):
    """What the web tools may send and show. Each check returns the :class:`Block` that refuses it, or None."""

    def check_query(self, query: str, question: str) -> Block | None:
        """A search query, before the backend is called.

        ``question`` is the sample's, or empty when the task does not run ``remember_question``: a policy that needs it
        should raise then.
        """
        ...

    def check_result(self, url: str, title: str, snippet: str) -> Block | None:
        """One search result, as plain text."""
        ...

    def check_url(self, url: str) -> Block | None:
        """A URL web_fetch is about to request: the first, and every redirect."""
        ...

    def check_page(self, title: str, markdown: str) -> Block | None:
        """A fetched page, as Markdown."""
        ...


class _BlockedError(Exception):
    """A URL web_fetch was about to request, the first or a redirect, matched the policy."""

    def __init__(self, url: str, block: Block):
        super().__init__(url)
        self.url, self.block = url, block


def _log_block(source: str, tool_name: str, target: str, block: Block) -> None:
    transcript().info(
        {"tool": tool_name, "target": target, "rule": block.rule, "pattern": block.pattern},
        source=source,
    )


def require_env(name: str, what: str) -> str:
    """``$name``, or a clear error (raised at task creation, so on the submitting node)."""
    value = os.environ.get(name, "").strip()
    if not value:
        msg = f"The web tools need ${name} ({what}) in the environment."
        raise RuntimeError(msg)
    return value


def check_web_access(timeout: int) -> None:
    """Raise unless Brave Search answers ``$BRAVE_API_KEY``: call it at task creation, on the node that runs the eval.

    One search request. A rate limit or a server error still proves the web is reachable; no answer, a rejected key or
    an exhausted quota (Brave's monthly quota, or its prepaid credit) does not.
    """
    api_key = require_env(BRAVE_API_KEY_ENV, "Brave Search API key")
    headers = {"Accept": "application/json", "X-Subscription-Token": api_key}
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.get(BRAVE_SEARCH_URL, params={"q": "wikipedia", "count": 1}, headers=headers)
    except httpx.HTTPError as ex:
        msg = (
            f"The web tools cannot reach Brave Search ({type(ex).__name__}: {ex}). They run in the eval process, "
            "which needs internet: on a node without it, set HTTPS_PROXY (and HTTP_PROXY) to a forward proxy, with "
            "the model and judge endpoints in NO_PROXY."
        )
        raise RuntimeError(msg) from ex
    _search_pacer.update(response)
    if _quota_exhausted(response):
        msg = f"The web tools: Brave Search answered HTTP {response.status_code}, the plan's quota is exhausted."
        raise RuntimeError(msg)
    if response.status_code not in (200, 429) and response.status_code < 500:
        msg = f"The web tools: Brave Search answered HTTP {response.status_code}; check ${BRAVE_API_KEY_ENV}."
        raise RuntimeError(msg)


@solver
def remember_question() -> Solver:
    """Put the sample's question in the store, for the policy's ``check_query``."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:  # noqa: ARG001 -- the Solver protocol passes it
        state.store.set(QUESTION_STORE_KEY, state.input_text)
        return state

    return solve


# max_output=0: inspect's 16 KiB default would cut the results mid-entry; max_results bounds them already
@tool(max_output=0)
def web_search(
    max_results: int,
    timeout: int,
    policy: WebPolicy | None = None,
    block_source: str = DEFAULT_BLOCK_SOURCE,
) -> Tool:
    """Brave web search, its queries and results filtered by ``policy``.

    Args:
        max_results: Results requested per call, before filtering.
        timeout: Seconds per request.
        policy: The checks queries and results go through; None lets everything through.
        block_source: The ``source`` of the ``InfoEvent`` logged for each block.
    """
    api_key = require_env(BRAVE_API_KEY_ENV, "Brave Search API key")

    async def execute(query: str) -> str:
        """Search the web.

        Args:
            query: The search query.

        Returns:
            Numbered results, each with its title, URL and snippet.
        """
        if policy and (block := policy.check_query(query, store().get(QUESTION_STORE_KEY, ""))):
            _log_block(block_source, "web_search", query, block)
            return BLOCKED_MESSAGE
        kept = []
        for url, title, snippet in await _brave_search(query, max_results, timeout, api_key):
            if policy and (block := policy.check_result(url, title, snippet)):
                _log_block(block_source, "web_search", url, block)
            else:
                kept.append(f"{len(kept) + 1}. {title}\n   URL: {url}\n   {snippet}")
        return "\n\n".join(kept) if kept else "No results."

    return execute


class _SearchPacer:
    """Spaces the searches of every sample in the process to the rate the Brave plan allows.

    It starts at 1 request/s, then follows the per-second limit in Brave's responses, the first of them being
    ``check_web_access``'s. Other processes using the same key are not seen: their searches show up as rate limits,
    which pause this one's.
    """

    def __init__(self) -> None:
        self._interval = 1.0
        self._next = 0.0  # time.monotonic() from which the next request may leave

    async def wait(self) -> None:
        """Sleep until this request's turn."""
        # checked again after each sleep: another sample took the turn, or a rate limit moved it
        while (delay := self._next - time.monotonic()) > 0:
            await asyncio.sleep(delay)
        self._next = time.monotonic() + self._interval

    def update(self, response: httpx.Response) -> None:
        """Take the rate from the response's headers; after a rate limit, hold the next requests until it resets."""
        # one value per limit, the per-second one first: "50, 0"
        if (limit := _first_number(response.headers.get("X-RateLimit-Limit"))) > 0:
            self._interval = 1 / limit
        if response.status_code == 429:
            reset = _first_number(response.headers.get("X-RateLimit-Reset")) or 1.0
            self._next = max(self._next, time.monotonic() + min(reset, MAX_SEARCH_PAUSE))


_search_pacer = _SearchPacer()


def _first_number(header: str | None) -> float:
    """The first of a header's comma-separated numbers; 0 when there is none."""
    match = re.match(r"\s*(\d+(?:\.\d+)?)", header or "")
    return float(match.group(1)) if match else 0.0


def _quota_exhausted(response: httpx.Response) -> bool:
    """Whether Brave refused for want of quota or credit, which no retry solves, rather than for the request rate."""
    if response.status_code == 402:
        return True
    if response.status_code != 429:
        return False
    try:
        return response.json()["error"]["code"] == "QUOTA_LIMITED"
    except (ValueError, KeyError, TypeError):
        return False


async def _brave_search(query: str, count: int, timeout: int, api_key: str) -> list[tuple[str, str, str]]:
    """``(url, title, snippet)`` of Brave's web results, as text; rate limits and server errors retried."""
    headers = {"Accept": "application/json", "X-Subscription-Token": api_key}
    async with httpx.AsyncClient(timeout=timeout) as client:
        attempt = 1
        while True:
            await _search_pacer.wait()
            try:
                async with asyncio.timeout(timeout):
                    response = await client.get(BRAVE_SEARCH_URL, params={"q": query, "count": count}, headers=headers)
            except (httpx.HTTPError, httpx.InvalidURL, TimeoutError) as ex:
                msg = f"Search failed: {type(ex).__name__}"
                raise ToolError(msg) from ex
            _search_pacer.update(response)
            if _quota_exhausted(response):
                msg = f"Search failed: HTTP {response.status_code}, the search quota is exhausted"
                raise ToolError(msg)
            if (response.status_code != 429 and response.status_code < 500) or attempt == SEARCH_ATTEMPTS:
                break
            # the jitter keeps samples that failed together from retrying together
            await asyncio.sleep(2 ** (attempt - 1) * random.uniform(0.5, 1.5))
            attempt += 1
    if response.status_code != 200:
        msg = f"Search failed: HTTP {response.status_code}"
        raise ToolError(msg)
    try:
        # any of these can be missing or null
        results = (response.json().get("web") or {}).get("results") or []
        return [
            (r.get("url") or "", _to_text(r.get("title") or ""), _to_text(r.get("description") or ""))
            for r in results[:count]
        ]
    except (ValueError, AttributeError, TypeError, KeyError) as ex:  # not JSON, or not of the documented shape
        msg = "Search failed: unreadable response"
        raise ToolError(msg) from ex


def _to_text(fragment: str) -> str:
    """Brave's HTML fragment as plain text, tags removed and entities decoded: what a policy's text rules see."""
    return html.unescape(HTML_TAG.sub("", fragment))


# max_output=0: max_chars is the cap, and inspect's 16 KiB default would cut the page well below it
@tool(max_output=0)
def web_fetch(
    max_chars: int,
    timeout: int,
    policy: WebPolicy | None = None,
    block_source: str = DEFAULT_BLOCK_SOURCE,
    max_bytes: int = MAX_FETCH_BYTES,
) -> Tool:
    """Fetch a page or PDF as Markdown, its URL, every redirect and its content filtered by ``policy``.

    Args:
        max_chars: Output cap, in characters.
        timeout: Seconds for the download, redirects included, and again for the conversion to Markdown.
        policy: The checks URLs and pages go through; None lets everything through.
        block_source: The ``source`` of the ``InfoEvent`` logged for each block.
        max_bytes: Download cap: a larger body is refused (ToolError) once that much has been read.
    """
    user_agent = require_env(USER_AGENT_ENV, "web_fetch's User-Agent: a client name with contact details")

    async def execute(url: str) -> str:
        """Fetch a web page or PDF and return its main content as Markdown.

        Args:
            url: The http(s) URL to fetch.

        Returns:
            The page's title and content as Markdown, truncated if long.
        """
        if not url.lower().startswith(("http://", "https://")):
            msg = "Only http(s) URLs can be fetched."
            raise ToolError(msg)
        try:
            # httpx's own timeout is per read, so a server sending a byte at a time would never reach it
            async with asyncio.timeout(timeout):
                content_type, body, final_url = await _download(url, policy, user_agent, timeout, max_bytes)
        except TimeoutError as ex:
            msg = f"Fetch failed: not complete after {timeout} s"
            raise ToolError(msg) from ex
        except _BlockedError as ex:
            _log_block(block_source, "web_fetch", ex.url, ex.block)
            return BLOCKED_MESSAGE
        title, markdown = await _convert(body, content_type, timeout)
        # in a thread: a policy's patterns can take a while on a long page
        if policy and (block := await asyncio.to_thread(policy.check_page, title, markdown)):
            _log_block(block_source, "web_fetch", final_url, block)
            return BLOCKED_MESSAGE
        page = f"Title: {title}\nURL: {final_url}\n\n{markdown}"
        if len(page) > max_chars:
            page = page[:max_chars] + f"\n\n[... truncated at {max_chars} characters]"
        return page

    return execute


async def _download(
    url: str, policy: WebPolicy | None, user_agent: str, timeout: int, max_bytes: int
) -> tuple[str, bytes, str]:
    """``(content type, body, final URL)`` of ``url``; raises ``_BlockedError`` before requesting a blocked URL.

    Redirects are followed here rather than by httpx, which reads the whole body of each one, however large. Every
    request, the first and each redirect, is checked before it is sent: against the policy, then for a public address.
    """
    try:
        async with httpx.AsyncClient(timeout=timeout, headers={"User-Agent": user_agent}) as client:
            request = client.build_request("GET", url)
            for _ in range(MAX_REDIRECTS + 1):
                if policy and (block := policy.check_url(str(request.url))):
                    raise _BlockedError(str(request.url), block)
                # the encoded name httpx connects to: encoding ``url.host`` again can give another one ("faß" -> "fass")
                await _check_public(request.url.raw_host.decode("ascii"))
                response = await client.send(request, stream=True, follow_redirects=False)
                try:
                    if response.next_request is None:
                        return await _read(response, max_bytes)
                    request = response.next_request
                finally:
                    await response.aclose()
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as ex:
        # anything but a ToolError would fail the whole sample, not just this call
        msg = f"Fetch failed: {type(ex).__name__}"
        raise ToolError(msg) from ex
    msg = f"Fetch failed: more than {MAX_REDIRECTS} redirects"
    raise ToolError(msg)


async def _read(response: httpx.Response, max_bytes: int) -> tuple[str, bytes, str]:
    """``(content type, body, URL)`` of a streamed response that is not a redirect."""
    content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type.startswith(MEDIA_TYPES):
        msg = f"Not fetched: {content_type} content is not returned."
        raise ToolError(msg)
    if response.status_code >= 400:
        msg = f"Fetch failed: HTTP {response.status_code}"
        raise ToolError(msg)
    body = bytearray()
    async for chunk in response.aiter_bytes():
        body += chunk
        if len(body) > max_bytes:
            msg = f"Not fetched: the content is larger than {max_bytes // (1024 * 1024)} MB."
            raise ToolError(msg)
    return content_type, bytes(body), str(response.url)


async def _check_public(host: str) -> None:
    """Refuse (ToolError) a host with a loopback, private, link-local or otherwise non-public address.

    The URL is the model's, or a page's redirect, and the request leaves from the eval process: without this it could
    read the model and judge endpoints, other services of the cluster or a cloud's metadata.

    A name that does not resolve here is let through: behind a forward proxy it is the proxy that resolves it, and
    without one the request fails by itself. The proxy must refuse internal destinations on its own, and a name whose
    address changes between this lookup and the request is not caught.
    """
    for address in await _resolve(host):
        ip = ipaddress.ip_address(address.split("%")[0])
        if isinstance(ip, ipaddress.IPv6Address):
            ip = ip.ipv4_mapped or ip
        if not ip.is_global or ip.is_multicast:
            msg = "Not fetched: only public web addresses can be fetched."
            raise ToolError(msg)


async def _resolve(host: str) -> list[str]:
    """The addresses of ``host``, a name or an IP address in any notation; none when it does not resolve."""
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError:
        return []
    return [str(info[4][0]) for info in infos]


_conversion_limiter: RunVar[anyio.CapacityLimiter] = RunVar("_conversion_limiter")


async def _convert(body: bytes, content_type: str, timeout: int) -> tuple[str, str]:
    """:func:`_to_markdown` in a worker process, killed after ``timeout`` seconds.

    The parsers are pure CPU work, seconds of it on a long PDF: in the eval process they would stop every other
    sample's model, judge and tool calls.
    """
    try:
        limiter = _conversion_limiter.get()
    except LookupError:
        limiter = anyio.CapacityLimiter(CONVERSION_WORKERS)
        _conversion_limiter.set(limiter)
    try:
        async with asyncio.timeout(timeout):
            return await _in_worker(_to_markdown, body, content_type, cancellable=True, limiter=limiter)
    except TimeoutError as ex:
        msg = f"Could not read the page: not converted after {timeout} s"
        raise ToolError(msg) from ex
    except anyio.BrokenWorkerProcess as ex:  # e.g. killed for its memory use
        msg = "Could not read the page: the conversion crashed"
        raise ToolError(msg) from ex


_in_worker = anyio.to_process.run_sync


def _to_markdown(body: bytes, content_type: str) -> tuple[str, str]:
    """``(title, Markdown)`` of a fetched PDF, HTML page or text file."""
    is_pdf = content_type == "application/pdf" or body.startswith(b"%PDF")
    is_html = content_type in HTML_TYPES or (not content_type and b"<html" in body[:2048].lower())
    if not (is_pdf or is_html):
        if content_type.startswith("text/") or content_type in {"application/json", "application/xml"}:
            return "", body.decode("utf-8", errors="replace")
        msg = f"Unsupported content type: {content_type or 'unknown'}"
        raise ToolError(msg)
    try:
        if is_pdf:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(body))
            title = (reader.metadata.title if reader.metadata else None) or ""
            return str(title), "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()

        from markdownify import markdownify

        soup = BeautifulSoup(body, "lxml")
        title = soup.title.get_text(strip=True) if soup.title else ""
        for element in soup(PAGE_CHROME):
            element.decompose()
        # an <article> is the main content only when it is alone: threads, blog indexes and news lists have one per
        # entry. Those nested in another (a post's comments) come with it.
        articles = [a for a in soup("article") if a.find_parent("article") is None]
        main = soup.find("main") or (articles[0] if len(articles) == 1 else None) or soup.body or soup
        markdown = markdownify(str(main), heading_style="ATX", strip=["img"])
        return title, re.sub(r"\n{3,}", "\n\n", markdown).strip()
    except Exception as ex:  # broken PDFs, malformed or deeply nested pages: pypdf errors, RecursionError, ...
        msg = f"Could not read the {'PDF' if is_pdf else 'page'}: {type(ex).__name__}"
        raise ToolError(msg) from ex

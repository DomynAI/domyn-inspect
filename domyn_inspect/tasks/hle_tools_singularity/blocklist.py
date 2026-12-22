# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""The CAIS web-tool blocklist (``data/blocklist.json``) and the checks the HLE tools doc asks the wrapper to apply.

The JSON only holds rules; ``docs/evaluation-with-tools.md`` (centerforaisafety/hle) says how to enforce them:

- ``domains``: exact hostnames and all their subdomains.
- ``url_prefixes``: URL prefixes, ignoring case, the scheme and a leading ``www.``.
- ``serp_url_patterns``: raw search-engine results URLs.
- ``url_patterns`` (case-insensitive) and ``patterns_case_sensitive``: queries, URLs, search titles and snippets,
  fetched titles and Markdown.
- ``answer_title_patterns``: search-result titles only, also with a trailing site name removed; hosts in
  ``answer_title_allow_hosts`` are exempt from this rule only.
- queries naming a blocked ``site:`` domain, or holding a long verbatim span of the question, are refused.
- URLs embedded in proxy/archive links are checked after percent-decoding.
"""

from __future__ import annotations

import contextlib
import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlsplit

from domyn_inspect.tools.web import Block

DATA_DIR = Path(__file__).resolve().parent / "data"
# data/blocklist.json and data/requirements-tools.txt are copied from centerforaisafety/hle at commit
# 22ed3074b1e7b134bcbc09028d0ba320839b0655 (see README.md).


class _Url:
    """A URL (scheme optional) as the rules compare it, parsed once."""

    SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*:/*", re.IGNORECASE)

    def __init__(self, url: str):
        """Parse ``url``."""
        self.raw = url
        # lowercased, without the scheme, then also without a leading www.
        self.bare = self.SCHEME.sub("", url.strip()).lower()
        self.no_www = self.bare.removeprefix("www.")
        try:
            host = urlsplit("//" + self.bare).hostname or ""
        except ValueError:
            host = ""
        # without port or trailing dot
        self.host = host.rstrip(".")

    def host_in(self, hosts: frozenset[str]) -> str | None:
        """The entry of ``hosts`` that the host is, or is a subdomain of."""
        parts = self.host.split(".")
        for i in range(len(parts) - 1):
            candidate = ".".join(parts[i:])
            if candidate in hosts:
                return candidate
        return None


class Blocklist:
    """The compiled rules of ``blocklist.json``, and a check per thing the web tools see."""

    # Where a URL inside another one starts: archive.org's /web/<ts>/https://..., a proxy's ?url=https%3A%2F%2F...
    EMBEDDED_URL_START = re.compile(r"https?:/", re.IGNORECASE)
    SITE_OPERATOR = re.compile(r"\bsite:\s*([^\s\"'()]+)", re.IGNORECASE)
    # "Crossword answers - The Guardian", "Quiz answers | Site name": the separators include the en and em dash
    TITLE_SITE_SUFFIX = re.compile(r"\s+[-|–—·•:]\s+[^-|–—·•:]{1,80}$")  # noqa: RUF001
    WORD = re.compile(r"\w+")

    def __init__(self, rules: dict[str, list[str]]):
        """Compile ``rules``, the mapping ``blocklist.json`` holds."""
        self.domains = frozenset(d.lower().removeprefix("www.") for d in rules["domains"])
        self.url_prefixes = tuple(_Url(p).no_www for p in rules["url_prefixes"])
        self.serp_url_patterns = [(p, re.compile(p, re.IGNORECASE)) for p in rules["serp_url_patterns"]]
        self.text_patterns = [("url_patterns", p, re.compile(p, re.IGNORECASE)) for p in rules["url_patterns"]] + [
            ("patterns_case_sensitive", p, re.compile(p)) for p in rules["patterns_case_sensitive"]
        ]
        self.answer_title_patterns = [(p, re.compile(p, re.IGNORECASE)) for p in rules["answer_title_patterns"]]
        self.answer_title_allow_hosts = frozenset(h.lower() for h in rules["answer_title_allow_hosts"])

    def check_text(self, text: str) -> Block | None:
        """``url_patterns`` and ``patterns_case_sensitive``."""
        for rule, pattern, regex in self.text_patterns:
            if regex.search(text):
                return Block(rule, pattern)
        return None

    def check_url(self, url: str) -> Block | None:
        """The URL, then every URL embedded in it once percent-decoded (proxy and archive links)."""
        return self._check_url(_Url(url))

    def _check_url(self, url: _Url) -> Block | None:
        embedded = self._url_candidates(url.raw)[1:]
        for candidate in (url, *map(_Url, embedded)):
            if block := self._check_one_url(candidate):
                return block
        return None

    def _check_one_url(self, url: _Url) -> Block | None:
        if domain := url.host_in(self.domains):
            return Block("domains", domain)
        for prefix in self.url_prefixes:
            if url.no_www.startswith(prefix):
                return Block("url_prefixes", prefix)
        for pattern, regex in self.serp_url_patterns:
            if regex.search(url.bare) or regex.search(url.no_www):
                return Block("serp_url_patterns", pattern)
        return self.check_text(url.raw)

    def check_query(self, query: str, question: str, verbatim_span_words: int) -> Block | None:
        """Before calling the search backend: ``site:`` domains, text patterns, verbatim spans of the question."""

        def ngrams(text: str) -> set[tuple[str, ...]]:
            words = self.WORD.findall(text.lower())
            return {tuple(words[i : i + verbatim_span_words]) for i in range(len(words) - verbatim_span_words + 1)}

        for site in self.SITE_OPERATOR.findall(query):
            if block := self._check_one_url(_Url(site)):
                return block
        if block := self.check_text(query):
            return block
        if ngrams(query) & ngrams(question):
            return Block("verbatim_question_span", f"{verbatim_span_words} consecutive words of the question")
        return None

    def check_result(self, url: str, title: str, snippet: str) -> Block | None:
        """One search result, by URL, title and snippet."""
        target = _Url(url)
        if block := self._check_url(target) or self.check_text(title) or self.check_text(snippet):
            return block
        if target.host_in(self.answer_title_allow_hosts):
            return None
        for variant in self._title_variants(title):
            for pattern, regex in self.answer_title_patterns:
                if regex.search(variant):
                    return Block("answer_title_patterns", pattern)
        return None

    def check_page(self, title: str, markdown: str) -> Block | None:
        """A fetched page, by title and Markdown."""
        return self.check_text(title) or self.check_text(markdown)

    @staticmethod
    def _url_candidates(url: str) -> list[str]:
        """``url`` plus the URLs embedded in it, at every level of percent-decoding."""
        candidates = [url]
        decoded = url
        for _ in range(3):
            # each embedded URL runs from its scheme to the end (or to whitespace)
            candidates += [decoded[m.start() :].split()[0] for m in Blocklist.EMBEDDED_URL_START.finditer(decoded)]
            # scheme-less targets in query parameters: ?url=example.com/page. An unparseable URL (e.g. a bad IPv6
            # literal) has none, and the patterns still see it as text.
            with contextlib.suppress(ValueError):
                candidates += [v for _, v in parse_qsl(urlsplit(decoded).query) if "." in v and " " not in v]
            decoded, previous = unquote(decoded), decoded
            if decoded == previous:
                break
        return list(dict.fromkeys(candidates))

    @staticmethod
    def _title_variants(title: str) -> list[str]:
        """The title, then with up to two trailing site names (`` - Site``, `` | Site``) removed."""
        variants = [title.strip()]
        for _ in range(2):
            stripped = Blocklist.TITLE_SITE_SUFFIX.sub("", variants[-1])
            if stripped == variants[-1] or not stripped:
                break
            variants.append(stripped)
        return variants


@dataclass(frozen=True)
class CaisPolicy:
    """The HLE tools setting's ``WebPolicy``: ``blocklist`` plus the verbatim-span rule.

    The span rule refuses a query sharing ``verbatim_span_words`` consecutive words with the question.
    """

    blocklist: Blocklist
    verbatim_span_words: int

    def check_query(self, query: str, question: str) -> Block | None:
        """``Blocklist.check_query`` with this policy's span length; raises without a question to compare with."""
        if not question.strip():
            # not a ToolError: without it the span rule would pass every query, unnoticed
            msg = "CaisPolicy needs the sample's question: put remember_question() before the agent."
            raise RuntimeError(msg)
        return self.blocklist.check_query(query, question, self.verbatim_span_words)

    def check_result(self, url: str, title: str, snippet: str) -> Block | None:
        """``Blocklist.check_result``."""
        return self.blocklist.check_result(url, title, snippet)

    def check_url(self, url: str) -> Block | None:
        """``Blocklist.check_url``."""
        return self.blocklist.check_url(url)

    def check_page(self, title: str, markdown: str) -> Block | None:
        """``Blocklist.check_page``."""
        return self.blocklist.check_page(title, markdown)


@cache
def load_blocklist() -> Blocklist:
    """The blocklist of ``data/blocklist.json``, loaded once."""
    return Blocklist(json.loads((DATA_DIR / "blocklist.json").read_text(encoding="utf-8")))

# HLE with tools

Humanity's Last Exam answered by a tool-using agent, in the setting of CAIS's
[Evaluating HLE-Diamond with tools](https://github.com/centerforaisafety/hle/blob/22ed3074b1e7b134bcbc09028d0ba320839b0655/docs/evaluation-with-tools.md).

| Task | Questions | Tools | Grading |
| --- | --- | --- | --- |
| `inspect_evals/hle_tools_singularity` | `cais/hle-diamond`: 1,000 (500 reasoning, 500 knowledge; 272 with an image), or `cais/hle` | `bash`, `python`; with `web=true` also `web_search`, `web_fetch`; none with `code=false` | Upstream HLE regex judge on the `grader` role |

The task needs a judge: the `grader` model role, which domyn-eval binds to the model config's `[judge]` endpoint.
Without it the run fails before the first generation.

domyn-eval's recipes, in its `configs/recipes.toml`:

- `hle_diamond`: no tools, the baseline, on the same questions with the same judge;
- `hle_tools`: code tools;
- `hle_tools_web`: code and web tools. It needs internet where the eval runs: see
  [Web access from compute nodes](#web-access-from-compute-nodes).

## What happens to a sample

1. The question is loaded as upstream `inspect_evals/hle` loads it (`load_dataset` in [`hle_tools_singularity.py`](hle_tools_singularity.py)).
   With a tool, the HLE answer format moves from the system message to the agent's instructions.
2. The run stops before any generation if the `grader` role is unbound.
3. inspect's `react()` agent answers with its tools: the code sandbox (built by [`prepare.py`](prepare.py)), and the
   web tools of [`domyn_inspect/tools/web.py`](../../tools/web.py), which check every query, URL, result and page against
   [`blocklist.py`](blocklist.py). It ends by calling `submit()`. With neither tool, the model answers in one
   generation instead.
4. Upstream's regex judge grades the submitted answer on the `grader` role.

## Setting

The parts CAIS specifies, implemented as written:

- **Code sandbox**: Python 3.11.16 with a shell and the pinned
  [`data/requirements-tools.txt`](data/requirements-tools.txt), and nothing else. It runs in domyn-inspect's
  `singularity` provider with `--network none`, so no downloads or package installs.
- **`web_search(query)`**: at most `max_search_results` (20) results per call, before filtering. Each result has its
  title, URL and snippet.
- **`web_fetch(url)`**: the page's main content as Markdown, or a PDF's text, capped at `max_fetch_chars` (60,000)
  with a truncation marker. Image, audio and video payloads are not returned, and nor are bodies over 20 MB.
- **Blocklist**: [`data/blocklist.json`](data/blocklist.json) is enforced by [`blocklist.py`](blocklist.py) as the
  doc's table describes:
  - Queries are refused before the backend is called when they name a blocked `site:` domain or match a text pattern.
  - Queries are also refused when they share `verbatim_span_words` consecutive words with the question.
  - Search results are filtered by URL, title and snippet.
  - Fetch URLs are checked before the request. This includes every redirect hop and any URL embedded in a proxy or
    archive link (after percent-decoding).
  - Fetched pages are checked by title and Markdown.
  - Every block is logged as an `InfoEvent` with source `hle_tools_singularity/blocklist`, naming the rule and pattern. The model
    gets a neutral "blocked" message.

What the doc leaves open, and the choices made here:

- **Harness**: CAIS runs each model in its provider's CLI agent (Claude Code, Codex CLI, ...). Here it is inspect's
  `react()` agent. `truncation="auto"` drops old turns when the context fills up.
- **Prompt**: the HLE answer format (`Explanation / Answer / Confidence`, upstream `system_mc`) is moved into the
  agent's instructions, together with a short description of the tools. The user turn holds only the question. The
  agent ends by calling `submit()`, and only the submitted text is graded.
- **No submission**: an agent stopped before it calls `submit()`, by the message limit for example, is graded as giving
  no answer, so incorrect, with the confidence of 100 that HLE gives when none is stated. Its last turn is not graded.
  The sample's store has `domyn_inspect/submitted`, to count these.
- **Budgets**: task args, by default 100 messages per sample (`message_limit`), 300 s per
  bash/python call, per search and per page fetched (`tool_timeout`), and queries refused from 8 words copied from the
  question (`verbatim_span_words`).
- **Search backend**: the Brave Search API (`BRAVE_API_KEY`). The samples of a run share the plan's rate limit, so a
  slow plan makes a slow run: at 1 request/s, 1,000 samples of 10 searches take almost 3 hours of searching.
- **Fetch User-Agent**: `USER_AGENT_ID`, required with `web=true`. Sites such as Wikipedia refuse generic
  clients (HTTP 403). The [Wikimedia policy](https://foundation.wikimedia.org/wiki/Policy:User-Agent_policy) asks for
  a client name with contact details, e.g. `domyn-eval-hle/1.0 (https://your.site; you@example.org)`.
- **Grading**: the same judge and metrics as domyn-inspect's `hle_single_judge`: hle/accuracy, hle/stderr, hle/cerr
  and hle/unscored. An unparseable grade is asked again, up to 3 attempts in all (upstream's default is 1), as the
  other judge-graded tasks of this repo do. Sample metadata carries `partition`, for a reasoning/knowledge split.
- **Baseline**: with `code=false` (and `web=false`), the task is `hle_single_judge` on the same questions: upstream's
  system message, one generation, the same judge.

Scores are not directly comparable with published HLE-Diamond (web+code) numbers. The harness, the search backend and
the judge all differ.

## Task arguments

- **`code`**: default `true`. `bash` and `python` in the sandbox.
- **`web`**: default `false`. Adds `web_search` and `web_fetch`, and then needs `BRAVE_API_KEY`, `USER_AGENT_ID` and
  web access.
- **`message_limit`** (100), **`tool_timeout`** (300) and **`verbatim_span_words`** (8): the budgets, see above.
- **`dataset`**: `diamond` (default, pinned revision) or `hle` (`cais/hle` as upstream loads it).
- **`include_multi_modal`**: default `false`. Set it to `true` for multi-modal models.
- **`only_hle_verified_gold`**: `hle` only.
- **Other arguments:** `max_search_results` (20), `max_fetch_chars` (60,000), and `sif`, the sandbox image: by
  default `hle_tools_python3.11.16.sif` in domyn-inspect's image cache, `$INSPECT_SINGULARITY_SIF_DIR`.

## Sandbox image

With `code=true`, the task builds its image when it is missing ([`prepare.py`](prepare.py)), as
`scicode_singularity` does: `python:3.11.16-slim` plus the pinned requirements, with its `pip freeze` output saved at
`/hle_tools_pip_freeze.txt` inside the image. domyn-eval's prefetch creates each task on the login node, so the first
run builds it there, which takes a few minutes, and the job finds it in the cache. To rebuild it, delete the `.sif`.

## Web access from compute nodes

The web tools run in the eval process (domyn-inspect's), not in the sandbox. On a cluster whose compute nodes have no
internet, give the job a forward proxy: set `HTTPS_PROXY` and `HTTP_PROXY` (and the lowercase variants) to its URL,
and list the nodes serving the model and judge in `NO_PROXY`, so those requests stay direct. Run without a SLURM job,
on a node with internet, the suite needs no proxy.

`web_fetch` refuses hosts that resolve to a loopback, private or link-local address. A name the node cannot resolve is
left to the proxy, which should itself refuse internal destinations.

At task creation, `web=true` sends one Brave Search request, and fails the run if it gets no answer, the key is
rejected or the plan's quota is exhausted: a job without web access fails on its compute node before any generation.
Without the check, every search and fetch would fail with a tool error, and the agent would carry on and produce "code
and web tools" scores without the web. A web outage later in the run is not caught: count the failed web calls in the logs (`Search failed`,
`Fetch failed`).

## Data

`data/blocklist.json` and `data/requirements-tools.txt` are copied from
[centerforaisafety/hle](https://github.com/centerforaisafety/hle/tree/22ed3074b1e7b134bcbc09028d0ba320839b0655/docs)
at commit `22ed3074b1e7b134bcbc09028d0ba320839b0655` (MIT).

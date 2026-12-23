# BrowseComp (single judge)

[BrowseComp](https://arxiv.org/abs/2504.12516): 1,266 hard questions whose short answers take persistent web research
to find. This is upstream `inspect_evals/browse_comp` (inspect_evals 0.22.0) with the judge, the sandbox and the web
tools changed so it runs through domyn-eval on a cluster without Docker.

| Task | Setting | Tools | Sandbox | Internet at run time |
| --- | --- | --- | --- | --- |
| `inspect_evals/browse_comp_single_judge` | closed-book (default) | none | none | no |
| `inspect_evals/browse_comp_single_judge` (`web=true`) | browsing | `web_search`, `web_fetch` | none | yes |

The task needs a judge: the `grader` model role, which domyn-eval binds to the model config's `[judge]` endpoint.
Without it the run fails before the first generation. domyn-eval's recipes: `browse_comp` (closed-book) and
`browse_comp_web`.

## What happens to a sample

1. The question and answer are decrypted from upstream's sha-pinned CSV, as upstream does; the sample's metadata
   carries the question's `topic`. The CSV is cached by the prefetch, and loads offline after that.
2. The run stops before any generation if the `grader` role is unbound.
3. The question goes into upstream's query prompt (`Explanation`, `Exact Answer`, `Confidence`), then:
   - closed-book: one generation;
   - `web=true`: inspect's `react()` agent with `web_search` and `web_fetch`, which ends by calling `submit()`. The
     submitted text is graded, or the last turn if a limit stops the agent first.
4. Upstream's grading prompt goes to the `grader` role. Its `correct: yes|no` gives the score, its `confidence:` the
   confidence used by the calibration error.

Metrics: upstream's `browse_comp_accuracy` and `calibration_error` (expected calibration error, 10 bins), and
`browse_comp_ungraded`, the share of samples scored incorrect only because the judge gave no verdict. It should be 0:
otherwise check the judge before trusting the accuracy.

## Differences from upstream

- **Judge**: upstream grades with `scorer_model`, which defaults to the model under test. Here it is the `grader` role,
  required. Its verdict is read in any case and with Markdown around it (`**Correct:** yes`), where upstream takes only
  a bare `correct: yes|no` and scores the rest incorrect. Only the last line starting with `correct:` counts, not the
  same words in the reasoning or in a quoted answer, where upstream takes the first. After a reply without a verdict, the
  judge is reminded of the format, up to 3 calls in all (upstream: 1); then the sample is scored incorrect, as upstream
  does. Each score records `grader_attempts`, `graded`, `judge_stop_reason` and `judge_error`.
- **Sandbox**: none. Upstream asks for a Docker sandbox in both settings; only its `web_browser` uses it.
- **Web tools**: upstream's `web_search` (OpenAI's built-in search, Tavily or Google) and `web_browser` (headless
  Chromium in Docker) are replaced by domyn-inspect's [`web_search` and `web_fetch`](../../tools/web.py): Brave Search,
  and pages or PDFs fetched as Markdown, both in the eval process.
- **Anti-contamination policy** (`block_benchmark`, on by default): queries, search results, URLs (every redirect
  included) and fetched pages matching `browse[\s_-]?comp(?![a-z])` are refused, which covers the dataset's canary, its
  CSV, mirrors of the dataset and pages about the benchmark, but not "Browse companies". Each block is logged as an
  `InfoEvent` with source `browse_comp_single_judge/policy`. Upstream has no such filter.
- **No submission** (`web=true`): an agent stopped before it calls `submit()`, by the message limit for example, is
  graded on its last turn. Models often write their final answer there without calling the tool.
  The sample's store has `domyn_inspect/submitted`, to count these.
- **Agent prompt**: upstream's browsing prompt, naming `web_fetch` instead of `web_browser`, plus the instruction to
  submit the answer in the format the question asks for.

Scores with `web=true` are not comparable with published BrowseComp numbers: the agent, the search backend and the
judge differ. Closed-book scores are close to 0 for most models (gpt-4o: 0.6% in the paper).

## Task arguments

- **`web`**: default `false`. Adds `web_search` and `web_fetch`, which need `BRAVE_API_KEY` (Brave Search API) and
  `USER_AGENT_ID` (a client name with contact details, e.g. `my-eval/1.0 (https://your.site; you@example.org)`).
- **`message_limit`** (100) and **`tool_timeout`** (300 s per search and per page fetched): `web=true` only.
- **`max_search_results`** (20) and **`max_fetch_chars`** (60,000): `web=true` only.
- **`block_benchmark`**: default `true`, see above.

## Web access from compute nodes

The web tools run in the eval process. On a cluster whose compute nodes have no internet, give the job a forward
proxy: set `HTTPS_PROXY` and `HTTP_PROXY` (and the lowercase variants) to its URL, with the nodes serving the model
and judge in `NO_PROXY`. `web_fetch` refuses hosts that resolve to a non-public address, and leaves the names
the node cannot resolve to the proxy, which should itself refuse internal destinations. The samples of a run share the
Brave plan's rate limit, so a slow plan makes a slow run.

At task creation, `web=true` sends one Brave Search request and fails the run if it gets no
answer, the key is rejected or the plan's quota is exhausted, so a job without web access fails before any generation.

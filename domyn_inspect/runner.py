# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""Eval execution and dry-run display."""

from __future__ import annotations

import dataclasses
import logging
import os
import sys
from pathlib import Path
from typing import Any

import click

import domyn_inspect.provider  # noqa: F401
from domyn_inspect.config import DomynInspectConfig, ModelConfig, SamplingConfig, TasksConfig  # type: ignore


def _role_players(model_cfg: DomynInspectConfig) -> dict[str, tuple[str, ModelConfig]]:
    """The section playing each inspect model role, by role.

    Any task that calls ``get_model(role=...)`` gets the model playing that role.

    - ``user``: ``[user]`` if it is served, else ``[judge]``, else the model under test (**self-play**).
    - ``grader``: ``[judge]`` if it is served; without one, inspect falls back to the model under test.
    """
    judge, user = model_cfg.judge, model_cfg.user
    if user.is_served:
        players = {"user": ("user", user)}
    elif judge.is_served:
        players = {"user": ("judge", judge)}
    else:
        players = {"user": ("model", model_cfg.model)}
    if judge.is_served:
        players["grader"] = ("judge", judge)
    return players


def check_grader(tasks: list[Any], players: dict[str, tuple[str, ModelConfig]]) -> None:
    """Fail before ``eval_set`` when a task needs the ``grader`` role (``requires_grader``) and no ``[judge]`` plays it.

    The task's own ``require_grader()`` solver stops the run only when ``fail_on_error`` makes its error fatal; with
    ``fail_on_error = false`` every sample would be scored as errored and the run would report success.
    """
    from domyn_inspect.grader import requires_grader

    if "grader" in players:
        return
    needing = [task.display_name or task.name for task in tasks if requires_grader(task)]
    if needing:
        msg = f"{', '.join(needing)}: graded by the grader role, which needs a [judge] section in the model config"
        raise click.UsageError(msg)


def _build_model_roles(model_cfg: DomynInspectConfig, *, client_timeout: float) -> dict[str, Any]:
    """The inspect model roles, each on the model playing it (``_role_players``).

    A role samples with its table of its model's generation (e.g. ``[user.generation.user]``) over that model's
    selected mode, capped by its ``context.max_tokens``.
    """
    from inspect_ai.model import GenerateConfig, Model, get_model

    api_key = os.getenv("API_KEY", "") or os.getenv("_API_KEY", "") or "EMPTY"

    def _role_model(role: str, player: ModelConfig) -> Model:
        gen = player.generation
        params = gen.role(role)
        return get_model(
            f"domyn/{player.path}",
            base_url=player.url,
            api_key=api_key,
            config=GenerateConfig(
                temperature=params.temperature,
                top_p=params.top_p,
                presence_penalty=params.presence_penalty,
                frequency_penalty=params.frequency_penalty,
                max_tokens=gen.context.max_tokens or None,
                extra_body=sampling_extra_body(params) or None,
            ),
            max_retries=0,
            client_timeout=client_timeout,
            session_routing=bool(player.swarm_name),
        )

    return {role: _role_model(role, player) for role, (_, player) in _role_players(model_cfg).items()}


def _role_sampling(model: Any) -> str:  # noqa: ANN401 - an inspect Model, imported lazily
    """The sampling params a role sends, for the log: those set, plus extra_body's."""
    config = model.config.model_dump(include={"temperature", "top_p", "presence_penalty", "frequency_penalty"})
    params = {**config, "max_tokens": model.config.max_tokens, **(model.config.extra_body or {})}
    return ", ".join(f"{key}={value}" for key, value in params.items() if value is not None)


def effective_max_tokens(tasks_cfg: TasksConfig, model_cfg: DomynInspectConfig) -> int | None:
    """The max_tokens of every task whose entry sets none, or None to let the server budget each request.

    A tasks TOML's [inspect] max_tokens overrides the model's context max_tokens when it
    is > 0; otherwise the model's applies. A cap that fills the whole context window leaves no
    room for any prompt, so it is dropped and vLLM budgets each request as
    max_model_len - prompt_tokens.
    """
    context = model_cfg.model.generation.context
    tasks_max_tokens = tasks_cfg.inspect.max_tokens
    max_tokens = tasks_max_tokens if tasks_max_tokens and tasks_max_tokens > 0 else context.max_tokens
    if not max_tokens or max_tokens <= 0:
        return None
    window = context.max_model_len
    if max_tokens >= window:
        logging.getLogger(__name__).info(
            "max_tokens=%s fills the %s-token context window; omitting it so the server budgets each request",
            max_tokens,
            window,
        )
        return None
    return max_tokens


def sampling_extra_body(params: SamplingConfig) -> dict[str, Any]:
    """The vLLM sampling params with no OpenAI API field, sent in the request body as-is.

    top_k is one: inspect's OpenAI-compatible provider drops ``GenerateConfig.top_k``, so without it here vLLM
    samples with the model's default (no top-k when it ships no generation_config.json).
    """
    extra_body: dict[str, Any] = {}
    if params.top_k is not None:
        extra_body["top_k"] = params.top_k
    if params.min_p is not None:
        extra_body["min_p"] = params.min_p
    if params.repetition_penalty is not None:
        extra_body["repetition_penalty"] = params.repetition_penalty

    if params.chat_template_kwargs:
        extra_body["chat_template_kwargs"] = params.chat_template_kwargs
    return extra_body


def token_budget(model_cfg: DomynInspectConfig) -> dict[str, Any]:
    """The window the provider clamps each request's ``max_tokens`` to, and how it counts the prompt."""
    gen = model_cfg.model.generation
    return {
        "max_model_len": gen.context.max_model_len,
        "tokenizer_path": tokenizer_path(model_cfg),
        "chat_template_kwargs": gen.mode.chat_template_kwargs or {},
    }


def tokenizer_path(model_cfg: DomynInspectConfig) -> str:
    """The tokenizer prompts are counted with: ``context.tokenizer_path``, else the model's path."""
    context = model_cfg.model.generation.context
    return (context.tokenizer_path or model_cfg.model.path).rstrip("/")


def _task_params(name: str) -> list[str]:
    """The arguments the task registered as ``name`` takes; none for a name inspect does not know."""
    from inspect_ai._util.registry import registry_info, registry_lookup

    task = registry_lookup("task", name)
    return registry_info(task).metadata["params"] if task else []


def inject_prompt_limits(tasks_cfg: TasksConfig, model_cfg: DomynInspectConfig) -> TasksConfig:
    """``tasks_cfg`` with the prompt limit filled in for each task that cuts its prompts to the window.

    A task that takes ``max_prompt_tokens`` (LongBench v2) and whose entry sets none gets the window less the
    ``max_tokens`` it sends, and ``tokenizer``, the model's, unless the entry sets one. The limit is a task argument,
    so it is recorded in the eval log's task args.

    Raises:
        ValueError: If such a task sends no ``max_tokens`` below the window.
    """
    window = model_cfg.model.generation.context.max_model_len
    run_max_tokens = effective_max_tokens(tasks_cfg, model_cfg)
    entries = []
    for entry in tasks_cfg.tasks:
        params = _task_params(entry.task)
        task_args = dict(entry.task_args)
        if "max_prompt_tokens" in params and "max_prompt_tokens" not in task_args:
            # A run's max_tokens is a hard limit on the answer, so the prompt may have the rest of the window
            max_tokens = int(entry.generate.get("max_tokens") or run_max_tokens or 0)  # type: ignore[arg-type]
            if not 0 < max_tokens < window:
                msg = (
                    f"{entry.task} cuts its prompts to what max_tokens leaves of the {window}-token window: set "
                    "model.generation.context.max_tokens below the window, or the task's max_prompt_tokens"
                )
                raise ValueError(msg)
            task_args["max_prompt_tokens"] = window - max_tokens
        if task_args.get("max_prompt_tokens") is not None and "tokenizer" in params and "tokenizer" not in task_args:
            task_args["tokenizer"] = tokenizer_path(model_cfg)
        entries.append(dataclasses.replace(entry, task_args=task_args))
    return dataclasses.replace(tasks_cfg, tasks=entries)


def run_eval(
    tasks_cfg: TasksConfig,
    model_cfg: DomynInspectConfig,
    *,
    log_dir: str,
    limit: int | None = None,
) -> None:
    """Resolve tasks and run them via ``inspect_ai.eval_set()``."""
    from inspect_ai import eval_set
    from inspect_ai._util.http_defaults_httpx2 import DEFAULT_POOL_CONNECTIONS

    from domyn_inspect.resolver import resolve_tasks
    from domyn_inspect.token_budget import load_tokenizer

    # Some tasks call get_model() during instantiation (e.g. niah).
    # Set the env var so the model is available at resolve time.
    os.environ["INSPECT_EVAL_MODEL"] = f"domyn/{model_cfg.model.path}"

    # Before any model is built: inspect sizes each client's pool from this env var
    os.environ.setdefault(
        "INSPECT_HTTP_POOL_CONNECTIONS",
        str(max(model_cfg.inspect.num_threads or DEFAULT_POOL_CONNECTIONS, DEFAULT_POOL_CONNECTIONS)),
    )

    if model_cfg.inspect.tiktoken_model:
        os.environ["INSPECT_TIKTOKEN_MODEL"] = model_cfg.inspect.tiktoken_model

    # Ensure tiktoken uses a persistent shared cache
    os.environ.setdefault(
        "TIKTOKEN_CACHE_DIR",
        str(Path(__file__).resolve().parents[1] / ".cache" / "tiktoken"),
    )

    tasks_cfg = inject_prompt_limits(tasks_cfg, model_cfg)
    budget = token_budget(model_cfg)

    click.echo("Resolving tasks …")
    # Scorers come back final: errored-sample handling, group breakdown and dual scoring are applied by the resolver.
    resolved = resolve_tasks(tasks_cfg)

    # Build generation kwargs (only those explicitly set).
    gen_kwargs: dict[str, Any] = {}
    gen = model_cfg.model.generation
    gen_kwargs["temperature"] = gen.mode.temperature
    gen_kwargs["top_p"] = gen.mode.top_p
    # Set per task, not passed to eval_set: eval_set's config is merged over each task's own,
    # so it would override an entry's `generate = { max_tokens = N }`.
    max_tokens = effective_max_tokens(tasks_cfg, model_cfg)
    for entry, task in zip(tasks_cfg.tasks, resolved, strict=True):
        if max_tokens is not None and "max_tokens" not in entry.generate:
            task.config = task.config.model_copy(update={"max_tokens": max_tokens})
    if any(task.config.max_tokens for task in resolved):
        # The provider counts every prompt sent with a cap: no tokenizer fails the run here, not each sample
        load_tokenizer(budget["tokenizer_path"])
    gen_kwargs["presence_penalty"] = gen.mode.presence_penalty
    gen_kwargs["frequency_penalty"] = gen.mode.frequency_penalty
    gen_kwargs["extra_body"] = sampling_extra_body(gen.mode)

    http_timeout_s = float(tasks_cfg.inspect.request_timeout or model_cfg.general.request_timeout)
    gen_kwargs["timeout"] = int(http_timeout_s)
    gen_kwargs["max_retries"] = model_cfg.general.max_retries

    # The models any task gets from get_model(role="user") and get_model(role="grader")
    players = _role_players(model_cfg)
    check_grader(resolved, players)
    model_roles = _build_model_roles(model_cfg, client_timeout=http_timeout_s)
    for role, label in (("user", "User role"), ("grader", "Grader role")):
        if role in players:
            section, player = players[role]
            source = f"[{section}] {player.url}  ({_role_sampling(model_roles[role])})"
        else:
            source = "model-under-test (inspect default)"
        click.echo(f"{label:<11} -> {source}")

    click.echo(f"Running eval_set  ({len(resolved)} tasks, max_tasks={tasks_cfg.general.max_tasks}) …\n")

    click.echo(
        f"Model name: {model_cfg.model.id}  "
        f"Model path: domyn/{model_cfg.model.path}  "
        f"Endpoint: {model_cfg.model.url}  "
        f"Max connections: {model_cfg.inspect.num_threads}  "
        f"Retry attempts: {tasks_cfg.general.retry_attempts}  "
        f"Retry wait: {tasks_cfg.general.retry_wait}s  "
        f"Log shared: {tasks_cfg.general.log_shared}  "
        f"Log dir: {log_dir}"
    )

    click.echo(
        f"HTTP: client_timeout={http_timeout_s}s  "
        f"model_retries={gen_kwargs['max_retries']} within {gen_kwargs['timeout']}s"
    )

    success, _ = eval_set(
        tasks=resolved,
        log_dir=log_dir,
        model=f"domyn/{model_cfg.model.path}",
        model_base_url=model_cfg.model.url,
        model_roles=model_roles,
        model_args={
            "max_retries": 0,
            "client_timeout": http_timeout_s,
            "budget": budget,
            "session_routing": bool(model_cfg.model.swarm_name),
        },
        max_tasks=tasks_cfg.general.max_tasks,
        max_connections=model_cfg.inspect.num_threads,
        retry_attempts=tasks_cfg.general.retry_attempts,
        retry_wait=tasks_cfg.general.retry_wait,
        log_shared=tasks_cfg.general.log_shared,
        fail_on_error=tasks_cfg.general.fail_on_error,
        score_on_error=True,
        log_dir_allow_dirty=True,
        limit=limit,
        display="log",
        log_level=os.environ.get("INSPECT_LOG_LEVEL", "info"),  # the log display's progress lines are INFO
        **gen_kwargs,
    )

    # Scores live in the .eval logs: the domyn-eval report driver reads them with inspect's log API.
    if not success:
        click.echo("Some tasks failed.  Check logs for details.", err=True)
        sys.exit(1)


def print_dry_run(
    tasks_cfg: TasksConfig,
    model_cfg: DomynInspectConfig,
    *,
    log_dir: str,
    limit: int | None = None,
) -> None:
    """Show what *would* be executed without actually running."""
    tasks_cfg = inject_prompt_limits(tasks_cfg, model_cfg)
    click.echo("\n[DRY-RUN]  The following tasks will be passed to eval_set():\n")
    for i, entry in enumerate(tasks_cfg.tasks, 1):
        label = entry.display_name or entry.task
        args_str = ", ".join(f"{k}={v}" for k, v in entry.task_args.items())
        gen_str = ", ".join(f"{k}={v}" for k, v in entry.generate.items())
        click.echo(f"  {i:>3}. {label}")
        if args_str:
            click.echo(f"       task_args: {args_str}")
        if gen_str:
            click.echo(f"       generate:  {gen_str}")

    click.echo(f"\n  Model:           {model_cfg.model.id}")
    for role, (section, player) in _role_players(model_cfg).items():
        click.echo(f"  {role.capitalize() + ':':<17}{player.path}  ([{section}] {player.url})")
    click.echo(f"  Log dir:         {log_dir}")
    click.echo(f"  Max tasks:       {tasks_cfg.general.max_tasks}")
    click.echo(f"  Max connections: {model_cfg.inspect.num_threads}")
    click.echo(f"  Retry attempts:  {tasks_cfg.general.retry_attempts}")
    click.echo(f"  Retry wait:      {tasks_cfg.general.retry_wait}s")
    click.echo(f"  Log shared:      {tasks_cfg.general.log_shared}")
    if limit is not None:
        click.echo(f"  Limit:           {limit}")

    # Generation
    gen = model_cfg.model.generation
    mode = gen.mode
    _window = gen.context.max_model_len
    _eff_max_tokens = effective_max_tokens(tasks_cfg, model_cfg)
    _mt = _eff_max_tokens if _eff_max_tokens is not None else f"auto (window {_window})"
    if (tasks_cfg.inspect.max_tokens or 0) > 0:
        _mt = f"{_mt} (tasks override; model {gen.context.max_tokens})"
    click.echo(
        f"\n  temperature={mode.temperature}  top_p={mode.top_p}  "
        f"top_k={mode.top_k}  min_p={mode.min_p}  "
        f"max_tokens={_mt}  "
        f"presence_penalty={mode.presence_penalty}  "
        f"repetition_penalty={mode.repetition_penalty}  "
        f"frequency_penalty={mode.frequency_penalty}"
    )

    click.echo(f"\nTotal: {len(tasks_cfg.tasks)} task(s)")
    click.echo("\nPass --run to execute.\n")

# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""Build the Singularity image hle_tools_singularity's code sandbox runs in.

CAIS's tools setting (``docs/evaluation-with-tools.md``): "Python 3.11.16 with a shell and the pinned requirements",
no extra task libraries. That is ``python:3.11.16-slim`` plus ``data/requirements-tools.txt``, with the resulting
``pip freeze`` saved at ``/hle_tools_pip_freeze.txt`` inside the image.

Built as a sandbox directory (pip needs a writable root), then packed into a ``.sif``: a ``.sif`` gets a writable
layer per sample, a sandbox directory on Lustre does not (see domyn-inspect's ``SingularitySandboxConfig``).

``hle_tools_singularity()`` calls :func:`prepare` when the image is missing, as ``scicode_singularity`` does. The
build needs internet, and gets it during domyn-eval's prefetch, which creates each task on the login node: the job
then finds the image in the cache. To rebuild it, delete the ``.sif``.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from filelock import FileLock

from domyn_inspect.sandboxes.singularity import images
from domyn_inspect.sandboxes.singularity.environment import SINGULARITY_COMMAND

SIF_NAME = "hle_tools_python3.11.16.sif"

BASE_IMAGE = "docker://python:3.11.16-slim"
REQUIREMENTS = Path(__file__).resolve().parent / "data" / "requirements-tools.txt"
VERSIONS_FILE = "hle_tools_pip_freeze.txt"
# pip's scratch space: --containall's /tmp is a small tmpfs, too small for the scientific wheels
PIP_TMP = "pip-tmp"


def default_sif_path() -> Path:
    """In domyn-inspect's image cache (``$INSPECT_SINGULARITY_SIF_DIR``, see ``images.cache_dir()``)."""
    return images.cache_dir() / SIF_NAME


def prepare(sif_path: Path) -> Path:
    """Build the image at ``sif_path`` unless it is there already; return it."""
    if sif_path.exists():
        return sif_path
    sif_path.parent.mkdir(parents=True, exist_ok=True)
    # serialises concurrent builds sharing the cache
    with FileLock(str(sif_path) + ".lock", timeout=images.LOCK_TIMEOUT_SECONDS):
        if sif_path.exists():
            return sif_path
        return _build(sif_path)


def _exec(sandbox_dir: Path, *command: str, writable: bool = False) -> subprocess.CompletedProcess[str]:
    flags = ["--writable", "--env", f"TMPDIR=/{PIP_TMP}"] if writable else []
    return subprocess.run(
        [
            SINGULARITY_COMMAND,
            "exec",
            *flags,
            "--containall",
            "--no-mount",
            "home,cwd",
            "--pwd",
            "/",
            str(sandbox_dir),
            *command,
        ],
        check=True,
        capture_output=not writable,
        text=True,
    )


def _build(sif_path: Path) -> Path:
    print(f"[hle_tools_singularity] building sandbox image: {sif_path}")
    sandbox_dir = sif_path.with_name(sif_path.stem + ".sandbox.partial")
    partial_sif = sif_path.with_name(sif_path.name + ".partial")
    shutil.rmtree(sandbox_dir, ignore_errors=True)
    partial_sif.unlink(missing_ok=True)

    subprocess.run([SINGULARITY_COMMAND, "build", "--sandbox", str(sandbox_dir), BASE_IMAGE], check=True)
    shutil.copy2(REQUIREMENTS, sandbox_dir / REQUIREMENTS.name)
    (sandbox_dir / PIP_TMP).mkdir()
    _exec(sandbox_dir, "pip", "install", "--no-cache-dir", "-r", f"/{REQUIREMENTS.name}", writable=True)
    shutil.rmtree(sandbox_dir / PIP_TMP)
    freeze = _exec(sandbox_dir, "pip", "freeze").stdout
    (sandbox_dir / VERSIONS_FILE).write_text(freeze)

    subprocess.run([SINGULARITY_COMMAND, "build", str(partial_sif), str(sandbox_dir)], check=True)
    partial_sif.rename(sif_path)
    shutil.rmtree(sandbox_dir, ignore_errors=True)
    print(f"[hle_tools_singularity] image ready: {sif_path}\n{freeze}")
    return sif_path

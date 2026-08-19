"""
file_utils.py
=============
Filesystem helpers shared across pipeline stages: workspace directory
management, JSON read/write, checkpoint markers for resumable runs,
disk-space checks, and a generic retry decorator.
"""

from __future__ import annotations

import functools
import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

from utils.logger import get_logger

logger = get_logger(__name__)

T = TypeVar("T")


class InsufficientDiskSpaceError(Exception):
    pass


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if it doesn't exist, return it as Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    tmp_path.replace(path)  # atomic on POSIX; near-atomic on Windows
    logger.debug(f"Saved JSON -> {path}")


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def stage_output_exists(path: str | Path) -> bool:
    """Used for resume logic: has this stage already produced its output?"""
    return Path(path).exists() and Path(path).stat().st_size > 0


def write_checkpoint(workspace_dir: str | Path, stage_name: str) -> None:
    """Mark a stage complete so `--resume` can skip it on a re-run."""
    ckpt_dir = ensure_dir(Path(workspace_dir) / ".checkpoints")
    (ckpt_dir / f"{stage_name}.done").write_text(str(time.time()))


def checkpoint_exists(workspace_dir: str | Path, stage_name: str) -> bool:
    return (Path(workspace_dir) / ".checkpoints" / f"{stage_name}.done").exists()


def clear_checkpoint(workspace_dir: str | Path, stage_name: str) -> None:
    ckpt = Path(workspace_dir) / ".checkpoints" / f"{stage_name}.done"
    if ckpt.exists():
        ckpt.unlink()


def check_disk_space(path: str | Path, required_gb: float = 2.0) -> None:
    """Raise if the filesystem containing `path` has less than `required_gb` free."""
    usage = shutil.disk_usage(Path(path).anchor or ".")
    free_gb = usage.free / 1e9
    if free_gb < required_gb:
        raise InsufficientDiskSpaceError(
            f"Only {free_gb:.2f} GB free at '{path}', need at least {required_gb} GB."
        )


def retry(times: int = 3, delay_seconds: float = 2.0, backoff: float = 2.0):
    """
    Decorator that retries a function on any exception, with exponential
    backoff. Used around flaky I/O (model downloads, file writes over
    network mounts, etc.).
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exc: Exception | None = None
            wait = delay_seconds
            for attempt in range(1, times + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:  # noqa: BLE001 - intentional broad retry
                    last_exc = exc
                    logger.warning(
                        f"Attempt {attempt}/{times} failed for {func.__name__}: {exc}"
                    )
                    if attempt < times:
                        time.sleep(wait)
                        wait *= backoff
            assert last_exc is not None
            raise last_exc

        return wrapper

    return decorator

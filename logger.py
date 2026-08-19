"""
logger.py
=========
Centralized logging setup using `rich` for colored console output, plus
helpers for stage timing and lightweight resource monitoring (CPU/RAM/
VRAM). Every pipeline stage should call `get_logger(__name__)` and wrap
its main body in `StageTimer`.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Iterator, Optional

from rich.console import Console
from rich.logging import RichHandler

_CONSOLE = Console()
_CONFIGURED = False


def setup_logging(level: str = "INFO") -> None:
    """Configure root logging once, using RichHandler for colored output."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=_CONSOLE, rich_tracebacks=True, show_path=False)],
    )
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)


@contextmanager
def StageTimer(stage_name: str, logger: Optional[logging.Logger] = None) -> Iterator[None]:
    """
    Context manager that logs the start/end of a pipeline stage along with
    elapsed wall-clock time. Also logs the exception (without swallowing it)
    if the stage fails, so failures are visible in the same log stream.
    """
    log = logger or get_logger("stage_timer")
    log.info(f"[bold cyan]▶ Starting stage:[/] {stage_name}")
    start = time.time()
    try:
        yield
    except Exception:
        elapsed = time.time() - start
        log.exception(f"[bold red]✘ Stage failed:[/] {stage_name} after {elapsed:.1f}s")
        raise
    else:
        elapsed = time.time() - start
        log.info(f"[bold green]✔ Finished stage:[/] {stage_name} in {elapsed:.1f}s")


def log_resource_usage(logger: Optional[logging.Logger] = None) -> None:
    """Best-effort CPU/RAM/VRAM snapshot. Silently no-ops if psutil/torch are absent."""
    log = logger or get_logger("resources")
    parts = []
    try:
        import psutil

        vm = psutil.virtual_memory()
        parts.append(f"CPU {psutil.cpu_percent():.0f}%")
        parts.append(f"RAM {vm.percent:.0f}% ({vm.used / 1e9:.1f}/{vm.total / 1e9:.1f} GB)")
    except ImportError:
        pass

    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            used_gb = (total - free) / 1e9
            total_gb = total / 1e9
            parts.append(f"VRAM {used_gb:.1f}/{total_gb:.1f} GB")
    except Exception:
        pass

    if parts:
        log.debug("Resources: " + " | ".join(parts))

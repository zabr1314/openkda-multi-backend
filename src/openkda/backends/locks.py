# Copyright 2026 OpenKDA Contributors
# SPDX-License-Identifier: Apache-2.0

"""Cross-process accelerator lease locks using POSIX flock (zero pynvml)."""

from __future__ import annotations

import fcntl
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def _default_lock_dir() -> Path:
    return Path(tempfile.gettempdir()) / f"openkda_locks_{os.getuid()}"


def _lock_path(vendor: str, device_id: str | int, lock_dir: Path | None = None) -> Path:
    base = lock_dir if lock_dir is not None else _default_lock_dir()
    safe_vendor = "".join(c if c.isalnum() or c in "-_" else "_" for c in vendor)
    safe_dev = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(device_id))
    return base / f"{safe_vendor}_{safe_dev}.lock"


def try_lock_device(
    vendor: str,
    device_id: str | int,
    *,
    lock_dir: Path | None = None,
) -> int | None:
    """Attempt a non-blocking exclusive POSIX flock on an accelerator lease file."""
    path = _lock_path(vendor, device_id, lock_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    try:
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode("ascii"))
    except OSError:
        unlock_device(fd)
        raise
    return fd


def unlock_device(fd: int) -> None:
    """Release an accelerator lease acquired via :func:`try_lock_device`."""
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


@contextmanager
def device_lock(
    vendor: str,
    device_id: str | int,
    *,
    lock_dir: Path | None = None,
) -> Iterator[Path]:
    """Context manager acquiring an exclusive non-blocking accelerator lease."""
    path = _lock_path(vendor, device_id, lock_dir)
    fd = try_lock_device(vendor, device_id, lock_dir=lock_dir)
    if fd is None:
        raise RuntimeError(
            f"Accelerator {vendor}:{device_id} is currently locked by another process ({path})."
        )
    try:
        yield path
    finally:
        unlock_device(fd)

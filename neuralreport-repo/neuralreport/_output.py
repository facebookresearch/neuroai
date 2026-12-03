# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pinned no-follow directory writes shared by report and offline publication."""

import contextlib
import os
import secrets
import stat
import typing as tp
from pathlib import Path

from ._utils import shared_umask

_CACHE_METADATA_MAX_BYTES = 8 * 1024 * 1024

_DIRECTORY_WRITES_SUPPORTED = (
    os.open in os.supports_dir_fd
    and os.mkdir in os.supports_dir_fd
    and hasattr(os, "O_NOFOLLOW")
    and hasattr(os, "O_DIRECTORY")
)


def open_child_directory(parent_fd: int, name: str) -> int:
    """Create/open one directory entry without following a planted symlink."""
    try:
        os.mkdir(name, dir_fd=parent_fd)
    except FileExistsError:
        pass
    return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)


@contextlib.contextmanager
def open_output_directory(root: Path, directory: Path) -> tp.Iterator[int]:
    """Pin a validated directory under an existing root for every output write."""
    relative = directory.relative_to(root)
    if ".." in relative.parts:
        raise ValueError("Output directory must stay within its publication root")
    if not _DIRECTORY_WRITES_SUPPORTED:
        raise OSError("Safe report publication requires no-follow directory handles")
    with shared_umask(root, directory), contextlib.ExitStack() as stack:
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        stack.callback(os.close, fd)
        for component in relative.parts:
            fd = open_child_directory(fd, component)
            stack.callback(os.close, fd)
        yield fd


@contextlib.contextmanager
def open_existing_directory(root: Path | int, directory: Path) -> tp.Iterator[int]:
    """Pin a source directory; fd-rooted paths must be relative to the borrowed handle."""
    relative = directory if isinstance(root, int) else directory.relative_to(root)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Source directory must stay within its root")
    if not _DIRECTORY_WRITES_SUPPORTED:
        raise OSError("Safe report access requires no-follow directory handles")
    with contextlib.ExitStack() as stack:
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = (
            os.open(".", flags, dir_fd=root)
            if isinstance(root, int)
            else os.open(root, flags)
        )
        stack.callback(os.close, fd)
        for component in relative.parts:
            fd = os.open(component, flags, dir_fd=fd)
            stack.callback(os.close, fd)
        yield fd


def read_bytes_at(
    directory_fd: int,
    name: str,
    *,
    offset: int = 0,
    length: int | None = None,
    max_bytes: int | None = None,
) -> bytes:
    """Read a regular entry or an exact byte range through its pinned parent."""
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Source name must be one directory entry")
    if (
        type(offset) is not int
        or offset < 0
        or (length is not None and (type(length) is not int or length < 0))
        or (max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0))
    ):
        raise ValueError("Source byte range must use nonnegative integers")
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Source entry must be a regular file")
        if offset > info.st_size or (
            length is not None and offset + length > info.st_size
        ):
            raise ValueError("Source byte range exceeds the file size")
        size = info.st_size - offset if length is None else length
        if max_bytes is not None and size > max_bytes:
            raise ValueError("Source entry exceeds its metadata inspection budget")
        if length is None:
            stream.seek(offset)
            data = stream.read() if max_bytes is None else stream.read(max_bytes + 1)
            if max_bytes is not None and len(data) > max_bytes:
                raise ValueError(
                    "Source entry grew beyond its metadata inspection budget"
                )
            return data
        data = os.pread(stream.fileno(), length, offset)
        if len(data) != length:
            raise ValueError("Source byte range was truncated while reading")
        return data


def read_text_at(directory_fd: int, name: str) -> str:
    """Read a UTF-8 source entry through its pinned parent."""
    return read_bytes_at(directory_fd, name).decode("utf-8")


@contextlib.contextmanager
def stage_text_at(directory_fd: int, name: str, content: str) -> tp.Iterator[str]:
    """Flush a sibling temporary file without changing the published entry."""
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Output name must be one directory entry")
    temporary = f".{name}.{secrets.token_hex(8)}.tmp"
    fd = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
        0o666,
        dir_fd=directory_fd,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        yield temporary
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary, dir_fd=directory_fd)


def write_text_at(directory_fd: int, name: str, content: str) -> None:
    """Atomically replace an entry in a pinned directory, never its link target."""
    with stage_text_at(directory_fd, name, content) as temporary:
        os.replace(temporary, name, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)

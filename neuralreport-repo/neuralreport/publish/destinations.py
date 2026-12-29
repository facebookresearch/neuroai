# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import abc
import concurrent.futures
import contextlib
import errno
import importlib.metadata
import logging
import mimetypes
import os
import secrets
import shutil
import stat
import tempfile
import typing as tp
import urllib.parse
from pathlib import Path

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "neuralreport.publish_destinations"
VOLATILE_NAMES = frozenset({"index.html", "index.manifest.json", "publish-state.json"})

_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".parquet": "application/vnd.apache.parquet",
    ".ico": "image/x-icon",
}


def content_type(rel: str) -> str:
    """The ``Content-Type`` to serve *rel* with (by extension)."""
    suffix = Path(rel).suffix.lower()
    if suffix in _CONTENT_TYPES:
        return _CONTENT_TYPES[suffix]
    guessed, _ = mimetypes.guess_type(rel)
    return guessed or "application/octet-stream"


def check_key(rel: str) -> str:
    """Reject keys that could escape the destination root."""
    parts = rel.split("/")
    if (
        not rel
        or rel.startswith("/")
        or "\\" in rel
        or any(p in ("", ".", "..") for p in parts)
    ):
        raise ValueError(f"Refusing to publish unsafe key {rel!r}")
    return rel


class Destination(abc.ABC):
    """A writable tree that serves the published reports."""

    uri: str

    @abc.abstractmethod
    def read(self, rel: str) -> bytes | None:
        """The bytes stored at *rel*, or ``None`` when there is no such object."""

    @abc.abstractmethod
    def upload(self, files: tp.Sequence[tuple[Path, str]], *, jobs: int = 8) -> None:
        """Write every ``(local_path, rel)`` pair, overwriting existing objects."""

    @abc.abstractmethod
    def delete(self, rels: tp.Sequence[str]) -> None:
        """Remove the objects at *rels*; already-missing ones are ignored."""

    def write_bytes(self, rel: str, data: bytes) -> None:
        """Write *data* at *rel* (default: through a temporary local file)."""
        with tempfile.TemporaryDirectory(prefix="neuralreport-publish-") as tmp:
            local = Path(tmp) / Path(rel).name
            local.write_bytes(data)
            self.upload([(local, rel)], jobs=1)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.uri!r})"


# --------------------------------------------------------------------------- local


class LocalDestination(Destination):
    """A directory on a local or mounted filesystem.

    Every read, write and delete walks from the root through directory handles
    opened without following symlinks (``O_NOFOLLOW``), so a symlink anywhere
    below the root -- there beforehand or swapped in mid-publish -- makes the
    operation fail instead of reaching outside the root.  A write goes to an
    exclusive, randomly named temporary file beside its target and is renamed
    over it, so readers never see half a file.  The root itself is resolved
    once, when the destination is opened.
    """

    def __init__(self, root: str | Path, uri: str | None = None) -> None:
        self.root = Path(root).expanduser().resolve()
        self.uri = uri or self.root.as_uri()

    def _split(self, rel: str) -> tuple[list[str], str]:
        *parents, name = check_key(rel).split("/")
        return parents, name

    @contextlib.contextmanager
    def _directory(self, parents: list[str], *, create: bool) -> tp.Iterator[int]:
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
        with contextlib.ExitStack() as stack:
            fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            stack.callback(os.close, fd)
            for part in parents:
                if create:
                    with contextlib.suppress(FileExistsError):
                        os.mkdir(part, dir_fd=fd)
                fd = os.open(
                    part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd
                )
                stack.callback(os.close, fd)
            yield fd

    def _refuse(self, rel: str, exc: OSError) -> ValueError:
        return ValueError(
            f"Refusing {rel!r} under {self.root}: a path component is a symlink "
            f"or not a directory ({exc.strerror})"
        )

    def read(self, rel: str) -> bytes | None:
        parents, name = self._split(rel)
        try:
            with self._directory(parents, create=False) as fd:
                handle = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
                with os.fdopen(handle, "rb") as stream:
                    if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                        raise ValueError(f"{rel!r} under {self.root} is not a file")
                    return stream.read()
        except FileNotFoundError:
            return None
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                raise self._refuse(rel, exc) from exc
            raise

    def _copy(self, local: Path, rel: str) -> None:
        parents, name = self._split(rel)
        try:
            with self._directory(parents, create=True) as fd:
                temporary = f".{name}.{secrets.token_hex(8)}.part"
                handle = os.open(
                    temporary,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o666,
                    dir_fd=fd,
                )
                try:
                    with os.fdopen(handle, "wb") as out, Path(local).open("rb") as src:
                        shutil.copyfileobj(src, out, 1 << 20)
                    os.replace(temporary, name, src_dir_fd=fd, dst_dir_fd=fd)
                except BaseException:
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(temporary, dir_fd=fd)
                    raise
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                raise self._refuse(rel, exc) from exc
            raise

    def upload(self, files: tp.Sequence[tuple[Path, str]], *, jobs: int = 8) -> None:
        _run_parallel(lambda item: self._copy(*item), files, jobs)

    def delete(self, rels: tp.Sequence[str]) -> None:
        for rel in rels:
            parents, name = self._split(rel)
            try:
                with self._directory(parents, create=False) as fd:
                    os.unlink(name, dir_fd=fd)
            except FileNotFoundError:
                continue
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise self._refuse(rel, exc) from exc
                raise


# ------------------------------------------------------------------------------ S3


class S3Destination(Destination):
    """An S3 (or S3-compatible) ``bucket/prefix``, through ``boto3``."""

    def __init__(
        self,
        bucket: str,
        prefix: str = "",
        *,
        profile: str | None = None,
        endpoint_url: str | None = None,
        uri: str | None = None,
        client: tp.Any = None,
    ) -> None:
        if not bucket:
            raise ValueError(
                "An s3:// destination needs a bucket: s3://<bucket>/<prefix>"
            )
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.uri = uri or f"s3://{bucket}/{self.prefix}"
        if client is None:
            try:
                import boto3
            except ImportError as exc:  # pragma: no cover - depends on the env
                raise RuntimeError(
                    "Publishing to s3:// needs boto3: pip install boto3"
                ) from exc
            session = boto3.session.Session(profile_name=profile)
            # botocore default pool (10) < parallel upload concurrency
            from botocore.config import Config

            client = session.client(
                "s3", endpoint_url=endpoint_url, config=Config(max_pool_connections=64)
            )
        self._client = client

    def _key(self, rel: str) -> str:
        rel = check_key(rel)
        return f"{self.prefix}/{rel}" if self.prefix else rel

    @staticmethod
    def _extra_args(rel: str) -> dict[str, str]:
        extra = {"ContentType": content_type(rel)}
        if Path(rel).name in VOLATILE_NAMES:
            extra["CacheControl"] = "no-cache"
        return extra

    def read(self, rel: str) -> bytes | None:
        try:
            response = self._client.get_object(Bucket=self.bucket, Key=self._key(rel))
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            if code in ("NoSuchKey", "404", "NotFound"):
                return None
            raise
        return response["Body"].read()

    def upload(self, files: tp.Sequence[tuple[Path, str]], *, jobs: int = 8) -> None:
        def _one(item: tuple[Path, str]) -> None:
            local, rel = item
            self._client.upload_file(
                str(local), self.bucket, self._key(rel), ExtraArgs=self._extra_args(rel)
            )

        _run_parallel(_one, files, jobs)

    def write_bytes(self, rel: str, data: bytes) -> None:
        self._client.put_object(
            Bucket=self.bucket, Key=self._key(rel), Body=data, **self._extra_args(rel)
        )

    def delete(self, rels: tp.Sequence[str]) -> None:
        keys = [self._key(rel) for rel in rels]
        for start in range(0, len(keys), 1000):  # the DeleteObjects batch limit
            chunk = keys[start : start + 1000]
            response = self._client.delete_objects(
                Bucket=self.bucket,
                Delete={"Objects": [{"Key": k} for k in chunk], "Quiet": True},
            )
            errors = response.get("Errors") or []
            if errors:
                raise RuntimeError(
                    f"S3 delete failed for {len(errors)} keys: {errors[:3]}"
                )


# ------------------------------------------------------------------------ registry

Factory = tp.Callable[[str], Destination]


def _local_factory(uri: str) -> Destination:
    parsed = urllib.parse.urlparse(uri)
    if parsed.netloc not in ("", "localhost"):
        raise ValueError(f"file:// destinations must be local paths, got {uri!r}")
    return LocalDestination(urllib.parse.unquote(parsed.path), uri=uri)


def _s3_factory(uri: str) -> Destination:
    parsed = urllib.parse.urlparse(uri)
    query = urllib.parse.parse_qs(parsed.query)
    unknown = set(query) - {"profile", "endpoint_url"}
    if unknown:
        raise ValueError(f"Unknown s3:// options {sorted(unknown)} in {uri!r}")
    return S3Destination(
        parsed.netloc,
        urllib.parse.unquote(parsed.path),
        profile=query.get("profile", [None])[-1],
        endpoint_url=query.get("endpoint_url", [None])[-1],
        uri=uri,
    )


_FACTORIES: dict[str, Factory] = {
    "file": _local_factory,
    "s3": _s3_factory,
}


def register_destination(scheme: str, factory: Factory) -> None:
    """Register (or replace) the *factory* that opens ``<scheme>://`` URIs."""
    _FACTORIES[scheme.lower()] = factory


def schemes() -> list[str]:
    """Every scheme :func:`open_destination` accepts (built-in and plugged in)."""
    return sorted({*_FACTORIES, *(ep.name for ep in _entry_points())})


def _entry_points() -> list[importlib.metadata.EntryPoint]:
    return list(importlib.metadata.entry_points(group=ENTRY_POINT_GROUP))


def open_destination(uri: str) -> Destination:
    """Open the destination *uri* names (a bare path is a local directory)."""
    scheme = urllib.parse.urlparse(uri).scheme.lower()
    if not scheme:
        return LocalDestination(uri)
    factory = _FACTORIES.get(scheme)
    if factory is None:
        for ep in _entry_points():
            if ep.name.lower() == scheme:
                factory = ep.load()
                break
    if factory is None:
        raise ValueError(
            f"No publish destination handles {scheme}:// (known: {', '.join(schemes())})"
        )
    return factory(uri)


def _run_parallel(
    func: tp.Callable[[tuple[Path, str]], None],
    items: tp.Sequence[tuple[Path, str]],
    jobs: int,
) -> None:
    if jobs <= 1 or len(items) <= 1:
        for item in items:
            func(item)
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for future in concurrent.futures.as_completed(
            [pool.submit(func, i) for i in items]
        ):
            future.result()  # worker exceptions

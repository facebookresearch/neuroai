# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import fnmatch
import functools
import importlib.util
import json
import logging
import os
import shutil
import stat
import struct
import subprocess
import tempfile
import time
import typing as tp
import urllib.parse
import urllib.request
import uuid
import zipfile
import zlib
from abc import abstractmethod
from pathlib import Path, PurePosixPath

import mne
import pydantic
from tqdm import tqdm

from neuralset.base import MissingRequirementError, PathLike, _Module

logger = logging.getLogger(__name__)


def ensure_study_symlink(studies_root: Path, link_name: str, target_name: str) -> None:
    """Create ``studies_root/link_name -> target_name`` symlink if absent.

    Used when multiple study classes share one physical data directory.  The
    target directory is created if it does not yet exist so that the symlink is
    valid even before data has been downloaded.

    Parameters
    ----------
    studies_root:
        Root folder that contains per-study subdirectories (value of
        ``NEURALSET_STUDY_FOLDER``).
    link_name:
        Name of the symlink to create (typically the subclass name, e.g.
        ``"Shirazi2024HbnVideo"``).
    target_name:
        Name of the directory to point at (typically the parent class name,
        e.g. ``"Shirazi2024Hbn"``).  A *relative* symlink is created so the
        link stays valid if the studies root is moved.
    """
    target = studies_root / target_name
    symlink = studies_root / link_name
    target.mkdir(parents=True, exist_ok=True)
    if symlink.is_symlink():
        return
    if symlink.exists():
        logger.warning(
            "%s exists as a real directory, not a symlink — data will not resolve to %s.",
            symlink,
            target_name,
        )
    else:
        symlink.symlink_to(target_name)  # relative, portable
        logger.info("Created symlink %s -> %s", symlink, target_name)


@contextlib.contextmanager
def success_writer(
    fname: str | Path,
    suffix: str = "_success.txt",
    success_msg: str = "done",
    overwrite: bool = False,
):
    """Look for a file ending with ``suffix`` indicating ``fname`` has
    already been processed and create it after the encapsulated block
    succeeds.

    When ``overwrite`` is True an existing marker is reported as absent (the
    yielded value is False), so callers re-run the guarded work.  The marker is
    cleared before the block runs and only rewritten once it returns, so a
    re-run that dies partway never leaves behind a marker claiming the work
    finished.

    Examples
    --------

    >>> fname = './test.txt'
    >>> for _ in range(2):
    >>>     with success_writer(fname) as success:
    ...         if not success:
    ...             print(fname)
    ./test.txt
    """
    success_fname = Path(str(Path(fname).with_suffix("")) + suffix)
    already_done = success_fname.exists() and not overwrite
    if not already_done:
        success_fname.unlink(missing_ok=True)
    yield already_done
    if not already_done:
        success_fname.write_text(success_msg, encoding="utf8")


@contextlib.contextmanager
def temp_mne_data(path: Path, *, clear_dataset_configs: bool = False):
    """Context manager that temporarily redirects MNE's data path.

    Uses **only environment variables** so that concurrent processes on an
    NFS cluster never race on MNE's JSON config file.  ``mne.get_config``
    checks env-vars first, so this is sufficient for both MNE and MOABB
    path resolution.

    Parameters
    ----------
    path : Path
        Directory to use as ``MNE_DATA``.  Must already exist.
    clear_dataset_configs : bool
        If True, temporarily override dataset-specific MNE paths with ``path``.
        Used during MOABB download and load to ignore stale per-user settings.
    """
    if not path.exists():
        raise FileNotFoundError(f"MNE data path does not exist: {path}")

    saved_env: dict[str, str | None] = {}
    try:
        saved_env["MNE_DATA"] = os.environ.get("MNE_DATA")
        os.environ["MNE_DATA"] = str(path)

        if clear_dataset_configs:
            all_cfg = mne.get_config() or {}
            ds_keys = [
                k
                for k in all_cfg
                if k.startswith("MNE_DATASETS_") and k.endswith("_PATH")
            ]
            for k in ds_keys:
                saved_env[k] = os.environ.get(k)
                os.environ[k] = str(path)
        yield
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _apply_download_permissions(path: Path, identity: tuple[int, int]) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Downloaded output must be a regular file")
        if (info.st_dev, info.st_ino) != identity:
            raise ValueError("Downloaded output was replaced before applying permissions")
        probe = path.with_name(f".neuralfetch-permissions-{uuid.uuid4().hex}")
        probe_fd = os.open(
            probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o666
        )
        try:
            mode = stat.S_IMODE(os.fstat(probe_fd).st_mode) & 0o777
        finally:
            os.close(probe_fd)
            try:
                probe.unlink()
            except OSError:
                logger.warning(
                    "Could not remove permission probe %s", probe, exc_info=True
                )
        os.fchmod(fd, mode)
    finally:
        os.close(fd)


def download_file(
    url: str,
    destination: PathLike,
    headers: dict[str, str] | None = None,
    show_progress: bool = True,
    file_hash: str | None = None,
) -> None:
    """Download file from URL with optional progress reporting and custom headers.

    Parameters
    ----------
    url : str
        URL to download from
    destination : PathLike
        Where to save the downloaded file. Parent directories will be created if needed.
    headers : dict[str, str], optional
        Custom HTTP headers for the request (e.g., authorization tokens).
    show_progress : bool, optional
        Whether to show a tqdm download progress bar (default: True).
    file_hash : str, optional
        Expected checksum of the downloaded file in the format ``"algorithm:hexdigest"``
        (e.g. ``"md5:abc123"`` or ``"sha256:def456"``). When provided, pooch verifies
        the file after download and raises an error on mismatch.

    Notes
    -----
    On POSIX systems, newly transferred files receive normal creation permissions
    from the inherited umask and destination directory policy after the transfer
    and any requested checksum verification succeed. Incomplete temporary files
    remain private; cached files and failed transfers are unchanged. Other
    platforms retain Pooch's permission behavior.
    """
    import pooch

    permissions_supported = hasattr(os, "O_NOFOLLOW") and hasattr(os, "fchmod")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    logger.debug(f"Downloading {url} to {destination}")

    downloader = pooch.HTTPDownloader(
        headers=headers or {},
        progressbar=show_progress,
    )
    transferred = False
    downloaded_identity: tuple[int, int] | None = None

    def tracked_download(url: str, output_file: tp.Any, pooch: tp.Any) -> None:
        nonlocal transferred, downloaded_identity
        if destination.is_symlink():
            raise ValueError("Download destination must not be a symlink")
        downloader(url, output_file, pooch)
        info = os.stat(output_file, follow_symlinks=False)
        downloaded_identity = (info.st_dev, info.st_ino)
        transferred = True

    result = pooch.retrieve(
        url=url,
        known_hash=file_hash,
        fname=destination.name,
        path=destination.parent,
        downloader=tracked_download if permissions_supported else downloader,
    )
    if transferred:
        if downloaded_identity is None:
            raise RuntimeError("Downloaded file identity was not recorded")
        _apply_download_permissions(Path(result), downloaded_identity)

    logger.debug(f"Download complete: {destination}")


def extract_zip(
    zip_path: PathLike,
    destination: PathLike | None = None,
    password: str | None = None,
    remove_after: bool = True,
    strip_root: bool = False,
) -> Path:
    """Extract zip file with optional password and cleanup.

    Parameters
    ----------
    zip_path : PathLike
        Path to the zip file to extract
    destination : PathLike, optional
        Where to extract files. If None, extracts to zip_path's parent directory.
    password : str, optional
        Password for encrypted zip files
    remove_after : bool, optional
        Whether to delete the zip file after extraction (default: True)
    strip_root : bool, optional
        If True and the zip contains a single top-level directory, strip that
        directory prefix so its contents land directly in ``destination``
        (default: False). Has no effect when the zip has multiple top-level
        entries or only files at the root level.

    Returns
    -------
    Path
        Path to the extraction destination
    """
    zip_path = Path(zip_path)

    if destination is None:
        destination = zip_path.parent
    else:
        destination = Path(destination)

    destination.mkdir(parents=True, exist_ok=True)

    logger.debug(f"Extracting {zip_path.name} to {destination}")

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        if password:
            zip_ref.setpassword(password.encode())

        if strip_root:
            names = zip_ref.namelist()
            top_entries = {n.split("/")[0] for n in names if n.strip("/")}
            if len(top_entries) == 1:
                root_prefix = top_entries.pop() + "/"
                for info in zip_ref.infolist():
                    stripped = info.filename.removeprefix(root_prefix)
                    if not stripped:
                        continue
                    target = destination / stripped
                    if info.is_dir():
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(zip_ref.read(info.filename))
            else:
                zip_ref.extractall(destination)
        else:
            zip_ref.extractall(destination)

    logger.debug("Extraction complete")

    if remove_after:
        zip_path.unlink()
        logger.debug(f"Removed {zip_path.name}")

    return destination


def download_and_extract(
    url: str,
    destination: PathLike,
    password: str | None = None,
    headers: dict[str, str] | None = None,
    show_progress: bool = True,
    keep_zip: bool = False,
) -> Path:
    """Download zip file and extract in one operation.

    Convenience function that downloads a zip file and immediately extracts it,
    optionally removing the zip file after extraction.

    Parameters
    ----------
    url : str
        URL to download zip file from
    destination : PathLike
        Where to extract the files
    password : str, optional
        Password for encrypted zip files
    headers : dict[str, str], optional
        Custom HTTP headers for the download request
    show_progress : bool, optional
        Show download progress (default: True)
    keep_zip : bool, optional
        Keep the zip file after extraction (default: False)

    Returns
    -------
    Path
        Path to the extraction destination
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp_file:
        tmp_path = Path(tmp_file.name)

    try:
        download_file(url, tmp_path, headers=headers, show_progress=show_progress)

        extract_zip(
            tmp_path,
            destination=destination,
            password=password,
            remove_after=True,
        )

        return destination

    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _retry(fetch: tp.Callable[[], tp.Any], name: str, max_attempts: int = 8) -> tp.Any:
    """What *fetch* returns, called again after a network error."""
    import aiohttp

    attempt = 1
    while True:
        try:
            return fetch()
        except (OSError, aiohttp.ClientError) as error:
            if attempt == max_attempts:
                raise
            logger.warning("Retrying %s after %r", name, error)
            time.sleep(2**attempt)
            attempt += 1


def _find_zip_member(fs: tp.Any, path: str, member: str) -> tuple[int, zipfile.ZipInfo]:
    """The position of a member's first byte in a remote zip, and its description."""
    with (
        fs.open(path, "rb", block_size=2**18) as remote,
        zipfile.ZipFile(remote) as archive,
    ):
        info = archive.getinfo(member)
        remote.seek(info.header_offset + 26)
        lengths = struct.unpack("<HH", remote.read(4))  # of the name and extra field
    return info.header_offset + 30 + sum(lengths), info


def _fetch_ranges(
    fs: tp.Any, path: str, starts: list[int], stops: list[int]
) -> list[bytes]:
    """The bytes of ranges of a remote file, each one whole."""
    chunks = fs.cat_ranges(
        [path] * len(starts), starts, stops, batch_size=16, on_error="raise"
    )
    for start, stop, chunk in zip(starts, stops, chunks):
        if len(chunk) != stop - start:  # cut short, or the server ignored the range
            raise OSError(f"{path}: {len(chunk)} bytes for bytes {start} to {stop}")
    return chunks


def fetch_zip_member(
    url: str, member: str, destination: PathLike, overwrite: bool = False
) -> None:
    """Download one file of a remote zip, by parallel ranges.

    A download that stopped goes on from where it was.

    Parameters
    ----------
    url : str
        URL of the zip, on a server that accepts range requests.
    member : str
        Name of the file in the zip, where it must be stored uncompressed.
    destination : PathLike
        Where to save the file.
    overwrite : bool, optional
        Whether to download a file that exists (default: False).
    """
    if any(importlib.util.find_spec(name) is None for name in ("fsspec", "aiohttp")):
        raise MissingRequirementError(
            "Files of remote zips are read over HTTP.\n  pip install 'fsspec[http]'"
        )
    import fsspec

    destination = Path(destination)
    if destination.exists() and not overwrite:
        return
    fs, path = fsspec.core.url_to_fs(url)
    find = functools.partial(_find_zip_member, fs, path, member)
    first, info = _retry(find, member)
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{member} of {url} is compressed: download the whole zip")
    last = first + info.file_size
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(f"{destination.name}.part")
    piece = 2**23
    with part.open("ab") as out:
        while (low := first + out.tell()) < last:
            starts = list(range(low, last, piece)[:64])
            stops = [min(start + piece, last) for start in starts]
            fetch = functools.partial(_fetch_ranges, fs, path, starts, stops)
            out.writelines(_retry(fetch, member))
    checksum = 0
    with part.open("rb") as f:
        while chunk := f.read(2**24):
            checksum = zlib.crc32(chunk, checksum)
    if checksum != info.CRC:
        part.unlink()
        raise RuntimeError(f"{member} of {url}: CRC {checksum}, expected {info.CRC}")
    part.replace(destination)


def run_parallel(
    fetch_fn: tp.Callable,
    jobs: list[tuple],
    nworkers: int,
) -> None:
    """Run ``fetch_fn(*job)`` for each job, in parallel using a thread pool.

    Parameters
    ----------
    fetch_fn : callable
        Function to call for each job.  Must accept the unpacked elements of
        each ``jobs`` tuple as positional arguments.
    jobs : list of tuple
        Each tuple is unpacked and passed to ``fetch_fn``.
    nworkers : int
        Maximum number of worker threads.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    if not jobs:
        return
    with ThreadPoolExecutor(max_workers=nworkers) as pool:
        futures = {pool.submit(fetch_fn, *job): job for job in jobs}
        for future in as_completed(futures):
            future.result()


def _globs_match(patterns: list[str], relpath: str) -> bool:
    """True if *relpath* matches any of *patterns* (openneuro-py glob semantics).

    ``relpath`` is a dataset-relative POSIX path. ``*``/``?``/``**`` follow
    ``fnmatch`` semantics (``*`` spans ``/`` as well, matching openneuro-py's
    documented behavior, so a pattern like ``sub-1/**/*run-01*`` keeps working).
    A pattern that names a directory (e.g. ``sub-01`` or ``sub-*``) also selects
    everything beneath it: each ancestor prefix of ``relpath`` is tested, so
    ``sub-01`` matches ``sub-01/eeg/x.set``.
    """
    rel = relpath.strip("/")
    parts = PurePosixPath(rel).parts
    candidates = [rel]
    # ancestor directory prefixes -> a folder pattern selects its whole subtree
    for i in range(1, len(parts)):
        candidates.append("/".join(parts[:i]))
    for pattern in patterns:
        pat = pattern.strip("/")
        if any(fnmatch.fnmatchcase(cand, pat) for cand in candidates):
            return True
    return False


class BaseDownload(_Module):
    """Abstract base class for all neuralfetch download backends.

    Subclasses must implement :meth:`_download`.  The public :meth:`download`
    method wraps ``_download`` with idempotency checks via a *success file*:
    subsequent calls with the same include/exclude selection are no-ops unless
    ``overwrite=True`` is passed. Changed selections reuse existing files via
    the backend's normal download behavior. Old markers without selection
    information are rechecked unless the backend guarantees a full download.

    Selective downloading is unified across backends via the ``include`` and
    ``exclude`` glob fields (dataset-relative POSIX globs). ``include`` empty
    means "everything"; ``exclude`` is applied after ``include`` and wins.
    Backends map these onto their native selection mechanism where possible
    (see :meth:`_selects`); backends with no usable native filter raise
    ``NotImplementedError`` when either field is set (see
    :meth:`_reject_selection_filters`).

    Parameters
    ----------
    study : str
        Dataset identifier (e.g. a Dandiset ID, Zenodo record, or study name).
    dset_dir : PathLike
        Root directory for the study.  The parent must already exist; this
        directory and the ``folder/`` sub-directory are created automatically.
    folder : str
        Name of the sub-directory inside *dset_dir* where raw files land.
        Defaults to ``"download"``.
    """

    study: str
    dset_dir: PathLike
    folder: str = "download"
    # dataset-relative POSIX globs; empty ``include`` means everything and
    # ``exclude`` is applied after ``include`` (exclude wins).
    include: list[str] = []
    exclude: list[str] = []

    _accept_legacy_success: tp.ClassVar[bool] = False
    _dl_dir: Path = pydantic.PrivateAttr()

    def _selects(self, relpath: PathLike | str) -> bool:
        """True if a dataset-relative path passes the include/exclude filter."""
        rel = str(relpath).strip("/")
        if self.exclude and _globs_match(self.exclude, rel):
            return False
        if not self.include:
            return True
        return _globs_match(self.include, rel)

    def _reject_selection_filters(self) -> None:
        """Raise if include/exclude is set on a backend with no native filter.

        Prevents the silent "filter ignored, whole dataset downloaded" failure
        mode.
        """
        if self.include or self.exclude:
            raise NotImplementedError(
                f"{type(self).__name__} does not support selective downloading; "
                "remove the include/exclude filters or use a backend that does."
            )

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        # check that parent folder exist and create download sub-folder
        dset_dir = Path(self.dset_dir).resolve()
        if not dset_dir.parent.exists():
            raise ValueError(f"Parent folder must exist for {dset_dir}")
        dset_dir.mkdir(exist_ok=True)
        self._dl_dir = dset_dir / self.folder
        self._dl_dir.mkdir(exist_ok=True, parents=True)

    def get_success_file(self) -> Path:
        cls_name = self.__class__.__name__.lower()
        study = self.study
        return self._dl_dir / f"{cls_name}_{study}_success_download.txt"

    def _selection_marker(self) -> str:
        return json.dumps(
            {"exclude": sorted(set(self.exclude)), "include": sorted(set(self.include))}
        )

    def _is_download_complete(self) -> bool:
        success_file = self.get_success_file()
        if not success_file.exists():
            return False
        marker = success_file.read_text(encoding="utf8")
        return marker == self._selection_marker() or (
            marker == "success"
            and self._accept_legacy_success
            and not self.include
            and not self.exclude
        )

    def _invalidate_success_file(self) -> None:
        self.get_success_file().unlink(missing_ok=True)

    @tp.final
    def download(self, overwrite: bool = False) -> None:
        selection = self._selection_marker()
        if not overwrite and self._is_download_complete():
            return
        self._invalidate_success_file()
        self._check_requirements()
        print(f"Downloading {Path(self.dset_dir).name} to {self._dl_dir}...")

        self._download(overwrite=overwrite)
        self.get_success_file().write_text(selection, encoding="utf8")
        print("Done!")

    @abstractmethod
    def _download(self, overwrite: bool = False) -> None:
        """Perform the actual transfer.

        ``overwrite`` requests a *forced* re-transfer: implementations must
        re-fetch/re-verify files rather than trusting mere on-disk existence
        (e.g. clear ``skip_existing`` guards, pass ``force_download``), so that
        a corrupted or partial download is repaired.
        """
        raise NotImplementedError


class S3(BaseDownload):
    """Download files from an S3 bucket via ``boto3``.

    Pure-Python implementation using the ``boto3`` SDK with parallel
    transfers via a thread pool.  No external CLI tools required.

    Parameters
    ----------
    bucket : str
        S3 bucket name (e.g. ``"physionet-open"``).
    prefix : str
        Key prefix to filter objects (e.g. ``"eegmat/1.0.0"``).
    anonymous : bool
        If True (default), use unsigned access.  When False, credentials
        are resolved from the standard boto3 chain (env vars, profile,
        instance metadata, etc.).
    profile : str or None
        Named AWS profile from ``~/.aws/config``.  Affects region,
        endpoint, and credential resolution for the boto3 session.
    files_with_destinations : list[tuple[str, str]]
        Pairs of ``(s3_key, local_path)`` for downloads that map S3 keys
        to arbitrary local paths rather than mirroring the S3 prefix
        structure. Local paths are resolved relative to ``output_dir``.
    output_dir : PathLike or None
        Explicit output directory for downloaded files. When ``None``
        (default), files are written to ``_dl_dir``.  Subclasses like
        ``Physionet`` use this to download into a temp directory before
        rearranging the result.
    aws_access_key_id : str or None
        Explicit AWS credentials for authenticated downloads.
    aws_secret_access_key : str or None
        Explicit AWS credentials for authenticated downloads.
    nworkers : int
        Number of parallel download threads.  Set to 1 to disable
        parallelism.
    skip_existing : bool
        If True (default), skip files that already exist locally.
    """

    requirements: tp.ClassVar[tuple[str, ...]] = ("boto3", "botocore")

    bucket: str
    prefix: str = ""
    anonymous: bool = True
    profile: str | None = None
    files_with_destinations: list[tuple[str, str]] = []
    output_dir: PathLike | None = None
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    nworkers: int = 8
    skip_existing: bool = True

    @property
    def _out(self) -> Path:
        """Effective output directory (``output_dir`` if set, else ``_dl_dir``)."""
        if self.output_dir is not None:
            return Path(self.output_dir)
        return self._dl_dir

    def _download(self, overwrite: bool = False) -> None:
        import boto3

        # ``overwrite`` forces re-transfer of every object, even those already
        # present locally.
        skip_existing = self.skip_existing and not overwrite

        session_kwargs: dict[str, tp.Any] = {}
        if self.profile:
            session_kwargs["profile_name"] = self.profile
        session = boto3.Session(**session_kwargs)

        config_kwargs: dict[str, tp.Any] = {}
        if self.anonymous:
            from botocore import UNSIGNED

            config_kwargs["signature_version"] = UNSIGNED

        if self.aws_access_key_id and self.aws_secret_access_key:
            s3 = session.resource(
                "s3",
                aws_access_key_id=self.aws_access_key_id,
                aws_secret_access_key=self.aws_secret_access_key,
                config=boto3.session.Config(**config_kwargs),
            )
        else:
            s3 = session.resource("s3", config=boto3.session.Config(**config_kwargs))
        bucket = s3.Bucket(self.bucket)

        if self.files_with_destinations:
            jobs = self._resolve_mapped(skip_existing)
        else:
            jobs = self._resolve_prefix(bucket, skip_existing)

        self._download_parallel(bucket, jobs)

    def _resolve_mapped(self, skip_existing: bool) -> list[tuple[str, Path]]:
        jobs: list[tuple[str, Path]] = []
        for s3_key, local_rel in self.files_with_destinations:
            if not self._selects(local_rel):
                continue
            local_path = (
                Path(local_rel)
                if Path(local_rel).is_absolute()
                else self._out / local_rel
            )
            if skip_existing and local_path.exists():
                continue
            jobs.append((s3_key, local_path))
        return jobs

    def _resolve_prefix(
        self, bucket: tp.Any, skip_existing: bool
    ) -> list[tuple[str, Path]]:
        jobs: list[tuple[str, Path]] = []
        for obj in bucket.objects.filter(Prefix=self.prefix):
            rel = obj.key
            if self.prefix:
                rel = obj.key[len(self.prefix) :].lstrip("/")
            if not rel:
                continue
            if not self._selects(rel):
                continue
            target = self._out / rel
            if skip_existing and target.exists():
                continue
            jobs.append((obj.key, target))
        return jobs

    def _download_parallel(self, bucket: tp.Any, jobs: list[tuple[str, Path]]) -> None:
        def _fetch(s3_key: str, local_path: Path) -> None:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            logger.debug("Downloading s3://%s/%s -> %s", self.bucket, s3_key, local_path)
            bucket.download_file(s3_key, str(local_path))

        run_parallel(_fetch, jobs, self.nworkers)


def _copy_hdf5(
    source: tp.Any, target: tp.Any, without: list[str], path: str = ""
) -> None:
    """Copy an open HDF5 group into another, except the members whose path matches a
    *without* glob."""
    import h5py

    for name, value in source.attrs.items():
        if h5py.check_ref_dtype(source.attrs.get_id(name).dtype) is None:
            target.attrs[name] = value  # a reference would point outside the file
    for name in source:
        relpath = f"{path}/{name}".lstrip("/")
        if _globs_match(without, relpath):
            continue
        link = source.get(name, getlink=True)
        if isinstance(link, h5py.SoftLink):
            target[name] = h5py.SoftLink(link.path)
        elif isinstance(source[name], h5py.Group):
            _copy_hdf5(source[name], target.create_group(name), without, relpath)
        else:
            source.copy(name, target, name=name)


class Dandi(BaseDownload):
    """Download a Dandiset from the DANDI Archive (dandiarchive.org).

    Uses the official ``dandi`` Python client (``pip install dandi``).

    Parameters
    ----------
    study : str
        Dandiset ID (e.g. ``"000026"`` or ``"000049"``).  Use the numeric
        identifier shown in the archive URL.
    version : str
        Dandiset version to download (default: ``"draft"`` for the latest).
    without : list of str
        Globs of HDF5 paths to leave out of the NWB files, whose other contents alone
        are transferred: e.g. ``["acquisition/ElectricalSeries*", "*/LFP"]`` for files
        holding terabytes of voltages beside their spikes. The files
        lose their object references: h5py reads them, pynwb may not. For whole files
        again, download with ``overwrite=True``.
    nworkers : int
        Files transferred in parallel.
    """

    requirements: tp.ClassVar[tuple[str, ...]] = ("dandi",)
    version: str = "draft"
    without: list[str] = []
    nworkers: int = 8

    def _selection_marker(self) -> str:
        marker = json.loads(super()._selection_marker())
        if self.without:
            marker["without"] = sorted(set(self.without))
        return json.dumps(marker)

    def _download(self, overwrite: bool = False) -> None:
        needed = ("fsspec", "aiohttp") if self.without else ()
        if any(importlib.util.find_spec(name) is None for name in needed):
            raise MissingRequirementError(
                "Dandi's without streams the NWB files over HTTP.\n"
                "  pip install 'fsspec[http]'"
            )
        import dandi.download  # type: ignore[import-not-found,import-untyped]

        selects = bool(self.include or self.exclude or self.without)
        urls = [f"https://dandiarchive.org/dandiset/{self.study}/{self.version}"]
        if selects:
            urls = self._download_trimmed(overwrite)
        if urls:
            dandi.download.download(
                urls,
                output_dir=str(self._dl_dir),
                existing="overwrite" if overwrite else "skip",
                jobs=self.nworkers,
                preserve_tree=True,
                get_metadata=not selects,
            )

    def _download_trimmed(self, overwrite: bool) -> list[str]:
        """Transfer the selected NWB files *without* the contents to leave out, and give
        the URLs of the selected files to take whole."""
        import joblib  # type: ignore[import-untyped]
        from dandi.dandiapi import (  # type: ignore[import-not-found,import-untyped]
            DandiAPIClient,
        )

        urls, jobs = [], []
        with DandiAPIClient() as client:
            for asset in client.get_dandiset(self.study, self.version).get_assets():
                if not self._selects(asset.path):
                    continue
                if self.without and asset.path.endswith(".nwb"):
                    url = asset.get_content_url(follow_redirects=1, strip_query=True)
                    jobs.append((asset.path, url, overwrite))
                else:
                    urls.append(f"dandi://DANDI/{self.study}@{self.version}/{asset.path}")
        # processes: HDF5 reads one file at a time in a process, whatever the threads
        fetch = joblib.delayed(self._fetch_trimmed)
        n_jobs = max(1, min(self.nworkers, len(jobs)))
        joblib.Parallel(n_jobs=n_jobs)(fetch(*job) for job in jobs)
        return urls

    def _fetch_trimmed(self, path: str, url: str, overwrite: bool) -> None:
        import fsspec
        import h5py

        target = self._dl_dir / self.study / path
        key, without = "neuralfetch_without", json.dumps(sorted(set(self.without)))
        if target.exists() and not overwrite:
            with h5py.File(target, "r") as f:
                if f.attrs.get(key, without) == without:  # not trimmed otherwise
                    return
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(f"{target.name}.part")  # renamed once complete
        cache = dict(cache_type="blockcache", cache_options={"maxblocks": 256})
        with (
            fsspec.open(url, "rb", block_size=2**22, **cache) as remote,
            h5py.File(remote, "r") as source,
            h5py.File(part, "w") as out,
        ):
            _copy_hdf5(source, out, self.without)
            out.attrs[key] = without
        part.replace(target)


class Datalad(BaseDownload):
    """Download datasets via DataLad and git-annex.

    Clones a git-annex repository into ``download/<repo_name>/`` and fetches
    its content with the ``datalad`` Python API. Selective downloading uses the
    inherited ``include``/``exclude`` globs; with no filters the whole dataset
    is fetched recursively. Subdataset metadata is installed before filtering,
    so even unselected subdatasets may be cloned, but their annexed content is
    not fetched. Authentication follows the repository URL's transport.

    Parameters
    ----------
    repo_url : str
        URL of the DataLad repository to clone.
    threads : int
        Number of parallel ``datalad get`` jobs (default: 1).
    include, exclude : list of str
        Dataset-relative POSIX globs selecting a subset to fetch. See
        :class:`BaseDownload`.
    """

    requirements: tp.ClassVar[tuple[str, ...]] = ("datalad>=1.8", "datalad-installer")
    # url of the datalad repo to clone
    repo_url: str
    # number of threads used for the datalad operations
    threads: int = 1

    @pydantic.computed_field  # type: ignore
    @property
    def repo_name(self) -> str:
        # retrieve name of the repo
        repo_name = Path(self.repo_url).name
        if Path(repo_name).suffix == ".git":
            repo_name = repo_name[:-4]
        return repo_name

    def _selected_paths(self, dataset: tp.Any) -> list[str]:
        """Select tracked files after subdataset metadata has been installed."""
        if not self.include and not self.exclude:
            return ["."]
        repo_root = Path(dataset.path)
        selected: list[str] = []
        for record in dataset.status(
            recursive=True,
            untracked="no",
            return_type="generator",
            result_renderer="disabled",
        ):
            if record["type"] not in {"file", "symlink"}:
                continue
            path = Path(record["path"])
            rel = path.relative_to(repo_root)
            if ".datalad" not in rel.parts and self._selects(rel.as_posix()):
                selected.append(str(path))
        return sorted(selected)

    def _download(self, overwrite: bool = False) -> None:
        """Clone the repository, discover subdatasets, and fetch selected content.

        DataLad reuses available annex content and retrieves missing files,
        including when ``overwrite=True``. Transfer failures propagate to the
        caller, so a failed download cannot be marked successful.
        """
        import datalad.api as dlad

        logging.getLogger("datalad").setLevel(logging.WARNING)
        repo_root = self._dl_dir / self.repo_name
        dataset = dlad.clone(source=self.repo_url, path=repo_root)

        dataset.get(".", recursive=True, get_data=False, jobs=self.threads)
        paths = self._selected_paths(dataset)
        if not paths:
            logger.warning("No files matched the selection under %s", repo_root)
            return
        logger.debug("datalad get %d path(s) under %s", len(paths), repo_root)
        dataset.get(paths, recursive=True, jobs=self.threads, data="anything")
        logger.info("Downloaded dataset in %s", repo_root)


class Gin(Datalad):
    """Download datasets from G-Node Infrastructure (gin.g-node.org).

    GIN-hosted repositories publish data via git-annex but their HTTPS
    clone URL (``https://gin.g-node.org/<owner>/<repo>.git``) does not
    expose ``.git/config`` to anonymous clients. As a result, the bare
    ``datalad clone`` step run by :class:`Datalad` sets ``annex-ignore``
    on the origin remote and every subsequent ``datalad get`` exits
    successfully having done nothing -- the working tree stays full of
    ~60-byte git-annex pointer files instead of real binary content.

    This backend works around the limitation by:

    1. Cloning the repo with the ``datalad`` API (same as :class:`Datalad`;
       only pointer files are materialized).
    2. Scanning the selected files (per the inherited ``include``/``exclude``
       globs) for git-annex pointers, in either representation: unlocked
       in-tree pointer files or locked symlinks into ``.git/annex/objects``.
    3. Registering ``https://gin.g-node.org/<owner>/<repo>/raw/<branch>/<relpath>``
       URLs against each annex key via datalad's ``AnnexRepo`` (``registerurl``).
       GIN serves annexed content over plain HTTPS at that path.
    4. Fetching the selected paths from the built-in ``web`` special remote via
       ``AnnexRepo.get(..., options=["--from=web"])``.

    Studies pass the same arguments as :class:`Datalad` (``repo_url``,
    ``include``/``exclude``, ``threads``) and additionally set ``branch=`` when
    the default branch is not ``master``. No other plumbing is required in the
    study class.

    Parameters
    ----------
    repo_url : str
        Full HTTPS clone URL, e.g.
        ``"https://gin.g-node.org/CUBRIC/WAND.git"``.
    branch : str
        Git branch served at ``/raw/<branch>/`` on GIN's HTTPS endpoint
        (default ``"master"``; some repos use ``"main"``).
    threads : int
        Number of parallel ``git annex get`` jobs (default 1).
    include, exclude : list of str
        Dataset-relative POSIX globs selecting a subset to fetch. Restricts the
        URL-registration scan as well, so we avoid registering the whole tree
        when only a subset is requested. See :class:`BaseDownload`.
    """

    branch: str = "master"

    @property
    def _https_base(self) -> str:
        """``https://...<repo>.git`` -> ``https://...<repo>/raw/<branch>``."""
        base = self.repo_url
        base = base.removesuffix(".git")
        return f"{base}/raw/{self.branch}"

    @staticmethod
    def _read_pointer_key(path: Path) -> str | None:
        """Return the git-annex key for *path*, or None if it's not a pointer.

        Handles both representations of an annexed file: an unlocked pointer
        file (a small ASCII file whose first line is
        ``"/annex/objects/<key>"``) and a locked symlink targeting
        ``.git/annex/objects/.../<key>``.
        """
        if path.is_symlink():
            target = os.readlink(path)
            if "/.git/annex/objects/" in target:
                # The annex key is the basename (also the parent dir name).
                return Path(target).name
            return None
        try:
            if path.stat().st_size > 256:
                return None
            with path.open("rb") as f:
                head = f.read(256)
        except OSError:
            return None
        if not head.startswith(b"/annex/objects/"):
            return None
        try:
            first_line = head.split(b"\n", 1)[0].decode("ascii")
        except UnicodeDecodeError:
            return None
        # bare "/annex/objects/<key>" or the hashed "/annex/objects/aB/Cd/<key>/<key>"
        return Path(first_line).name

    def _selected_pointers(self, repo_root: Path) -> list[tuple[str, Path]]:
        """``(annex_key, repo-relative path)`` for every selected pointer file.

        Walks the cloned working tree and keeps files whose dataset-relative
        path passes :meth:`_selects` and that are git-annex pointers, in either
        representation: unlocked in-tree pointer files or locked symlinks into
        ``.git/annex/objects``.
        """
        pairs: list[tuple[str, Path]] = []
        for path in sorted(repo_root.rglob("*")):
            if path.is_dir():  # real directories only; broken symlinks are files
                continue
            rel = path.relative_to(repo_root)
            if rel.parts and rel.parts[0] in {".git", ".datalad"}:
                continue
            if not self._selects(rel.as_posix()):
                continue
            key = self._read_pointer_key(path)
            if key is None:
                continue
            pairs.append((key, rel))
        return pairs

    def _register_urls(self, annex: tp.Any, pairs: list[tuple[str, Path]]) -> int:
        """Register a GIN web URL for every ``(key, relpath)`` pair. Returns count.

        Uses datalad's ``AnnexRepo`` (``registerurl``) rather than a raw
        ``git annex`` subprocess.
        """
        for key, rel in pairs:
            url = f"{self._https_base}/{rel.as_posix()}"
            annex.call_annex(["registerurl", key, url])
        return len(pairs)

    def _annex_get_web(self, annex: tp.Any, rels: list[Path]) -> None:
        """Fetch the given repo-relative paths from git-annex's ``web`` remote.

        Uses ``AnnexRepo.get`` (datalad renders its own download progress).
        ``web`` is a git-annex special remote, not a git remote, so it is
        passed via ``--from web`` (datalad's ``remote=`` only accepts git
        remotes and would raise ``RemoteNotAvailableError`` for ``web``).
        """
        if not rels:
            return
        annex.get(
            [rel.as_posix() for rel in rels],
            options=["--from", "web"],
            jobs=self.threads,
        )

    def _download(self, overwrite: bool = False) -> None:
        import datalad.api as dlad
        from datalad.support.annexrepo import AnnexRepo

        logging.getLogger("datalad").setLevel(logging.WARNING)
        repo_root = self._dl_dir / self.repo_name
        # clone only materializes pointer files: GIN's HTTPS remote is
        # annex-ignored, so datalad get would no-op (see class docstring).
        dlad.clone(source=self.repo_url, path=repo_root)
        annex = AnnexRepo(str(repo_root))

        pairs = self._selected_pointers(repo_root)
        print(f"Registering GIN web URLs for {len(pairs)} pointer files...", flush=True)
        n_registered = self._register_urls(annex, pairs)
        print(f"Registered {n_registered} GIN web URLs against annex keys", flush=True)

        self._annex_get_web(annex, [rel for _, rel in pairs])
        print("\nDownloaded Dataset", flush=True)


class Dataverse(BaseDownload):
    """Download the files of a dataset of a Dataverse installation (Harvard
    Dataverse, Recherche Data Gouv, ...).

    Lists the files of a dataset version through the Dataverse native API and
    downloads each selected one (``include`` / ``exclude`` on its path in the
    dataset) through the data access API, checked against the checksum the
    repository publishes. Zip archives are extracted where they land, then removed.

    Parameters
    ----------
    study : str
        Study name used for the success-file path.
    server : str
        Base URL of the installation (e.g. ``"https://dataverse.harvard.edu"``).
    persistent_id : str
        Persistent identifier of the dataset (e.g. ``"doi:10.57745/HNZBV9"``).
    version : str
        Dataset version (e.g. ``"1.1"``); default: the latest published one.
    max_retries : int
        Attempts per file (the access API redirects to object storage, whose
        connections can drop).
    """

    server: str
    persistent_id: str
    version: str = ":latest-published"
    max_retries: int = 3

    def _files(self) -> list[dict[str, tp.Any]]:
        """The file entries of the dataset version (``label``, ``directoryLabel``,
        ``dataFile``)."""
        query = urllib.parse.urlencode({"persistentId": self.persistent_id})
        url = (
            f"{self.server.rstrip('/')}/api/datasets/:persistentId/versions/"
            f"{self.version}/files?{query}"
        )
        with urllib.request.urlopen(url, timeout=120) as response:
            return json.loads(response.read().decode())["data"]

    def _download(self, overwrite: bool = False) -> None:
        for entry in self._files():
            data = entry["dataFile"]
            # tabular files are served as Dataverse's ingested copy unless asked
            original = bool(data.get("originalFileFormat"))
            name = data.get("originalFileName") if original else data["filename"]
            relpath = str(PurePosixPath(entry.get("directoryLabel") or "", name))
            if not self._selects(relpath):
                continue
            target = self._dl_dir / relpath
            if target.exists() and not overwrite:
                continue
            target.unlink(missing_ok=True)
            url = f"{self.server.rstrip('/')}/api/access/datafile/{data['id']}"
            if original:
                url += "?format=original"
            checksum = data.get("checksum") or {}
            algorithm = str(checksum.get("type", "")).lower().replace("-", "")
            value = checksum.get("value")
            file_hash = f"{algorithm}:{value}" if value else None
            for attempt in range(1, self.max_retries + 1):
                try:
                    download_file(url, target, file_hash=file_hash)
                    break
                except OSError:  # a dropped connection (requests' errors included)
                    if attempt == self.max_retries:
                        raise
                    logger.warning("Retrying %s (attempt %d failed)", url, attempt)
            if target.suffix == ".zip":
                extract_zip(target, destination=target.parent, remove_after=True)


class Donders(BaseDownload):
    """Download datasets from the Donders Repository (data.donders.ru.nl).

    Authenticates via WebDAV using credentials stored in environment variables.
    Obtain access at https://data.donders.ru.nl.

    Environment Variables
    ---------------------
    NEURALHUB_DONDERS_USER
        Your Donders account username.
    NEURALHUB_DONDERS_PASSWORD
        Your Donders account password.

    Parameters
    ----------
    study_id : str
        Donders collection identifier (e.g. ``"DSC_3011020.09_236"``).  Found
        in the collection URL on the Donders data portal.
    parent : str
        Parent collection path (default: ``"dccn"``).
    """

    _accept_legacy_success: tp.ClassVar[bool] = True

    parent: str = "dccn"
    study_id: str

    _user: str = pydantic.PrivateAttr()
    _password: str = pydantic.PrivateAttr()

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        user = os.environ.get("NEURALFETCH_DONDERS_USER")
        password = os.environ.get("NEURALFETCH_DONDERS_PASSWORD")
        if not user or not password:
            raise RuntimeError(
                "Donders requires user and password.\n"
                "Get them from https://data.donders.ru.nl/collections/di/dccn/DSC_3011020.09_236?0\n"
                "and export NEURALFETCH_DONDERS_USER and NEURALFETCH_DONDERS_PASSWORD."
            )
        self._user = user
        self._password = password

    def _download(self, overwrite: bool = False) -> None:
        self._reject_selection_filters()
        # ``overwrite`` is best-effort for the Donders WebDAV mirror: wget
        # already refetches over the existing tree.
        command = "wget -r -nH -np --cut-dirs=1"
        command += " --no-check-certificate -U Mozilla"
        command += f" --user={self._user} --password={self._password}"
        command += " https://webdav.data.donders.ru.nl/"
        command += f"{self.parent}/{self.study_id}/ -P {self.dset_dir}"
        command += ' -R "index.html*" -e robots=off'
        print("Running command : ", command)
        result = subprocess.run(command.split(), capture_output=True, text=True)
        print(result.stdout)
        print(result.stderr)
        if "Authentication Failed" in result.stderr:
            raise ValueError("Authentication Failed.")
        # donders download in the authorYEAR/study_code/
        # we want the content to be in authorYEAR/download/
        shutil.move(Path(self.dset_dir) / self.study, self._dl_dir)


dryad_msg = """Dryad API authentication required.
https://datadryad.org/stash/sessions/choose_login

How to generate a Dryad API token:
    1. Log in at datadryad.org.
    2. Click your name in the top-right corner and select "Edit profile".
    3. Under "API tokens", create a new token.
    4. Copy the generated Token value.
"""


class Dryad(BaseDownload):
    """Download datasets from Dryad (datadryad.org).

    Uses the Dryad v2 REST API with Bearer-token authentication.
    Automatically falls back to per-file downloads when the bulk endpoint
    is unavailable for large datasets.

    Environment Variables
    ---------------------
    NEURALHUB_DRYAD_TOKEN
        Dryad personal API token (alternative to ``token=`` parameter).

    Parameters
    ----------
    doi : str
        Dataset DOI (e.g. ``"10.5061/dryad.cz8w9gjjk"``).  Found on the
        dataset landing page on datadryad.org.
    token : str or None
        Dryad personal API token.  Falls back to ``NEURALHUB_DRYAD_TOKEN``
        when not provided.
    """

    doi: str  # e.g. "10.5061/dryad.cz8w9gjjk"
    token: str | None = None

    _DRYAD_API = "https://datadryad.org/api/v2"

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if not self.token:
            self.token = os.environ.get("NEURALFETCH_DRYAD_TOKEN")
        if not self.token:
            raise RuntimeError(
                "A Dryad API token is required.\n"
                "Please pass token= or export NEURALFETCH_DRYAD_TOKEN.\n" + dryad_msg
            )

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"}

    def _dryad_url(self, path: str) -> str:
        """Build a full Dryad URL, avoiding double /api/v2 prefixes."""
        if path.startswith("/api/v2"):
            return f"https://datadryad.org{path}"
        return f"{self._DRYAD_API}{path}"

    def _api_get(self, path: str) -> dict[str, tp.Any]:
        """Authenticated GET against the Dryad API."""
        import requests as req

        r = req.get(self._dryad_url(path), headers=self._auth_headers(), timeout=30)
        r.raise_for_status()
        return r.json()

    def _latest_version_files(self) -> list[dict[str, tp.Any]]:
        """Return the file list for the latest version of the dataset."""
        from urllib.parse import quote

        encoded = quote(f"doi:{self.doi}", safe="")
        versions = self._api_get(f"/datasets/{encoded}/versions")
        all_versions = versions.get("_embedded", {}).get("stash:versions", [])
        if not all_versions:
            raise RuntimeError(f"No versions found for DOI {self.doi}")
        latest = all_versions[-1]
        files: list[dict[str, tp.Any]] = []
        href: str | None = latest["_links"]["stash:files"]["href"]
        while href is not None:  # paginated, 20 files per page
            page = self._api_get(href)
            files += page.get("_embedded", {}).get("stash:files", [])
            href = page.get("_links", {}).get("next", {}).get("href")
        return files

    def _download(self, overwrite: bool = False) -> None:
        from urllib.parse import quote

        import requests as req

        # The bulk endpoint returns a zip of the whole dataset with no way to
        # filter, so selective downloads must go file-by-file.
        if self.include or self.exclude:
            self._download_individual_files(overwrite=overwrite)
            return

        encoded = quote(f"doi:{self.doi}", safe="")
        api_url = f"{self._DRYAD_API}/datasets/{encoded}/download"

        # Try the bulk download endpoint first (works for small datasets).
        tmp = Path(tempfile.mktemp(suffix=".bin"))
        try:
            try:
                download_file(
                    api_url, tmp, headers=self._auth_headers(), show_progress=False
                )
            except req.exceptions.HTTPError as e:
                if e.response is not None and e.response.status_code == 405:
                    self._download_individual_files(overwrite=overwrite)
                    return
                raise e
            try:
                extract_zip(tmp, self._dl_dir, remove_after=True)
                return
            except zipfile.BadZipFile:
                pass
        finally:
            if tmp.exists():
                tmp.unlink()

        self._download_individual_files(overwrite=overwrite)

    def _download_individual_files(self, overwrite: bool = False) -> None:
        """Download each file in the dataset individually."""
        files = self._latest_version_files()
        print(f"Downloading {len(files)} files individually from Dryad...")
        for i, f in enumerate(files, 1):
            name = f.get("path", f"file_{i}")
            if not self._selects(name):
                continue
            dl_href = f.get("_links", {}).get("stash:download", {}).get("href")
            if not dl_href:
                logger.warning(f"Skipping {name}: no download link")
                continue
            url = self._dryad_url(dl_href)
            dest = self._dl_dir / name
            is_zip = name.endswith(".zip")
            extracted_dir = self._dl_dir / Path(name).stem if is_zip else None
            already = dest.exists() or (
                extracted_dir is not None and extracted_dir.exists()
            )
            if already and not overwrite:
                print(f"  [{i}/{len(files)}] {name} already exists, skipping")
                continue
            print(f"  [{i}/{len(files)}] Downloading {name}...")
            digest_type = f.get("digestType", "")
            # sha-256 -> sha256
            digest_type = digest_type.replace("-", "")
            digest = f.get("digest", "")
            file_hash = f"{digest_type}:{digest}" if digest and digest_type else None
            download_file(
                url,
                dest,
                headers=self._auth_headers(),
                show_progress=True,
                file_hash=file_hash,
            )
            if is_zip:
                extract_zip(dest, self._dl_dir, remove_after=True)


class Eegdash(BaseDownload):
    """Download datasets from the EEGDash cloud archive.

    Thin wrapper over :class:`eegdash.EEGDashDataset`: record discovery, NEMAR
    git-annex resolution, the anonymous ``s3fs`` transfer of recordings, and
    sidecar fetching (from data.nemar.org via ``nemar-py``) are all delegated
    to eegdash's ``download_all``.

    Parameters
    ----------
    study : str
        Dataset identifier (e.g. ``"ds002718"``).
    dset_dir : PathLike
        Root directory for the study.
    database : str
        EEGDash database to query (``"eegdash"``, ``"eegdash_staging"``, …).
    subject : str | list[str] | None
        Restrict the download to these BIDS subject labels; ``None`` fetches
        the whole dataset. A list is sent to eegdash as an ``$in`` filter.
    """

    requirements: tp.ClassVar[tuple[str, ...]] = ("eegdash>=0.8.2",)
    database: str = "eegdash"
    subject: str | list[str] | None = None

    def _download(self, overwrite: bool = False) -> None:
        # ``overwrite`` is best-effort: eegdash's client manages its own cache
        # and refetches missing recordings on demand. Path globs are not
        # supported (use ``subject`` for subject-level selection).
        self._reject_selection_filters()
        from eegdash import EEGDashDataset  # type: ignore[import-not-found]

        kwargs: dict[str, tp.Any] = {}
        if self.subject is not None:
            kwargs["subject"] = self.subject
        EEGDashDataset(
            cache_dir=self._dl_dir,
            dataset=self.study,
            database=self.database,
            download=True,
            **kwargs,
        ).download_all()
        logger.info("Downloaded %s", self.study)


class Figshare(BaseDownload):
    """Download all files from a Figshare article (figshare.com).

    Fetches file metadata from the Figshare v2 public API and downloads
    each file into ``dset_dir/download/``.

    Parameters
    ----------
    study : str
        Figshare article ID (numeric string, e.g. ``"12345678"``).  Found
        in the article URL on figshare.com.
    skip_existing : bool
        If True (default), skip files that already exist locally and whose
        MD5 matches the Figshare metadata.  Existing files with a mismatched
        (or unverifiable) checksum are re-downloaded.
    max_retries : int
        Number of times to retry a file whose download is truncated or whose
        checksum does not match (guards against expired presigned URLs that
        return an error page instead of the file).
    """

    skip_existing: bool = True
    max_retries: int = 3

    @staticmethod
    def _md5(path: Path) -> str:
        import hashlib

        h = hashlib.md5()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def _download(self, overwrite: bool = False) -> None:
        import requests

        # ``overwrite`` re-downloads every file, including checksum-matching ones.
        skip_existing = self.skip_existing and not overwrite

        BASE_URL = "https://api.figshare.com/v2"
        r = requests.get(f"{BASE_URL}/articles/{self.study}/files?page_size=1000")
        r.raise_for_status()
        file_info = json.loads(r.text)

        for k in tqdm(file_info):
            if not self._selects(k["name"]):
                continue
            dest = self._dl_dir / k["name"]
            expected_md5 = k.get("computed_md5") or k.get("supplied_md5")

            if skip_existing and dest.exists():
                if expected_md5 is None or self._md5(dest) == expected_md5:
                    continue
                logger.warning(
                    "Checksum mismatch for existing %s; re-downloading.", k["name"]
                )

            last_err: str | None = None
            tmp = dest.with_name(dest.name + ".part")
            for _ in range(self.max_retries):
                url = f"{BASE_URL}/file/download/{k['id']}"
                with requests.get(url, stream=True) as response:
                    # A failed/expired download often returns a small XML/HTML error
                    # page with a 2xx-on-redirect body; validate before trusting it.
                    if response.status_code != 200:
                        last_err = f"HTTP {response.status_code}"
                        continue
                    with tmp.open("wb") as f:
                        for chunk in response.iter_content(1 << 20):
                            f.write(chunk)
                if expected_md5 is None or self._md5(tmp) == expected_md5:
                    tmp.replace(dest)
                    break
                last_err = (
                    f"checksum mismatch (got {tmp.stat().st_size} bytes, "
                    f"expected md5 {expected_md5})"
                )
                tmp.unlink()
            else:
                raise RuntimeError(
                    f"Failed to download {k['name']} from Figshare article "
                    f"{self.study} after {self.max_retries} attempts: {last_err}. "
                    "Refusing to save a corrupt file."
                )


globus_msg = """Globus authentication requires a service-account client ID and secret.

How to register a Globus service account:
    1. Log in at https://app.globus.org/settings/developers.
    2. Click "Register a service account or application credential for automation".
    3. Pick (or create) a project, then name your app (e.g. "neuralfetch").
    4. Copy the generated Client UUID.
    5. Under "Client Secrets", click "Add Client Secret" and copy the value
       (shown only once).
    6. Export NEURALFETCH_GLOBUS_CLIENT_ID and NEURALFETCH_GLOBUS_CLIENT_SECRET.
    7. Grant the service-account identity (<client_id>@clients.auth.globus.org)
       read permission on the target Globus Collection (handled by the
       collection owner, one-time).
"""


class Globus(BaseDownload):
    """Download datasets from a Globus Collection over HTTPS.

    Uses the ``globus-sdk`` service-account (confidential client) flow
    via the OAuth2 ``client_credentials`` grant, then streams files over
    HTTPS from the collection's HTTPS server.

    Environment Variables
    ---------------------
    NEURALFETCH_GLOBUS_CLIENT_ID
        UUID of a Globus service account registered by the user at
        https://app.globus.org/settings/developers.  Required.
    NEURALFETCH_GLOBUS_CLIENT_SECRET
        Client secret generated for that service account.  Required.

    Parameters
    ----------
    study : str
        Directory on the collection to pull, e.g. ``"/bn/99/97/38/r/"``.
        This directory is walked recursively and every file under it is
        downloaded into ``_dl_dir``, mirroring the remote layout.  Also
        used (with ``/`` stripped) as the tag for the success file, so
        ``"/bn/99/97/38/r/"`` becomes ``bn999738r``.
    collection_id : str
        UUID of the Globus Collection exposing the dataset.
    nworkers : int
        Number of parallel HTTPS download threads (default 4).
    skip_existing : bool
        If True (default), skip files that already exist locally.
    """

    requirements: tp.ClassVar[tuple[str, ...]] = ("globus-sdk>=4.5",)

    collection_id: str
    nworkers: int = 4
    skip_existing: bool = True

    _client_id: str = pydantic.PrivateAttr()
    _client_secret: str = pydantic.PrivateAttr()

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        client_id = os.environ.get("NEURALFETCH_GLOBUS_CLIENT_ID")
        client_secret = os.environ.get("NEURALFETCH_GLOBUS_CLIENT_SECRET")
        if not client_id or not client_secret:
            raise RuntimeError(
                "Globus service-account credentials are required.\n"
                "Please export NEURALFETCH_GLOBUS_CLIENT_ID and "
                "NEURALFETCH_GLOBUS_CLIENT_SECRET.\n" + globus_msg
            )
        self._client_id = client_id
        self._client_secret = client_secret

    def get_success_file(self) -> Path:
        """Override to sanitize ``/`` in ``self.study`` (a POSIX path)."""
        cls_name = self.__class__.__name__.lower()
        tag = self.study.replace("/", "") or "root"
        return self._dl_dir / f"{cls_name}_{tag}_success_download.txt"

    def _build_app(self) -> tp.Any:
        """Construct a ``globus_sdk.ClientApp`` with the required scopes."""
        import globus_sdk
        from globus_sdk.scopes import GCSCollectionScopes
        from globus_sdk.token_storage import MemoryTokenStorage

        # Service-account tokens are cheap to re-mint on every run, and
        # sharing a disk cache across cluster jobs causes races.
        config = globus_sdk.GlobusAppConfig(token_storage=MemoryTokenStorage())
        app = globus_sdk.ClientApp(
            "neuralfetch",
            client_id=self._client_id,
            client_secret=self._client_secret,
            config=config,
        )
        collection_scopes = GCSCollectionScopes(self.collection_id)
        # Only the `https` scope is needed for HTTPS streaming from a GCS
        # collection.  `data_access` is an admin-configured per-collection
        # scope used by mapped collections to grant per-user POSIX access
        # -- it is not defined on public guest collections (e.g. Deep Blue),
        # and Globus Auth rejects the token request with UNKNOWN_SCOPE_ERROR
        # if we ask for it.  Private mapped collections that need it should
        # be added via a future `extra_collection_scopes` hook.
        app.add_scope_requirements(
            {
                globus_sdk.TransferClient.resource_server: (
                    globus_sdk.TransferClient.scopes.all
                ),
                collection_scopes.resource_server: [collection_scopes.https],
            }
        )
        return app

    def _resolve_walk(self, tc: tp.Any, skip_existing: bool) -> list[tuple[str, Path]]:
        jobs: list[tuple[str, Path]] = []
        root = self.study.rstrip("/") or "/"
        stack: list[str] = [root]
        while stack:
            cur = stack.pop()
            # Trailing slash is required by GCS HTTPS endpoints to treat the
            # path as a directory listing; without it some servers return the
            # entry for the directory itself rather than its contents.
            for entry in tc.operation_ls(self.collection_id, path=cur + "/"):
                name = entry["name"]
                full = f"{cur}/{name}"
                etype = entry["type"]
                if etype == "dir":
                    stack.append(full)
                elif etype == "file":
                    rel = full[len(root) :].lstrip("/")
                    if not self._selects(rel):
                        continue
                    local_path = self._dl_dir / rel
                    if skip_existing and local_path.exists():
                        continue
                    jobs.append((full, local_path))
        return jobs

    def _download(self, overwrite: bool = False) -> None:
        import globus_sdk

        # ``overwrite`` forces re-transfer of files already on disk.
        skip_existing = self.skip_existing and not overwrite

        app = self._build_app()
        tc = globus_sdk.TransferClient(app=app)

        endpoint = tc.get_endpoint(self.collection_id)
        https_server = endpoint.get("https_server")
        if not https_server:
            raise RuntimeError(
                f"Collection {self.collection_id} does not expose an HTTPS "
                "server; enable HTTPS on the Globus Connect Server collection."
            )
        https_base = str(https_server).rstrip("/")
        headers = {
            "Authorization": app.get_authorizer(
                self.collection_id
            ).get_authorization_header()
        }

        jobs = self._resolve_walk(tc, skip_existing)

        if not jobs:
            print(f"Nothing to download for {self.study}")
            return

        def _fetch(remote: str, local_path: Path) -> None:
            url = https_base + (remote if remote.startswith("/") else f"/{remote}")
            logger.debug("Downloading %s -> %s", url, local_path)
            download_file(url, local_path, headers=headers, show_progress=True)

        run_parallel(_fetch, jobs, self.nworkers)
        print(f"\nDownloaded {len(jobs)} files for {self.study}")


class Huggingface(BaseDownload):
    """Download a dataset repository from Hugging Face Hub.

    Uses :func:`huggingface_hub.snapshot_download` for a full repository
    snapshot.  Set the ``HUGGING_FACE_HUB_TOKEN`` environment variable for
    private or gated repositories.

    Parameters
    ----------
    study : str
        Dataset repository name (e.g. ``"allen-bold"``).  The full repo ID
        used will be ``org/study``.
    org : str
        Hugging Face organization or user that owns the dataset
        (e.g. ``"facebook"`` or ``"openai"``).  Combined with *study* to
        form ``repo_id``.
    include, exclude : list of str
        Dataset-relative globs, forwarded natively to
        ``snapshot_download`` as ``allow_patterns``/``ignore_patterns``.
        See :class:`BaseDownload`.
    """

    requirements: tp.ClassVar[tuple[str, ...]] = ("huggingface_hub",)
    org: str

    def _download(self, overwrite: bool = False) -> None:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=f"{self.org}/{self.study}",
            repo_type="dataset",
            local_dir=self._dl_dir,
            force_download=overwrite,
            allow_patterns=self.include or None,
            ignore_patterns=self.exclude or None,
        )
        print("\nDownloaded Dataset")


class Nemar(BaseDownload):
    """Download a published NEMAR dataset version (``nm…``) into ``download/<study>/``.

    ``version`` pins the release (e.g. ``"1.0.4"``; ``None``: latest) and keys
    the success file, so a bump downloads again. ``include``/``exclude`` select
    over the whole release (raw data, stimuli, derivatives, code, …).
    """

    requirements: tp.ClassVar[tuple[str, ...]] = ("nemar-py>=0.3.1",)
    version: str | None = None

    def get_success_file(self) -> Path:
        return self._dl_dir / f"nemar_{self.study}_{self.version}_success_download.txt"

    def _download(self, overwrite: bool = False) -> None:
        import nemar  # type: ignore[import-not-found]

        nemar.download(
            dataset=self.study,
            tag=self.version,
            target_dir=self._dl_dir / self.study,
            include=self.include or None,
            exclude=self.exclude or None,
            # nemar-py keeps only the raw tree by default: open every BIDS tree
            # so that include/exclude alone select, as for the other backends
            scope=["raw", "derivatives", "stimuli", "sourcedata", "code"],
            trust_existing=not overwrite,  # overwrite re-hashes files on disk
        )


nemar_cli_msg = """The nemar command-line tool was not found on PATH.
NemarCli needs nemar-cli and git-annex on PATH and a NEMAR account signed in
with `nemar login` that can read the dataset (e.g. a private copy shared with it).
"""


class NemarCli(BaseDownload):
    """Download a NEMAR dataset (``nm…``) with the ``nemar`` command-line tool
    into ``download/<study>/``.

    For datasets that nemar-py cannot fetch, such as private copies shared with
    a NEMAR account: ``nemar dataset download`` clones the dataset and gets its
    files with git-annex, using the signed-in account (see ``nemar_cli_msg``).
    ``include``/``exclude`` are forwarded as the CLI's globs; the CLI skips
    ``stimuli/`` and ``derivatives/`` unless included. A rerun resumes an
    interrupted download, and git-annex verifies the files it gets.
    """

    def _download(self, overwrite: bool = False) -> None:
        executable = shutil.which("nemar")
        if executable is None:
            raise RuntimeError(nemar_cli_msg)
        target = self._dl_dir / self.study
        if overwrite and target.exists():  # a fresh clone; annex objects are read-only
            for path in [target, *target.rglob("*")]:
                if not path.is_symlink():
                    path.chmod(path.stat().st_mode | 0o200)
            shutil.rmtree(target)
        command = [executable, "dataset", "download", self.study, "-o", str(target)]
        command.append("--require-complete")
        if target.exists():  # an earlier, partial run
            command.append("--resume")
        for flag, globs in (("--include", self.include), ("--exclude", self.exclude)):
            if globs:
                command += [flag, ",".join(glob.strip("/") for glob in globs)]
        subprocess.run(command, check=True)


class Openneuro(BaseDownload):
    """Download datasets from OpenNeuro.

    The inherited ``include``/``exclude`` globs map directly onto the
    openneuro-py API (files and directories to download / skip). Uses Unix
    path expansion (``*`` for any number of wildcard characters and ``?`` for
    one; e.g. ``'sub-1_task-*.fif'``). As an example, to download only subject
    '1' and run '01' files use ``include=['sub-1/**/*run-01*']``. The pattern
    ``**`` matches any files and zero or more directories, subdirectories and
    symbolic links to directories. See :class:`BaseDownload`.

    The ``nworkers`` parameter controls how many files are downloaded in
    parallel (forwarded to ``openneuro.download`` as
    ``max_concurrent_downloads``). The openneuro-py default is 5; raise it to
    speed up datasets with many files when network bandwidth allows.

    ``tag`` pins an OpenNeuro snapshot; None keeps the latest-release behavior.
    Pinned downloads require ``dataset_description.json`` with the snapshot DOI,
    including when selecting files with ``include``. Their success markers are
    tag-specific and record include/exclude selection. Matching completion
    markers can be reused without a transfer; legacy or unmarked local data
    require explicit ``overwrite=True`` verification.
    Different snapshots must use separate target directories. Snapshot identity
    is recorded in ``openneuro_<study>_snapshot_tag.txt`` before a pinned transfer
    and survives failures or success-marker deletion; it does not prove completion.
    A matching identity or pinned success marker allows ``overwrite=True`` to
    repair missing or malformed metadata. Unknown unrecorded data require a
    separate target. Recorded pinned targets cannot be reused unpinned.
    """

    requirements: tp.ClassVar[tuple[str, ...]] = ("openneuro-py>=2026.7.1",)
    nworkers: int = 5
    tag: str | None = pydantic.Field(
        default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
    )

    def get_success_file(self) -> Path:
        marker = super().get_success_file()
        if self.tag is None:
            return marker
        return marker.with_name(
            f"openneuro_{self.study}_tag-{self.tag}_success_download.txt"
        )

    def _is_download_complete(self) -> bool:
        self._check_target_tag()
        complete = super()._is_download_complete()
        if complete and self.tag is not None:
            self._check_snapshot()
            self._record_snapshot()
        return complete

    def _invalidate_success_file(self) -> None:
        self._check_target_tag()
        if self.tag is not None and (
            self.get_success_file().is_file() or self._get_snapshot_file().is_file()
        ):
            self._check_snapshot(allow_unknown=True)
            self._record_snapshot()
        super()._invalidate_success_file()

    def _get_snapshot_file(self) -> Path:
        return self._dl_dir / f"openneuro_{self.study}_snapshot_tag.txt"

    def _check_target_tag(self) -> None:
        identity = self._get_snapshot_file()
        if identity.exists() or identity.is_symlink():
            recorded_tag = identity.read_text("utf8")
            if self.tag != recorded_tag:
                raise RuntimeError(
                    f"OpenNeuro target {self._dl_dir} records snapshot {recorded_tag!r}, "
                    f"not {self.tag!r}; keep its tag or use a separate dset_dir."
                )
        if self.tag is not None:
            return
        prefix = f"openneuro_{self.study}_tag-"
        if any(
            path.name.startswith(prefix) and path.name.endswith("_success_download.txt")
            for path in self._dl_dir.iterdir()
        ):
            raise RuntimeError(
                f"Pinned OpenNeuro snapshot markers exist in {self._dl_dir}; keep "
                "the snapshot tag or use a separate dset_dir for an unpinned download."
            )

    def _record_snapshot(self) -> None:
        try:
            with self._get_snapshot_file().open("x", encoding="utf8") as stream:
                stream.write(tp.cast(str, self.tag))
        except FileExistsError:
            self._check_target_tag()

    def _check_snapshot(self, *, allow_unknown: bool = False) -> None:
        description = self._dl_dir / "dataset_description.json"
        try:
            metadata = json.loads(description.read_text("utf8"))
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
            metadata = None
        doi = metadata.get("DatasetDOI") if isinstance(metadata, dict) else None
        if not doi:
            if allow_unknown:
                return
            raise RuntimeError(
                f"Pinned OpenNeuro downloads require valid snapshot metadata in "
                f"{description}. Use overwrite=True to repair a previously marked "
                "snapshot; otherwise use a separate empty dset_dir when provenance "
                "is unknown."
            )
        expected = f"10.18112/openneuro.{self.study}.v{self.tag}"
        actual = (
            str(doi)
            .removeprefix("doi:")
            .removeprefix("https://doi.org/")
            .removeprefix("http://doi.org/")
        )
        if actual != expected:
            raise RuntimeError(
                f"Expected OpenNeuro {self.study} snapshot {self.tag}, got {doi!r} "
                f"in {description}. Use a separate dset_dir for a different snapshot."
            )

    def _download(self, overwrite: bool = False) -> None:
        self._check_target_tag()
        import openneuro as on

        has_data = self._has_local_data()
        if self.tag is not None and has_data:
            self._check_snapshot(
                allow_unknown=overwrite
                and (
                    self.get_success_file().is_file()
                    or self._get_snapshot_file().is_file()
                )
            )
        if not overwrite and has_data:
            raise RuntimeError(
                "Openneuro cannot safely resume or change a selection in a nonempty "
                "download directory without rechecking existing files. Use a new "
                "dset_dir, or overwrite=True only if you intend to recheck those files."
            )
        if self.tag is not None:
            self._record_snapshot()
            self.get_success_file().unlink(missing_ok=True)
            super().get_success_file().unlink(missing_ok=True)

        tag_kwargs: dict[str, tp.Any] = {"tag": self.tag} if self.tag is not None else {}
        on.download(
            dataset=self.study,
            target_dir=self._dl_dir,
            include=self.include or None,
            exclude=self.exclude or None,
            max_concurrent_downloads=self.nworkers,
            **tag_kwargs,
        )
        if self.tag is not None:
            self._check_snapshot()

    def _has_local_data(self) -> bool:
        """True if the target dir already holds downloaded files.

        Ignores the success marker written by :meth:`download` so a bare marker
        never counts as data.
        """
        if not self._dl_dir.exists():
            return False
        markers = {
            self.get_success_file(),
            super().get_success_file(),
            self._get_snapshot_file(),
        }
        return any(child not in markers for child in self._dl_dir.iterdir())


class OpenneuroMixin:
    """Add an OpenNeuro download to a named study.

    Compose on the left of a neuralfetch BIDS study base so ``_download`` takes
    precedence::

        import typing as tp

        from neuralfetch import bids, download

        class MyMegStudy(download.OpenneuroMixin, bids.BidsMeg):
            dataset_name: tp.ClassVar[str] = "ds005810"
            dataset_tag: tp.ClassVar[str | None] = "1.0.0"

    Declare study-specific overrides as ``ClassVar`` attributes. Set
    ``dataset_name`` to the accession, ``dataset_tag`` to pin a snapshot (None
    selects the latest release), and optionally override ``nworkers`` and
    ``download_exclude``: dataset-relative globs of files the study never reads
    and never downloads (e.g. ``"sourcedata/**"``; see :class:`Openneuro`).
    Snapshot selection is distinct from the Study's cache ``version`` field.
    BIDS discovery and event loading are provided by the BIDS base.
    """

    path: Path
    dataset_name: tp.ClassVar[str]
    dataset_tag: tp.ClassVar[str | None] = None
    requirements: tp.ClassVar[tuple[str, ...]] = ("openneuro-py>=2026.4.0",)
    nworkers: tp.ClassVar[int] = 5
    download_exclude: tp.ClassVar[tuple[str, ...]] = ()

    def _download(self, overwrite: bool = False) -> None:
        tag_kwargs: dict[str, tp.Any] = (
            {"tag": self.dataset_tag} if self.dataset_tag is not None else {}
        )
        Openneuro(
            study=self.dataset_name,
            dset_dir=self.path,
            nworkers=self.nworkers,
            exclude=list(self.download_exclude),
            **tag_kwargs,
        ).download(overwrite=overwrite)


class Osf(BaseDownload):
    """Download datasets from OSF (osf.io).

    Iterates over files in a project storage using ``osfclient`` and
    downloads them to ``dset_dir/download/``.  Already-downloaded files
    are skipped automatically.

    Parameters
    ----------
    study : str
        OSF project ID (5-character alphanumeric string, e.g. ``"abcde"``).
        Found in the project URL: ``https://osf.io/<project_id>/``.
    storage_inds : list of int
        Indices of the project storages to download (default: ``[0]``).
        Useful when a project exposes multiple named storages.
    """

    storage_inds: list[int] = [0]  # In case of multiple storages, storages to download
    requirements: tp.ClassVar[tuple[str, ...]] = ("osfclient>=0.0.5",)

    def _download(self, overwrite: bool = False) -> None:
        import osfclient  # noqa

        project = osfclient.OSF().project(self.study)
        store = list(project.storages)

        pbar = tqdm()
        for ind in self.storage_inds:
            for source in store[ind].files:
                path = source.path
                path = path.removeprefix("/")

                if not self._selects(path):
                    continue

                file_ = self._dl_dir / path

                if file_.exists() and not overwrite:
                    continue

                pbar.set_description(file_.name)
                file_.parent.mkdir(parents=True, exist_ok=True)
                with file_.open("wb") as fb:
                    source.write_to(fb)


class Physionet(S3):
    """Physionet datasets via anonymous boto3 access.

    Extends ``S3`` with the convention that Physionet datasets live under
    ``<study>/<version>/`` in the ``physionet-open`` bucket. After download,
    the versioned directory is ``_dl_dir/<study>/<version>``.
    """

    bucket: str = "physionet-open"
    version: str

    def _download(self, overwrite: bool = False) -> None:
        self.prefix = f"{self.study}/{self.version}"
        self.output_dir = self._dl_dir / self.study / self.version

        # Preserve PhysioNet source structure locally:
        # - list only keys under <study>/<version> via `prefix`
        # - S3 strips that prefix from each key before writing
        # - write under download/<study>/<version>/
        super()._download(overwrite=overwrite)


synapse_msg = """Requires creating a Synapse account with 2FA.
https://accounts.synapse.org/register1?appId=synapse.org

How to generate a Synapse auth token:
    1. Register or log in at synapse.org.
    2. Go to "My Profile" -> "Edit Profile" -> "Personal Access Tokens".
    3. Click "Manage Personal Access Tokens".
    4. Select "Create New Token".
    5. Enter a name for the token and enable the "View" and "Download" options.
    6. Save the generated token securely for use.
"""


class Synapse(BaseDownload):
    """Download datasets from Synapse.

    Requires `synapseclient`, which ships with `neuralfetch[quickstart]`.
    """

    study_id: str  # Project SynID
    requirements: tp.ClassVar[tuple[str, ...]] = ("synapseclient",)

    _auth_token: str = pydantic.PrivateAttr()

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        token = os.environ.get("NEURALFETCH_SYNAPSE_TOKEN")
        if not token:
            raise RuntimeError(
                "Synapse auth_token is required but was not provided.\n"
                "Please export NEURALFETCH_SYNAPSE_TOKEN.\n" + synapse_msg
            )
        self._auth_token = token

    def _download(self, overwrite: bool = False) -> None:
        # ``overwrite`` is best-effort: syncFromSynapse manages its own local
        # cache and refetches changed/missing entities on each sync.
        self._reject_selection_filters()
        import synapseclient
        import synapseutils

        syn = synapseclient.Synapse()
        syn.login(authToken=self._auth_token)
        synapseutils.syncFromSynapse(syn=syn, entity=self.study_id, path=self._dl_dir)


class Zenodo(BaseDownload):
    """Download datasets from Zenodo (zenodo.org).

    Fetches file metadata from the Zenodo REST API, then downloads each
    file.  Zip archives are extracted automatically; other files are saved
    as-is.  Checksums provided by the API are verified after download.

    Parameters
    ----------
    study : str
        Study name used for the success-file path.
    record_id : str
        Zenodo record ID (numeric string, e.g. ``"1234567"``).  Found in
        the record URL: ``https://zenodo.org/records/<record_id>``.
    """

    record_id: str

    def _fetch_file_metadata(self) -> dict[str, str]:
        """Fetch file metadata from Zenodo API to get filenames and checksums automatically.

        Returns:
            Dictionary mapping filename to checksum (MD5 or SHA256)
        """
        api_url = f"https://zenodo.org/api/records/{self.record_id}"

        try:
            with urllib.request.urlopen(api_url) as response:
                data = json.loads(response.read().decode())

            # Build filename -> checksum mapping
            file_checksums = {}
            for file_info in data.get("files", []):
                filename = file_info["key"]
                if not self._selects(filename):
                    continue
                # Zenodo provides checksums in format "md5:xxxxx" or "sha256:xxxxx"
                checksum_str = file_info["checksum"]
                file_checksums[filename] = checksum_str

            return file_checksums
        except Exception as e:
            logging.warning(f"Failed to fetch Zenodo metadata from {api_url}: {e}")
            raise RuntimeError(
                f"Could not fetch file metadata from Zenodo API for record {self.record_id}. "
                f"Please check the record ID or provide dataset_fname/dataset_hash manually."
            ) from e

    def _download(self, overwrite: bool = False) -> None:
        # TODO: Consider making the download async for multiple file downloads to occur
        # cf. openneuro-py implementation

        # Fetch file metadata from API
        file_metadata = self._fetch_file_metadata()

        zipped_files = {
            fname: file_hash
            for fname, file_hash in file_metadata.items()
            if fname.endswith(".zip")
        }
        info_files = {
            fname: file_hash
            for fname, file_hash in file_metadata.items()
            if not fname.endswith(".zip")
        }

        base_url = f"https://zenodo.org/records/{self.record_id}"

        for filename, file_hash in zipped_files.items():
            dest = self._dl_dir / Path(filename).stem
            if dest.exists() and not overwrite:
                continue
            tmp = self._dl_dir / f"temp_{filename}"
            download_file(
                f"{base_url}/files/{filename}",
                tmp,
                show_progress=True,
                file_hash=file_hash,
            )
            extract_zip(tmp, destination=dest, remove_after=True, strip_root=True)

        for filename, file_hash in info_files.items():
            dest = self._dl_dir / filename
            if dest.exists() and not overwrite:
                continue
            download_file(
                f"{base_url}/files/{filename}",
                dest,
                show_progress=True,
                file_hash=file_hash,
            )

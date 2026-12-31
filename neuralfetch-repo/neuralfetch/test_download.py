# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import json
import os
import stat
import subprocess
import sys
import types
import typing as tp
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import h5py
import numpy as np
import pytest

from neuralfetch import bids, download
from neuralfetch.studies import allen2022massive
from neuralset.base import MissingRequirementError

from .utils.test_runner import _accepts_overwrite


def test_download_opt_in_guard_is_noninteractive(tmp_path, monkeypatch):
    instance = allen2022massive.Allen2022Massive(path=tmp_path)
    monkeypatch.delenv("NSD_ACCEPT_LICENCE", raising=False)
    with patch(
        "builtins.input", side_effect=AssertionError("Downloads must not prompt")
    ) as prompt:
        with pytest.raises(RuntimeError, match="NSD_ACCEPT_LICENCE"):
            instance._check_nsd_data_access_agreement()
        monkeypatch.setenv("NSD_ACCEPT_LICENCE", "1")
        instance._check_nsd_data_access_agreement()
    prompt.assert_not_called()


@pytest.mark.parametrize("subjects", [["60", "166"], None])
def test_eegdash_download_subject_scope(subjects, tmp_path: Path):
    factory = Mock()
    with patch.dict(
        sys.modules, {"eegdash": types.SimpleNamespace(EEGDashDataset=factory)}
    ):
        backend = download.Eegdash(study="example", dset_dir=tmp_path, subject=subjects)
        backend._download()
    factory.assert_called_once_with(
        cache_dir=backend._dl_dir,
        dataset="example",
        database="eegdash",
        download=True,
        **({"subject": subjects} if subjects is not None else {}),
    )
    factory.return_value.download_all.assert_called_once_with()


def _concrete_subclasses() -> list[type]:
    subs: list[type] = []
    queue = list(download.BaseDownload.__subclasses__())
    while queue:
        cls = queue.pop()
        if cls._can_be_instantiated():
            subs.append(cls)
        queue.extend(cls.__subclasses__())
    return subs


# besides study and dset_dir
_EXTRA_KWARGS: dict[str, dict[str, tp.Any]] = {
    "S3": {"bucket": "test-bucket"},
    "Physionet": {"version": "1.0.0"},
    "Donders": {"study_id": "DSC_123"},
    "Datalad": {"repo_url": "https://example.com/repo.git"},
    "Dataverse": {"server": "https://data.example.org", "persistent_id": "doi:1/A"},
    "Gin": {"repo_url": "https://gin.g-node.org/test/repo.git"},
    "Synapse": {"study_id": "syn123"},
    "Zenodo": {"record_id": "12345"},
    "Huggingface": {"org": "abc"},
    "Dryad": {"doi": "12.3456/dryad.abcdefghijk", "token": "fake-token"},
    "Eegdash": {"database": "eegdash"},
    "Globus": {"collection_id": "00000000-0000-0000-0000-000000000000"},
}


_ENV_VARS: dict[str, dict[str, str]] = {
    "Synapse": {"NEURALFETCH_SYNAPSE_TOKEN": "fake-token"},
    "Donders": {
        "NEURALFETCH_DONDERS_USER": "fake-user",
        "NEURALFETCH_DONDERS_PASSWORD": "fake-pass",
    },
    "Globus": {
        "NEURALFETCH_GLOBUS_CLIENT_ID": "fake-client-id",
        "NEURALFETCH_GLOBUS_CLIENT_SECRET": "fake-client-secret",
    },
}


@pytest.mark.parametrize("cls", _concrete_subclasses(), ids=lambda c: c.__name__)
def test_download_backend(cls: type[download.BaseDownload], tmp_path: Path) -> None:
    assert _accepts_overwrite(cls._download), "BaseDownload.download passes overwrite"
    extra = _EXTRA_KWARGS.get(cls.__name__, {})
    env = _ENV_VARS.get(cls.__name__, {})
    with patch.dict(os.environ, env):
        obj = cls(study="test-study", dset_dir=tmp_path / "study", **extra)
    assert obj._dl_dir.exists()
    missing = ModuleNotFoundError("missing requirement")
    with patch.object(cls, "_check_requirements", side_effect=missing):
        with pytest.raises(ModuleNotFoundError):
            obj.download()
    with (
        patch.object(obj, "_download", side_effect=RuntimeError("boom")),
        patch.object(cls, "_check_requirements"),
    ):
        with pytest.raises(RuntimeError, match="boom"):
            obj.download()
    assert not obj.get_success_file().exists(), "a failed download marked as done"
    assert list(obj._dl_dir.iterdir()) == []
    with (
        patch.object(obj, "_download") as mock_dl,
        patch.object(cls, "_check_requirements"),
    ):
        obj.download()
    mock_dl.assert_called_once()
    assert obj.get_success_file().exists()
    with patch.object(obj, "_download") as mock_dl:
        obj.download()
    mock_dl.assert_not_called()  # done already


@pytest.mark.parametrize(
    "suffix,success_msg", [("_success.txt", "done"), ("_done.tmp", "yep")]
)
def test_success_writer(tmp_path: Path, suffix: str, success_msg: str) -> None:
    fname = tmp_path / "test.txt"
    marker = tmp_path / ("test" + suffix)

    def run(overwrite: bool = False, fail: bool = False) -> bool:
        with download.success_writer(fname, suffix, success_msg, overwrite) as done:
            if overwrite:
                assert not marker.exists(), "the marker must go before the block runs"
            if fail:
                raise RuntimeError("boom")
        return done

    with pytest.raises(RuntimeError):
        run(fail=True)
    assert not marker.exists(), "a failed run marked as done"
    assert not run()
    assert marker.read_text("utf8") == success_msg
    assert run(), "done already"
    with pytest.raises(RuntimeError):
        run(overwrite=True, fail=True)
    assert not marker.exists(), "a failed re-run kept the marker"
    assert not run()
    assert not run(overwrite=True)
    assert marker.read_text("utf8") == success_msg


def test_temp_mne_data(tmp_path: Path) -> None:
    old_val = os.environ.get("MNE_DATA")
    data_dir = tmp_path / "mne_data"
    data_dir.mkdir()
    with download.temp_mne_data(data_dir):
        assert os.environ["MNE_DATA"] == str(data_dir)
    assert os.environ.get("MNE_DATA") == old_val
    with pytest.raises(ValueError):
        with download.temp_mne_data(data_dir):
            raise ValueError("boom")
    assert os.environ.get("MNE_DATA") == old_val, "not restored after an exception"
    with pytest.raises(FileNotFoundError):
        with download.temp_mne_data(tmp_path / "does_not_exist"):
            pass


@pytest.mark.parametrize(
    "name, env_prefix, match",
    [
        ("Synapse", "NEURALFETCH_SYNAPSE_TOKEN", "auth_token is required"),
        ("Donders", "NEURALFETCH_DONDERS_", "Donders requires user and password"),
        ("Dryad", "NEURALFETCH_DRYAD_TOKEN", "Dryad API token is required"),
        ("Globus", "NEURALFETCH_GLOBUS_", "service-account credentials are required"),
    ],
)
def test_missing_credentials_raise(
    tmp_path: Path, name: str, env_prefix: str, match: str
) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith(env_prefix)}
    kwargs = {k: v for k, v in _EXTRA_KWARGS[name].items() if k != "token"}
    with (
        patch.dict(os.environ, env, clear=True),
        pytest.raises(RuntimeError, match=match),
    ):
        getattr(download, name)(study="test", dset_dir=tmp_path / name, **kwargs)


def test_dryad_files_follow_pagination(tmp_path: Path) -> None:
    dryad = download.Dryad(
        study="test", doi="12.3456/dryad.abc", token="t", dset_dir=tmp_path / "dryad"
    )
    version = {"_links": {"stash:files": {"href": "/api/v2/versions/1/files"}}}
    pages = [
        {"_embedded": {"stash:versions": [version]}},
        {
            "_embedded": {"stash:files": [{"path": "a"}]},
            "_links": {"next": {"href": "/api/v2/versions/1/files?page=2"}},
        },
        {"_embedded": {"stash:files": [{"path": "b"}]}, "_links": {}},
    ]
    with patch.object(download.Dryad, "_api_get", side_effect=pages):
        assert [f["path"] for f in dryad._latest_version_files()] == ["a", "b"]


def test_dataverse_lists_downloads_checks_and_extracts(tmp_path: Path) -> None:
    import io
    import json

    dataverse = download.Dataverse(
        study="test",
        dset_dir=tmp_path / "study",
        server="https://data.example.org/",
        persistent_id="doi:10.1234/ABC",
        version="1.1",
        exclude=["*.pdf"],
    )
    listing = {
        "data": [
            {
                "dataFile": {
                    "id": 7,
                    "filename": "data.zip",
                    "checksum": {"type": "MD5", "value": "ab"},
                }
            },
            {"directoryLabel": "docs", "dataFile": {"id": 8, "filename": "paper.pdf"}},
            {
                "directoryLabel": "tables",
                "dataFile": {
                    "id": 9,
                    "filename": "scores.tab",
                    "originalFileName": "scores.csv",
                    "originalFileFormat": "text/csv",
                    "checksum": {"type": "SHA-1", "value": "cd"},
                },
            },
        ]
    }
    response = MagicMock()
    response.__enter__.return_value.read.return_value = json.dumps(listing).encode()
    calls: list[tuple[str, Path, str | None]] = []

    def fake_download(url: str, target: Path, file_hash: str | None = None) -> None:
        calls.append((url, target, file_hash))
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix == ".zip":
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as archive:
                archive.writestr("root/sub/A01.nirs", "x")
            target.write_bytes(buffer.getvalue())
        else:
            target.write_text("x", encoding="utf8")

    with (
        patch.object(download.urllib.request, "urlopen", return_value=response) as get,
        patch.object(download, "download_file", side_effect=fake_download),
    ):
        dataverse.download()
    assert get.call_args.args[0] == (
        "https://data.example.org/api/datasets/:persistentId/versions/1.1/files"
        "?persistentId=doi%3A10.1234%2FABC"
    )
    dl = dataverse._dl_dir
    assert calls == [
        ("https://data.example.org/api/access/datafile/7", dl / "data.zip", "md5:ab"),
        (
            "https://data.example.org/api/access/datafile/9?format=original",
            dl / "tables" / "scores.csv",
            "sha1:cd",
        ),
    ]
    assert (dl / "root" / "sub" / "A01.nirs").exists()  # extracted in place
    assert not (dl / "data.zip").exists()  # and removed


def _make_gin(tmp_path: Path, **kwargs: tp.Any) -> download.Gin:
    defaults: dict[str, tp.Any] = {
        "study": "test",
        "dset_dir": tmp_path / "study",
        "repo_url": "https://gin.g-node.org/CUBRIC/WAND.git",
    }
    defaults.update(kwargs)
    return download.Gin(**defaults)


def test_gin_https_base(tmp_path: Path) -> None:
    base = "https://gin.g-node.org/CUBRIC/WAND/raw/"
    assert _make_gin(tmp_path)._https_base == base + "master"
    assert _make_gin(tmp_path, branch="main")._https_base == base + "main"
    bare = _make_gin(tmp_path, repo_url="https://gin.g-node.org/CUBRIC/WAND")
    assert bare._https_base == base + "master", "the .git suffix is optional"
    assert "_https_base" not in bare.model_dump()


def test_gin_read_pointer_key(tmp_path: Path) -> None:
    key = "MD5-s976320008--eea09d82b05cc6d6edb5b147f8579575"
    pointers = {
        "unlocked": f"/annex/objects/{key}\n",
        "hashed": f"/annex/objects/Wp/g8/{key}/{key}\n",
    }
    for name, text in pointers.items():
        (tmp_path / name).write_text(text, "utf8")
        assert download.Gin._read_pointer_key(tmp_path / name) == key, name
    locked = tmp_path / "locked"
    locked.symlink_to(f"../../../.git/annex/objects/Wp/g8/{key}/{key}")
    assert download.Gin._read_pointer_key(locked) == key
    real = tmp_path / "real.bin"
    real.write_bytes(b"\x00\x01\x02real binary data")
    big = tmp_path / "oversize.txt"
    big.write_bytes(b"/annex/objects/foo\n" + b"x" * 1024)
    elsewhere = tmp_path / "elsewhere.lnk"
    elsewhere.symlink_to("../somewhere/else.bin")
    for path in (real, big, elsewhere):
        assert download.Gin._read_pointer_key(path) is None, path.name


def test_gin_download_invokes_clone_register_and_get(tmp_path: Path) -> None:
    gin = _make_gin(
        tmp_path,
        include=["sub-*/ses-01/meg"],
        threads=3,
    )

    pointer_rel = Path("sub-00395/ses-01/meg/sub-00395_ses-01_task-resting.meg4")
    repo_root = gin._dl_dir / gin.repo_name
    pointer_abs = repo_root / pointer_rel
    annex_key = "MD5-s976320008--eea09d82b05cc6d6edb5b147f8579575"

    def fake_clone(source: str, path: tp.Any) -> tp.Any:
        Path(path).mkdir(parents=True, exist_ok=True)
        pointer_abs.parent.mkdir(parents=True, exist_ok=True)
        pointer_abs.write_text(f"/annex/objects/{annex_key}\n", encoding="utf8")
        return MagicMock()

    annex = MagicMock()
    clone_mock = MagicMock(side_effect=fake_clone)
    annex_cls = MagicMock(return_value=annex)

    # CI does not install datalad
    fake_api = types.ModuleType("datalad.api")
    fake_api.clone = clone_mock  # type: ignore[attr-defined]
    fake_datalad = types.ModuleType("datalad")
    fake_datalad.api = fake_api  # type: ignore[attr-defined]
    fake_annexrepo = types.ModuleType("datalad.support.annexrepo")
    fake_annexrepo.AnnexRepo = annex_cls  # type: ignore[attr-defined]
    fake_support = types.ModuleType("datalad.support")
    fake_support.annexrepo = fake_annexrepo  # type: ignore[attr-defined]
    fake_modules = {
        "datalad": fake_datalad,
        "datalad.api": fake_api,
        "datalad.support": fake_support,
        "datalad.support.annexrepo": fake_annexrepo,
    }

    with patch.dict(sys.modules, fake_modules):
        gin._download()

    clone_mock.assert_called_once()
    assert clone_mock.call_args.kwargs["path"] == repo_root
    annex_cls.assert_called_once_with(str(repo_root))

    expected_url = (
        "https://gin.g-node.org/CUBRIC/WAND/raw/master/" + pointer_rel.as_posix()
    )
    register_calls = [
        c for c in annex.call_annex.call_args_list if c.args[0][:1] == ["registerurl"]
    ]
    assert len(register_calls) == 1
    assert register_calls[0].args[0] == ["registerurl", annex_key, expected_url]

    annex.get.assert_called_once()
    get_args, get_kwargs = annex.get.call_args
    assert pointer_rel.as_posix() in get_args[0]
    assert get_kwargs["options"] == ["--from", "web"], (
        "--from web: datalad's remote= takes git remotes only"
    )
    assert get_kwargs["jobs"] == 3


def test_physionet_preserves_study_version_structure(tmp_path: Path) -> None:
    physionet = download.Physionet(
        study="eegmat",
        version="1.0.0",
        dset_dir=tmp_path / "study",
    )

    def mock_s3_download(self: download.S3, overwrite: bool = False) -> None:
        assert self.prefix == "eegmat/1.0.0"
        assert self.output_dir == self._dl_dir / "eegmat" / "1.0.0"
        out_dir = tp.cast(Path, self.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "file1.txt").write_text("data1", encoding="utf8")
        (out_dir / "file2.txt").write_text("data2", encoding="utf8")

    with patch.object(download.S3, "_download", mock_s3_download):
        physionet._download()

    out_root = tmp_path / "study" / "download" / "eegmat" / "1.0.0"
    for name, expected in [("file1.txt", "data1"), ("file2.txt", "data2")]:
        assert (out_root / name).read_text("utf8") == expected


@pytest.mark.parametrize("version,overwrite", [(None, False), ("1.0.4", True)])
def test_nemar(tmp_path: Path, version: str | None, overwrite: bool) -> None:
    obj = download.Nemar(study="nm000133", dset_dir=tmp_path / "study", version=version)
    with patch.dict(sys.modules, {"nemar": (nemar := MagicMock())}):
        obj._download(overwrite=overwrite)
    kw = nemar.download.call_args.kwargs
    assert (kw["target_dir"], kw["tag"], kw["trust_existing"]) == (
        obj._dl_dir / "nm000133",
        version,
        not overwrite,
    )
    assert f"_{version}_" in obj.get_success_file().name


@pytest.mark.parametrize("resume", [False, True])
def test_nemar_cli(tmp_path: Path, resume: bool) -> None:
    obj = download.NemarCli(
        study="nm000175", dset_dir=tmp_path / "study", exclude=["sourcedata/**"]
    )
    if resume:
        (obj._dl_dir / "nm000175").mkdir()
    with (
        patch("shutil.which", return_value="/bin/nemar"),
        patch("subprocess.run") as run,
    ):
        obj._download()
    command = run.call_args.args[0]
    assert command[:6] == [
        "/bin/nemar",
        "dataset",
        "download",
        "nm000175",
        "-o",
        str(obj._dl_dir / "nm000175"),
    ]
    assert command[-2:] == ["--exclude", "sourcedata/**"]
    assert ("--resume" in command) == resume
    if resume:  # a forced re-download starts from a fresh clone
        (obj._dl_dir / "nm000175" / "old.snirf").write_text("", encoding="utf8")
        with (
            patch("shutil.which", return_value="/bin/nemar"),
            patch("subprocess.run") as run,
        ):
            obj._download(overwrite=True)
        assert "--resume" not in run.call_args.args[0]
        assert not (obj._dl_dir / "nm000175").exists()
    with (
        patch("shutil.which", return_value=None),
        pytest.raises(RuntimeError, match="nemar login"),
    ):
        obj._download()


@pytest.mark.parametrize(
    "patterns,relpath,expected",
    [
        (["sub-01"], "sub-01/eeg/x.set", True),  # bare folder selects its subtree
        (["sub-*"], "sub-01/eeg/x.set", True),  # glob folder selects subtree
        (["sub-02"], "sub-01/eeg/x.set", False),
        (["sub-1/**/*run-01*"], "sub-1/ses-a/func/x_run-01_bold.nii", True),
        (["*.set"], "sub-01/eeg/x.set", True),  # '*' spans '/'
        (["derivatives"], "sub-01/eeg/x.set", False),
        (["/sub-01/"], "sub-01/eeg/x.set", True),  # leading/trailing slashes ignored
        ([], "anything/at/all", False),  # empty pattern list never matches
    ],
)
def test_globs_match(patterns: list[str], relpath: str, expected: bool) -> None:
    assert download._globs_match(patterns, relpath) is expected


def _s3(tmp_path: Path, **kwargs: tp.Any) -> download.S3:
    return download.S3(study="s", dset_dir=tmp_path / "s", bucket="b", **kwargs)


def test_selection_filters(tmp_path: Path) -> None:
    unfiltered = _s3(tmp_path)
    assert unfiltered._selects("sub-01/eeg/x.set")
    unfiltered._reject_selection_filters()
    assert not _s3(tmp_path, include=["sub-01"])._selects("sub-02/eeg/x.set")
    obj = _s3(tmp_path, include=["sub-*"], exclude=["*/derivatives/*", "sub-02"])
    assert obj._selects("sub-01/eeg/x.set")
    assert not obj._selects("sub-02/eeg/x.set"), "exclude by name"
    assert not obj._selects("sub-01/derivatives/y.tsv"), "exclude by subpath"
    for filtered in (obj, _s3(tmp_path, exclude=["sub-01"])):
        with pytest.raises(NotImplementedError, match="selective downloading"):
            filtered._reject_selection_filters()


def test_s3_resolve_prefix_filters(tmp_path: Path) -> None:
    obj = _s3(tmp_path, prefix="ds/1.0.0", include=["sub-01"])
    keys = [
        "ds/1.0.0/sub-01/eeg/a.set",
        "ds/1.0.0/sub-02/eeg/b.set",
        "ds/1.0.0/README",
    ]
    bucket = MagicMock()
    bucket.objects.filter.return_value = [MagicMock(key=k) for k in keys]

    jobs = obj._resolve_prefix(bucket, skip_existing=False)
    rels = sorted(str(p.relative_to(obj._out).as_posix()) for _, p in jobs)
    assert rels == ["sub-01/eeg/a.set"]


def _datalad(tmp_path: Path, **kwargs: tp.Any) -> download.Datalad:
    return download.Datalad(
        study="s",
        dset_dir=tmp_path / "s",
        repo_url="https://example.com/ds004192.git",
        **kwargs,
    )


def test_datalad_selected_paths(tmp_path: Path) -> None:
    obj = _datalad(tmp_path, include=["sub-01"])
    repo_root = obj._dl_dir / obj.repo_name
    records = [
        {"path": str(repo_root / name), "type": kind}
        for name, kind in [
            ("sub-01/eeg/a.set", "symlink"),
            ("sub-02/eeg/b.set", "file"),
            ("sub-01/.datalad/config", "file"),
        ]
    ]
    dataset = MagicMock(path=str(repo_root))
    dataset.status.return_value = records
    assert _datalad(tmp_path)._selected_paths(dataset) == ["."]
    assert obj._selected_paths(dataset) == [str(repo_root / "sub-01/eeg/a.set")]
    dataset.status.assert_called_once_with(
        recursive=True,
        untracked="no",
        return_type="generator",
        result_renderer="disabled",
    )


def test_dandi_selection_leaves_the_voltages_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.nwb"
    with h5py.File(source, "w") as f:
        f["units/spike_times"] = np.arange(5.0)
        f["units"].attrs["colnames"] = ["spike_times"]
        f["units"].attrs["table"] = f["units"].ref
        f["acquisition/ElectricalSeries/data"] = np.zeros(1000)
        f["acquisition/running/data"] = np.ones(3)
        f["stimulus"] = h5py.SoftLink("/acquisition/running")

    names = ["sub-a/a_ecephys.nwb", "sub-a/a_probe-0.nwb", "sub-a/notes.txt"]
    assets = [Mock(path=name) for name in names]
    for asset in assets:
        asset.get_content_url.return_value = f"file://{source}"
    client = MagicMock()
    dandiset = client.return_value.__enter__.return_value.get_dandiset.return_value
    dandiset.get_assets.return_value = assets
    whole = Mock()
    api = types.SimpleNamespace(DandiAPIClient=client)
    down = types.SimpleNamespace(download=whole)
    dandi = types.SimpleNamespace(dandiapi=api, download=down)
    for name, module in [("", dandi), (".dandiapi", api), (".download", down)]:
        monkeypatch.setitem(sys.modules, f"dandi{name}", module)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: True)

    def fetch(*without: str) -> h5py.File:
        download.Dandi(
            study="000001",
            dset_dir=tmp_path / "s",
            exclude=["*probe*"],
            without=list(without),
        ).download()
        return h5py.File(tmp_path / "s/download/000001/sub-a/a_ecephys.nwb")

    with fetch("acquisition/ElectricalSeries*") as f:
        assert f["units/spike_times"][:].tolist() == [0, 1, 2, 3, 4]
        assert list(f["units"].attrs) == ["colnames"]
        assert list(f["acquisition"]) == ["running"]
        assert f["stimulus/data"][:].tolist() == [1, 1, 1]
    # the other file is taken whole, by dandi and its checksums
    assert whole.call_args.args == (["dandi://DANDI/000001@draft/sub-a/notes.txt"],)
    with fetch("acquisition") as f:
        assert "acquisition" not in f, "a file trimmed otherwise is transferred again"
    assert not list(tmp_path.rglob("*probe*"))


def test_dandi_streams_over_http_only_without(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # fsspec comes with other packages, not its HTTP part
    monkeypatch.setattr(
        "importlib.util.find_spec", lambda name: name != "aiohttp" or None
    )
    obj = download.Dandi(study="000001", dset_dir=tmp_path / "s", without=["acquisition"])
    with pytest.raises(MissingRequirementError, match=r"fsspec\[http\]"):
        obj._download()


def test_fetch_zip_member_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("aiohttp")
    files = pytest.importorskip("fsspec").get_filesystem_class("file")
    opened, answers = files.open, iter([False, True, False])
    read, cuts = files.cat_file, iter([True])

    def disconnect(*args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        if not next(answers, True):  # as the zip is opened, then in a range
            raise FileNotFoundError("disconnected")
        return opened(*args, **kwargs)

    def cut_short(*args: tp.Any, **kwargs: tp.Any) -> bytes:
        data = read(*args, **kwargs)
        return data[:-1] if next(cuts, False) else data  # the first range's answer

    monkeypatch.setattr(files, "open", disconnect)
    monkeypatch.setattr(files, "cat_file", cut_short)
    monkeypatch.setattr("time.sleep", lambda _: None)
    source, target = str(tmp_path / "source.zip"), tmp_path / "out/data.bin"
    content = np.random.default_rng(0).bytes(2**23 + 1000)  # two ranges
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("other.bin", b"other")
        archive.writestr("sub/data.bin", content)
        archive.writestr("compressed.bin", content, zipfile.ZIP_DEFLATED)
    part = target.with_name("data.bin.part")
    part.parent.mkdir()
    part.write_bytes(content[:500])
    download.fetch_zip_member(source, "sub/data.bin", target)
    assert target.read_bytes() == content and next(cuts, None) is None
    part.write_bytes(bytes(500))
    with pytest.raises(RuntimeError, match="CRC"):
        download.fetch_zip_member(source, "sub/data.bin", target, overwrite=True)
    assert target.read_bytes() == content and not part.exists()
    with pytest.raises(ValueError, match="compressed"):
        download.fetch_zip_member(source, "compressed.bin", tmp_path / "other")


def test_figshare_retries_a_corrupt_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    md5 = hashlib.md5(b"good").hexdigest()
    listing = Mock(text=json.dumps([{"name": "a.h5", "id": 7, "computed_md5": md5}]))
    responses = [listing]
    for status, content in [(429, b""), (200, b"error page"), (200, b"good")]:
        response = MagicMock(status_code=status)
        response.__enter__.return_value = response
        response.iter_content.return_value = [content[:2], content[2:]]
        responses.append(response)
    monkeypatch.setattr("requests.get", Mock(side_effect=responses))
    obj = download.Figshare(study="1", dset_dir=tmp_path / "s")
    obj._download()
    assert [path.name for path in obj._dl_dir.iterdir()] == ["a.h5"]
    assert (obj._dl_dir / "a.h5").read_bytes() == b"good"


@pytest.mark.parametrize("name", ["Synapse", "Eegdash", "Donders"])
def test_backend_rejects_selection_filters(name: str, tmp_path: Path) -> None:
    cls = getattr(download, name)
    extra = _EXTRA_KWARGS.get(name, {})
    env = _ENV_VARS.get(name, {})
    with patch.dict(os.environ, env):
        obj = cls(study="s", dset_dir=tmp_path / name, include=["sub-01"], **extra)
    with pytest.raises(NotImplementedError, match="selective downloading"):
        obj._download()


class _OpenNeuroRequirementsMeg(download.OpenneuroMixin, bids.BidsMeg):
    dataset_name: tp.ClassVar[str] = "ds000000"
    dataset_tag: tp.ClassVar[str | None] = "1.3.0"
    nworkers: tp.ClassVar[int] = 3
    download_exclude: tp.ClassVar[tuple[str, ...]] = ("stimuli/**",)


class _OpenNeuroRequirementsFmri(download.OpenneuroMixin, bids.BidsFmri):
    dataset_name: tp.ClassVar[str] = "ds000001"


def test_download_import_does_not_load_bids_exporter() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from neuralfetch import download; "
            "assert download.OpenneuroMixin.__module__ == 'neuralfetch.download'; "
            "assert 'neuralfetch.bids' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_openneuro_mixin() -> None:
    assert download.OpenneuroMixin.__name__ == "OpenneuroMixin"
    assert not issubclass(download.OpenneuroMixin, download.BaseDownload)
    openneuro = "openneuro-py>=2026.4.0"
    assert {"mne-bids>=0.19", openneuro} <= set(_OpenNeuroRequirementsMeg.requirements)
    assert set(_OpenNeuroRequirementsFmri.requirements) == {"pybids", openneuro}


@pytest.mark.parametrize("cls", [_OpenNeuroRequirementsFmri, _OpenNeuroRequirementsMeg])
@pytest.mark.parametrize("overwrite", [False, True])
def test_openneuro_download_delegates(
    cls: tp.Any, overwrite: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = Mock()
    monkeypatch.setattr(download, "Openneuro", factory)
    instance = cls(path=tmp_path)
    instance._download(overwrite=overwrite)
    factory.assert_called_once_with(
        study=cls.dataset_name,
        dset_dir=instance.path,
        nworkers=cls.nworkers,
        exclude=list(cls.download_exclude),
        **({"tag": cls.dataset_tag} if cls.dataset_tag is not None else {}),
    )
    factory.return_value.download.assert_called_once_with(overwrite=overwrite)
    assert not instance.path.exists()
    assert instance.version == ""
    assert "dataset_tag" not in type(instance).model_fields


@pytest.fixture
def openneuro_client(monkeypatch: pytest.MonkeyPatch) -> Mock:
    client = Mock()
    monkeypatch.setitem(sys.modules, "openneuro", types.SimpleNamespace(download=client))
    monkeypatch.setattr(download.Openneuro, "_check_requirements", Mock())
    return client


@pytest.fixture
def pinned_openneuro(tmp_path: Path, openneuro_client: Mock) -> download.Openneuro:
    obj = download.Openneuro(study="ds000000", tag="1.3.0", dset_dir=tmp_path / "study")
    openneuro_client.side_effect = lambda **kwargs: (
        obj._dl_dir / "dataset_description.json"
    ).write_text(
        '{"DatasetDOI": "doi:10.18112/openneuro.ds000000.v1.3.0"}', encoding="utf8"
    )
    return obj


def test_openneuro_unpinned_behavior(tmp_path: Path, openneuro_client: Mock) -> None:
    obj = download.Openneuro(
        study="ds000000",
        dset_dir=tmp_path / "study",
        nworkers=3,
        include=["sub-01"],
        exclude=["derivatives"],
    )
    marker = obj.get_success_file()
    assert marker.name == "openneuro_ds000000_success_download.txt"
    obj.download()
    openneuro_client.assert_called_once_with(
        dataset="ds000000",
        target_dir=obj._dl_dir,
        include=["sub-01"],
        exclude=["derivatives"],
        max_concurrent_downloads=3,
    )
    (obj._dl_dir / "dataset_description.json").write_text(
        '{"DatasetDOI": "doi:10.18112/openneuro.ds000000.v1.3.0"}',
        encoding="utf8",
    )
    pinned = download.Openneuro(
        study=obj.study,
        tag="1.3.0",
        dset_dir=obj.dset_dir,
        include=obj.include,
        exclude=obj.exclude,
    )
    before = {path.name: path.read_bytes() for path in obj._dl_dir.iterdir()}
    with pytest.raises(RuntimeError, match="cannot safely resume"):
        pinned.download()
    assert not pinned._get_snapshot_file().exists()
    assert {path.name: path.read_bytes() for path in obj._dl_dir.iterdir()} == before
    obj.download()
    marker.unlink()
    (obj._dl_dir / "data.txt").write_text("synthetic", encoding="utf8")
    with pytest.raises(RuntimeError, match="cannot safely resume"):
        obj.download()
    assert openneuro_client.call_count == 1
    obj.download(overwrite=True)
    assert openneuro_client.call_count == 2


def test_openneuro_pinned_markers_and_repair(
    pinned_openneuro: download.Openneuro, openneuro_client: Mock
) -> None:
    obj = pinned_openneuro
    marker = obj.get_success_file()
    legacy = obj._dl_dir / "openneuro_ds000000_success_download.txt"
    fetched = openneuro_client.side_effect
    assert marker.name == "openneuro_ds000000_tag-1.3.0_success_download.txt"
    obj.download()
    obj.download()
    assert marker.exists() and openneuro_client.call_count == 1
    obj._get_snapshot_file().unlink()
    obj.download()
    assert obj._get_snapshot_file().read_text("utf8") == "1.3.0"
    assert openneuro_client.call_count == 1, "backfill identity without re-downloading"
    marker.unlink()
    (obj._dl_dir / "dataset_description.json").unlink()
    openneuro_client.reset_mock()
    legacy.write_text("success", encoding="utf8")

    def partial(**kwargs: tp.Any) -> None:
        fetched(**kwargs)
        raise RuntimeError("synthetic failure")

    openneuro_client.side_effect = partial
    with pytest.raises(RuntimeError, match="synthetic failure"):
        obj.download()
    assert not legacy.exists() and not marker.exists()
    with pytest.raises(RuntimeError, match="overwrite=True"):
        obj.download()
    assert not marker.exists() and not legacy.exists()
    openneuro_client.assert_called_once_with(
        dataset="ds000000",
        tag="1.3.0",
        target_dir=obj._dl_dir,
        include=None,
        exclude=None,
        max_concurrent_downloads=5,
    )
    openneuro_client.side_effect = fetched
    obj.download(overwrite=True)
    obj.download()
    marker.unlink()
    legacy.write_text("success", encoding="utf8")
    with pytest.raises(RuntimeError, match="cannot safely resume"):
        obj.download()
    assert not marker.exists() and openneuro_client.call_count == 2
    openneuro_client.side_effect = RuntimeError("synthetic failure")
    with pytest.raises(RuntimeError, match="synthetic failure"):
        obj.download(overwrite=True)
    assert not marker.exists() and not legacy.exists()
    with pytest.raises(RuntimeError, match="overwrite=True"):
        obj.download()
    assert openneuro_client.call_count == 3
    openneuro_client.side_effect = fetched
    obj.download(overwrite=True)
    assert marker.exists()
    description = obj._dl_dir / "dataset_description.json"
    for prefix in ("doi:", "https://doi.org/", "http://doi.org/"):
        description.write_text(
            '{"DatasetDOI": "' + prefix + '10.18112/openneuro.ds000000.v1.3.0"}',
            encoding="utf8",
        )
        obj.download()
    assert openneuro_client.call_count == 4, (
        "normalized DOI reuse must not download again"
    )
    for overwrite in (False, True):
        other = download.Openneuro(study=obj.study, tag="1.4.0", dset_dir=obj.dset_dir)
        with pytest.raises(RuntimeError, match="separate dset_dir"):
            other.download(overwrite=overwrite)
        assert not other.get_success_file().exists()
    (obj._dl_dir / "dataset_description.json").write_text(
        '{"DatasetDOI": "doi:10.18112/openneuro.ds000000.v1.4.0"}', encoding="utf8"
    )
    for overwrite in (False, True):
        with pytest.raises(RuntimeError, match="separate dset_dir"):
            obj.download(overwrite=overwrite)
    assert openneuro_client.call_count == 4


@pytest.mark.parametrize(
    "metadata", [None, "{}", '{"DatasetDOI": "doi:10.18112/openneuro.ds000000.v1.4.0"}']
)
def test_openneuro_invalid_fetched_snapshot(
    pinned_openneuro: download.Openneuro, openneuro_client: Mock, metadata: str | None
) -> None:
    obj = pinned_openneuro
    openneuro_client.side_effect = lambda **kwargs: (
        (obj._dl_dir / "dataset_description.json").write_text(metadata, encoding="utf8")
        if metadata is not None
        else None
    )
    with pytest.raises(RuntimeError):
        obj.download()
    assert not obj.get_success_file().exists()


def test_openneuro_tag_is_a_safe_marker_component(tmp_path: Path) -> None:
    for tag in ("", "../1.3.0", "a/b", "1.3.0\n", "1.3.0?x"):
        with pytest.raises(ValueError):
            download.Openneuro(study="ds000000", tag=tag, dset_dir=tmp_path / "study")
        assert not (tmp_path / "study").exists()


@pytest.mark.parametrize("metadata", [None, "not JSON", "{}"])
def test_openneuro_marked_metadata_repair(
    pinned_openneuro: download.Openneuro, openneuro_client: Mock, metadata: str | None
) -> None:
    obj = pinned_openneuro
    obj.download()
    marker = obj.get_success_file()
    description = obj._dl_dir / "dataset_description.json"
    (obj._dl_dir / "data.bin").write_bytes(b"synthetic recording")

    def corrupt() -> None:
        if metadata is None:
            description.unlink()
        else:
            description.write_text(metadata, encoding="utf8")

    corrupt()
    with patch.object(
        obj, "_check_snapshot", side_effect=AssertionError("getter validates")
    ):
        assert obj.get_success_file() == marker
        obj._has_local_data()
    with pytest.raises(RuntimeError, match="valid snapshot metadata"):
        obj.download()
    assert openneuro_client.call_count == 1
    obj._get_snapshot_file().unlink()
    obj.download(overwrite=True)
    assert marker.exists()
    assert openneuro_client.call_count == 2
    corrupt()
    openneuro_client.side_effect = RuntimeError("synthetic repair failure")
    with pytest.raises(RuntimeError, match="synthetic repair failure"):
        obj.download(overwrite=True)
    assert not marker.exists()
    assert obj._get_snapshot_file().read_text("utf8") == obj.tag
    with pytest.raises(RuntimeError, match="valid snapshot metadata"):
        obj.download()
    assert openneuro_client.call_count == 3
    obj._get_snapshot_file().unlink()
    with pytest.raises(RuntimeError, match="valid snapshot metadata"):
        obj.download(overwrite=True)
    assert openneuro_client.call_count == 3


def test_openneuro_pinned_target_cannot_be_certified_unpinned(
    pinned_openneuro: download.Openneuro, openneuro_client: Mock
) -> None:
    pinned = pinned_openneuro
    pinned.download()
    unpinned = download.Openneuro(study=pinned.study, dset_dir=pinned.dset_dir)
    marker = unpinned.get_success_file()
    before = {p.name: p.read_bytes() for p in pinned._dl_dir.iterdir()}
    for existing_generic_marker in (False, True):
        if existing_generic_marker:
            marker.write_text("synthetic legacy marker", encoding="utf8")
            before[marker.name] = marker.read_bytes()
        for overwrite in (False, True):
            with pytest.raises(RuntimeError, match="separate dset_dir"):
                unpinned.download(overwrite=overwrite)
            assert {p.name: p.read_bytes() for p in pinned._dl_dir.iterdir()} == before
        assert marker.exists() is existing_generic_marker
    assert openneuro_client.call_count == 1


@pytest.mark.parametrize(
    "state", ["failed-before-metadata", "failed-after-metadata", "deleted-success-marker"]
)
def test_openneuro_snapshot_identity_survives_incomplete_transfers(
    pinned_openneuro: download.Openneuro, openneuro_client: Mock, state: str
) -> None:
    pinned = pinned_openneuro
    fetched = openneuro_client.side_effect
    if state == "deleted-success-marker":
        pinned.download()
        pinned.get_success_file().unlink()
    else:

        def partial(**kwargs: tp.Any) -> None:
            if state == "failed-after-metadata":
                fetched(**kwargs)
            raise RuntimeError("synthetic partial transfer")

        openneuro_client.side_effect = partial
        with pytest.raises(RuntimeError, match="synthetic partial transfer"):
            pinned.download()
    identity = pinned._get_snapshot_file()
    assert identity.read_text("utf8") == "1.3.0"
    assert not pinned.get_success_file().exists()
    before = {p.name: p.read_bytes() for p in pinned._dl_dir.iterdir()}
    for tag in (None, "1.4.0"):
        other = download.Openneuro(study=pinned.study, tag=tag, dset_dir=pinned.dset_dir)
        for overwrite in (False, True):
            with pytest.raises(RuntimeError, match="separate dset_dir"):
                other.download(overwrite=overwrite)
            assert {p.name: p.read_bytes() for p in pinned._dl_dir.iterdir()} == before
        assert not other.get_success_file().exists()
    assert openneuro_client.call_count == 1
    openneuro_client.side_effect = fetched
    pinned.download(overwrite=True)
    assert identity.read_text("utf8") == "1.3.0"
    assert pinned.get_success_file().exists()
    assert openneuro_client.call_count == 2


@pytest.fixture
def datalad_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    dataset = MagicMock(path=str(tmp_path / "repo"))
    dataset.status.return_value = []
    api = types.ModuleType("datalad.api")
    api.clone = MagicMock(return_value=dataset)  # type: ignore[attr-defined]
    module = types.ModuleType("datalad")
    module.api = api  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datalad", module)
    monkeypatch.setitem(sys.modules, "datalad.api", api)
    return dataset


def test_datalad_empty_selection_gets_no_payload(
    tmp_path: Path, datalad_dataset: MagicMock, caplog: pytest.LogCaptureFixture
) -> None:
    obj = _datalad(tmp_path, include=["sub-03"], threads=2)
    obj._download()
    datalad_dataset.get.assert_called_once_with(
        ".", recursive=True, get_data=False, jobs=2
    )
    assert "No files matched" in caplog.text


@pytest.mark.parametrize("phase", ["metadata", "selection", "payload"])
def test_datalad_failure_leaves_no_marker(
    tmp_path: Path, datalad_dataset: MagicMock, phase: str
) -> None:
    obj = _datalad(tmp_path, include=["sub-01"])
    datalad_dataset.status.return_value = [
        {"path": str(Path(datalad_dataset.path) / "sub-01/a.bin"), "type": "file"}
    ]
    error = RuntimeError("boom")
    if phase == "selection":
        datalad_dataset.status.side_effect = error
    else:
        datalad_dataset.get.side_effect = [error] if phase == "metadata" else [[], error]
    with (
        patch.object(download.Datalad, "_check_requirements"),
        pytest.raises(RuntimeError, match="boom"),
    ):
        obj.download()
    assert not obj.get_success_file().exists()


@pytest.mark.parametrize(
    "first,second",
    [
        ({"include": ["sub-01"]}, {"include": ["sub-01", "sub-02"]}),
        ({"include": ["sub-*"], "exclude": ["sub-02"]}, {"include": ["sub-*"]}),
        ({"include": ["sub-01"]}, {}),
    ],
)
def test_download_changed_selection_runs_without_overwrite(
    tmp_path: Path, first: dict, second: dict
) -> None:
    with (
        patch.object(download.S3, "_check_requirements"),
        patch.object(download.S3, "_download") as fetch,
    ):
        _s3(tmp_path, **first).download()
        _s3(tmp_path, **second).download()
    assert fetch.call_count == 2
    assert all(call.kwargs == {"overwrite": False} for call in fetch.call_args_list)


def test_download_equivalent_selection_skips(tmp_path: Path) -> None:
    with (
        patch.object(download.S3, "_check_requirements"),
        patch.object(download.S3, "_download") as fetch,
    ):
        _s3(tmp_path, include=["sub-01", "sub-02"], exclude=["*.json"]).download()
        _s3(
            tmp_path, include=["sub-02", "sub-01", "sub-01"], exclude=["*.json"]
        ).download()
    fetch.assert_called_once_with(overwrite=False)


@pytest.mark.parametrize("marker", ["success", '{"include":'])
def test_download_old_or_incomplete_marker_is_rechecked(
    tmp_path: Path, marker: str
) -> None:
    obj = _s3(tmp_path)
    obj.get_success_file().write_text(marker, encoding="utf8")
    with (
        patch.object(download.S3, "_check_requirements"),
        patch.object(obj, "_download") as fetch,
    ):
        obj.download()
    fetch.assert_called_once_with(overwrite=False)


@pytest.mark.parametrize("overwrite", [False, True])
def test_download_failed_rerun_invalidates_marker(
    tmp_path: Path, overwrite: bool
) -> None:
    obj = _s3(tmp_path, include=["sub-01"])
    with (
        patch.object(download.S3, "_check_requirements"),
        patch.object(obj, "_download") as fetch,
    ):
        obj.download()
        if not overwrite:
            obj.include = ["sub-02"]
        fetch.side_effect = RuntimeError("boom")
        with pytest.raises(RuntimeError, match="boom"):
            obj.download(overwrite=overwrite)
        assert not obj.get_success_file().exists()
        fetch.side_effect = None
        obj.download()
    assert fetch.call_count == 3


@pytest.mark.parametrize("tag", [None, "1.3.0"])
def test_openneuro_changed_selection_cannot_claim_success(
    tmp_path: Path, openneuro_client: Mock, tag: str | None
) -> None:
    obj = download.Openneuro(study="ds000000", tag=tag, dset_dir=tmp_path / "study")
    if tag is not None:
        openneuro_client.side_effect = lambda **kwargs: (
            obj._dl_dir / "dataset_description.json"
        ).write_text(
            '{"DatasetDOI": "doi:10.18112/openneuro.ds000000.v1.3.0"}', encoding="utf8"
        )
    obj.download()
    payload = obj._dl_dir / "data.bin"
    payload.write_bytes(b"unchanged recording")
    before = payload.stat().st_mtime_ns
    obj.include = ["sub-02"]
    with pytest.raises(RuntimeError, match="cannot safely resume"):
        obj.download()
    assert openneuro_client.call_count == 1
    assert not obj.get_success_file().exists()
    assert payload.read_bytes() == b"unchanged recording"
    assert payload.stat().st_mtime_ns == before


def test_donders_keeps_complete_old_marker(tmp_path: Path) -> None:
    with patch.dict(os.environ, _ENV_VARS["Donders"]):
        obj = download.Donders(study="s", dset_dir=tmp_path / "s", study_id="test")
    existing = obj._dl_dir / "s/a.bin"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"original")
    obj.get_success_file().write_text("success", encoding="utf8")
    with patch.object(download.subprocess, "run") as request:
        obj.download()
    request.assert_not_called()
    assert existing.read_bytes() == b"original"
    assert obj.get_success_file().read_text(encoding="utf8") == "success"


def test_download_preflight_failure_invalidates_marker(tmp_path: Path) -> None:
    obj = _s3(tmp_path)
    with (
        patch.object(download.S3, "_check_requirements"),
        patch.object(obj, "_download"),
    ):
        obj.download()
    with (
        patch.object(
            download.S3, "_check_requirements", side_effect=RuntimeError("boom")
        ),
        pytest.raises(RuntimeError, match="boom"),
    ):
        obj.download(overwrite=True)
    assert not obj.get_success_file().exists()


@pytest.fixture
def fake_http_transfer(tmp_path, monkeypatch):
    import pooch

    state = {"payload": b"downloaded", "fail": False, "modes": []}

    def transfer(url, output_file, pooch):
        path = Path(output_file)
        state["modes"].append(stat.S_IMODE(path.stat().st_mode))
        assert state["modes"][-1] == 0o600
        path.write_bytes(state["payload"])
        if state["fail"]:
            raise RuntimeError("HTTP transfer failed")

    monkeypatch.setattr(pooch, "HTTPDownloader", lambda **kwargs: transfer)
    yield state
    assert not list(tmp_path.glob(".neuralfetch-permissions-*"))
    assert not list((tmp_path / "download").glob(".neuralfetch-permissions-*"))


def fetch_file(dest, payload=b"downloaded"):
    download.download_file(
        "https://example.com/data",
        dest,
        file_hash="sha256:" + hashlib.sha256(payload).hexdigest(),
    )


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_download_inherited_umask_subprocess(tmp_path):
    import subprocess

    code = """
import hashlib, os, stat, sys
from pathlib import Path
from unittest.mock import patch
import pooch
from neuralfetch import download
def transfer(url, output_file, pooch):
    assert stat.S_IMODE(os.stat(output_file).st_mode) == 0o600
    Path(output_file).write_bytes(b'downloaded')
pooch.HTTPDownloader = lambda **kwargs: transfer
for mask, expected in [(0o002, 0o664), (0o007, 0o660), (0o077, 0o600), (0o022, 0o644)]:
    os.umask(mask)
    path = Path(sys.argv[1]) / str(mask)
    with patch.object(os, 'umask', side_effect=AssertionError('Production touched umask')):
        download.download_file('https://example.com/data', path, file_hash='sha256:' + hashlib.sha256(b'downloaded').hexdigest())
    assert os.umask(mask) == mask
    assert stat.S_IMODE(path.stat().st_mode) == expected, mask
    assert path.read_bytes() == b'downloaded'
assert not list(path.parent.glob('.neuralfetch-permissions-*'))
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        env={**os.environ, "PYTHONPATH": str(Path(download.__file__).parents[1])},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
@pytest.mark.parametrize("symlink", [False, True])
def test_download_cache_and_update(tmp_path, fake_http_transfer, symlink):
    target = tmp_path / "private"
    target.write_bytes(b"private")
    target.chmod(0o600)
    dest = tmp_path / "cached-link" if symlink else target
    if symlink:
        dest.symlink_to(target)
    fetch_file(dest, b"private")
    assert fake_http_transfer["modes"] == []
    if symlink:
        with pytest.raises(ValueError, match="symlink"):
            fetch_file(dest)
        assert dest.is_symlink() and dest.resolve() == target
        assert target.read_bytes() == b"private"
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
        assert fake_http_transfer["modes"] == []
    else:
        reference = tmp_path / "normal"
        reference.touch()
        assert stat.S_IMODE(dest.stat().st_mode) == 0o600
        fetch_file(dest)
        assert dest.read_bytes() == b"downloaded"
        assert stat.S_IMODE(dest.stat().st_mode) == stat.S_IMODE(reference.stat().st_mode)


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
@pytest.mark.parametrize("replacement", ["regular", "symlink"])
def test_download_replaced_output_refused(
    tmp_path, fake_http_transfer, monkeypatch, replacement
):
    import pooch

    dest = tmp_path / "data"
    private = tmp_path / "private"
    private.write_bytes(b"private")
    private.chmod(0o600)
    retrieve = pooch.retrieve

    def swapped(*args, **kwargs):
        result = retrieve(*args, **kwargs)
        Path(result).rename(tmp_path / "verified-backup")
        if replacement == "symlink":
            Path(result).symlink_to(private)
        else:
            Path(result).write_bytes(b"private")
            Path(result).chmod(0o600)
        return result

    monkeypatch.setattr(pooch, "retrieve", swapped)
    with pytest.raises(OSError if replacement == "symlink" else ValueError):
        fetch_file(dest)
    assert private.read_bytes() == dest.read_bytes() == b"private"
    assert (
        stat.S_IMODE(private.stat().st_mode) == stat.S_IMODE(dest.stat().st_mode) == 0o600
    )


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
@pytest.mark.parametrize(
    "failure,error,expected",
    [
        ("http", RuntimeError, b"private"),
        ("checksum", ValueError, b"private"),
        ("probe", PermissionError, b"downloaded"),
        ("chmod", PermissionError, b"downloaded"),
    ],
)
def test_zenodo_failed_download(
    tmp_path, fake_http_transfer, monkeypatch, failure, error, expected
):
    obj = download.Zenodo(study="test", record_id="1", dset_dir=tmp_path)
    dest = obj._dl_dir / "info.json"
    dest.write_bytes(b"private")
    dest.chmod(0o600)
    fake_http_transfer["fail"] = failure == "http"
    payload = b"incorrect checksum" if failure == "checksum" else b"downloaded"
    checksum = "sha256:" + hashlib.sha256(payload).hexdigest()
    if failure == "probe":
        original_open = os.open

        def failed_probe(path, flags, *args, **kwargs):
            if Path(path).name.startswith(".neuralfetch-permissions-"):
                raise PermissionError("probe failed")
            return original_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", failed_probe)
    elif failure == "chmod":
        monkeypatch.setattr(
            os, "fchmod", MagicMock(side_effect=PermissionError("chmod failed"))
        )
    with (
        patch.object(obj, "_fetch_file_metadata", return_value={"info.json": checksum}),
        patch.object(obj, "_check_requirements"),
        pytest.raises(error),
    ):
        obj.download(overwrite=True)
    assert not obj.get_success_file().exists()
    assert dest.read_bytes() == expected
    assert stat.S_IMODE(dest.stat().st_mode) == 0o600


def test_download_without_posix_permission_support(
    tmp_path, fake_http_transfer, monkeypatch
):
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    dest = tmp_path / "data"
    fetch_file(dest)
    assert dest.read_bytes() == fake_http_transfer["payload"]
    assert stat.S_IMODE(dest.stat().st_mode) == 0o600
    assert fake_http_transfer["modes"] == [0o600]


def test_download_api_has_no_permission_options():
    import inspect

    assert "file_mode" not in inspect.signature(download.download_file).parameters
    assert "file_mode" not in download.Zenodo.model_fields

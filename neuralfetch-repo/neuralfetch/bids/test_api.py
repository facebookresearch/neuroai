# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import subprocess
import sys
import typing as tp
from pathlib import Path

import pytest

import neuralset as ns
from neuralfetch import bids
from neuralset import base
from neuralset.events import study


@pytest.mark.parametrize(
    "name", ["BidsEeg", "BidsFmri", "BidsFnirs", "BidsIeeg", "BidsMeg"]
)
def test_public_bids_base(name: str, tmp_path: Path) -> None:
    cls = getattr(bids, name)
    assert not hasattr(ns, name)
    assert cls.__name__ == name
    assert cls.__module__ == "neuralfetch.bids.study"
    assert issubclass(cls, ns.Study)
    assert name not in ns.Study.catalog()
    with pytest.raises(TypeError, match=f"{name} cannot be instantiated directly"):
        cls(path=tmp_path)
    with pytest.raises(TypeError, match="cannot be instantiated directly"):
        ns.Step.model_validate({"name": name, "path": tmp_path})
    assert name not in study.STUDY_PATHS


def test_bids_public_namespace() -> None:
    assert bids.__all__ == [
        "BidsEeg",
        "BidsExporter",
        "BidsFmri",
        "BidsFnirs",
        "BidsIeeg",
        "BidsMeg",
        "study_to_bids",
    ]
    assert not hasattr(ns, "BidsMne")
    assert not hasattr(bids, "BidsMne")
    assert not hasattr(bids, "OpenneuroMixin")
    assert bids.BidsExporter.__module__ == "neuralfetch.bids.export"
    assert bids.study_to_bids.__module__ == "neuralfetch.bids.export"


def test_named_subclass_registers_and_roundtrips(tmp_path: Path) -> None:
    class PublicBidsApiMeg(bids.BidsMeg):
        pass

    class PublicBidsApiMegChild(PublicBidsApiMeg):
        pass

    for cls in (PublicBidsApiMeg, PublicBidsApiMegChild):
        assert ns.Study.catalog()[cls.__name__] is cls
        instance = cls(path=tmp_path)
        assert instance.path == tmp_path / cls.__name__
        assert isinstance(ns.Study(**instance.model_dump()), cls)
        assert isinstance(ns.Step(**instance.model_dump()), cls)
        assert "_register_study" not in instance.model_dump()


def test_registration_opt_out_is_not_inherited(tmp_path: Path) -> None:
    class PublicBidsApiBase(ns.Study, register=False):
        pass

    class PublicBidsApiConcrete(PublicBidsApiBase):
        pass

    assert "PublicBidsApiBase" not in ns.Study.catalog()
    assert ns.Study.catalog()["PublicBidsApiConcrete"] is PublicBidsApiConcrete
    with pytest.raises(TypeError, match="cannot be instantiated directly"):
        PublicBidsApiBase(path=tmp_path)
    assert isinstance(PublicBidsApiConcrete(path=tmp_path), PublicBidsApiBase)


@pytest.mark.parametrize("package", ["neuralset", "neuralfetch.bids"])
def test_import_without_optional_bids_readers(package: str) -> None:
    blocked = {"bids", "mne_bids"}
    if package == "neuralset":
        blocked.add("neuralfetch")
    code = f"""
import importlib
import importlib.abc
import sys

class BlockOptionalImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {blocked!r}:
            raise ModuleNotFoundError(fullname)

sys.meta_path.insert(0, BlockOptionalImports())
package = importlib.import_module({package!r})
assert not {blocked!r}.intersection(sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_missing_bids_reader_has_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    original = base.importlib.util.find_spec

    def find_spec(name: str, *args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        if name in {"mne_bids", "bids"}:
            return None
        return original(name, *args, **kwargs)

    monkeypatch.setattr(base.importlib.util, "find_spec", find_spec)
    with pytest.raises(ModuleNotFoundError, match="pip install 'mne-bids>=0.19'"):
        bids.BidsMeg._check_requirements()
    with pytest.raises(ModuleNotFoundError, match="pip install pybids"):
        bids.BidsFmri._check_requirements()

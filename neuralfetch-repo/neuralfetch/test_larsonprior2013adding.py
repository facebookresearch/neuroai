# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import inspect
import typing as tp
from pathlib import Path

import mne
import numpy as np
import pytest
from mne.io.bti.bti import _get_bti_dev_t
from scipy.spatial.transform import Rotation

from neuralfetch.studies.larsonprior2013adding import LarsonPrior2013AddingMotor


def test_load_raw_maps_sensors_to_the_4d_head_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dev_ctf_t = np.eye(4)  # 4D device -> 4D head frame (ALS), from the coil fit
    dev_ctf_t[:3, :3] = Rotation.from_euler("xyz", [5, -8, 12], degrees=True).as_matrix()
    dev_ctf_t[:3, 3] = [-0.03, 0.005, 0.13]
    sensor_als = np.array([0.02, -0.03, 0.09])  # 4D head frame, as the 4D files store it

    def read_raw_bti(*args: tp.Any, **kwargs: tp.Any) -> mne.io.RawArray:
        raw = mne.io.RawArray(np.zeros((1, 10)), mne.create_info(["A1"], 1000.0, "mag"))
        # MNE's conversion of the 4D coil positions to its device frame
        to_device = _get_bti_dev_t() @ np.linalg.inv(dev_ctf_t)
        raw.info["chs"][0]["loc"][:3] = mne.transforms.apply_trans(to_device, sensor_als)
        with raw.info._unlock():
            raw.info["dev_ctf_t"] = mne.transforms.Transform(
                "ctf_meg", "ctf_head", dev_ctf_t
            )
        return raw

    monkeypatch.setattr(mne.io, "read_raw_bti", read_raw_bti)
    study = LarsonPrior2013AddingMotor(path=tmp_path)
    raw = study._load_raw(dict(subject="100307", run=10, task="Motort"))
    head = mne.transforms.apply_trans(
        raw.info["dev_head_t"], raw.info["chs"][0]["loc"][:3]
    )
    x, y, z = sensor_als  # anterior, left, superior -> right, anterior, superior
    np.testing.assert_allclose(head, [-y, x, z], atol=1e-12)


def test_bti_dev_t_is_the_device_frame_of_read_raw_bti() -> None:
    defaults = inspect.signature(mne.io.read_raw_bti).parameters
    rotation_x, translation = (defaults[k].default for k in ("rotation_x", "translation"))
    np.testing.assert_array_equal(
        _get_bti_dev_t(), _get_bti_dev_t(rotation_x, translation)
    )
    expected = np.array([[0, -1, 0, 0], [1, 0, 0, 0.02], [0, 0, 1, 0.11], [0, 0, 0, 1]])
    np.testing.assert_allclose(_get_bti_dev_t(), expected, atol=1e-12)


def test_download_raises_the_manual_steps(tmp_path: Path) -> None:
    from neuralfetch.studies.vanessen2012human import VanEssen2012HumanRest

    study = LarsonPrior2013AddingMotor(path=tmp_path)
    with pytest.raises(RuntimeError, match="does not download HCP data") as err:
        study._download(aws_access_key_id="x", aws_secret_access_key="y")
    msg = str(err.value)
    assert "Data Use Terms" in msg
    for run in study._RUNS:  # every file the loader reads, under download/
        for rel in study._paths("<subject>", run).values():
            assert f"{study.path}/download/{rel}" in msg
    rest = VanEssen2012HumanRest(path=tmp_path)
    with pytest.raises(RuntimeError, match="does not download HCP data") as err:
        rest._download()
    assert "/fmri/<subject>/MNINonLinear/Results/<run>/Movement_Regressors.txt" in str(
        err.value
    )
    assert not rest.requirements and not study.requirements  # no s5cmd needed

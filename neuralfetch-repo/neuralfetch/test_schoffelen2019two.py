# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import pytest

from neuralfetch.studies import schoffelen2019two as mous


def test_download_links_then_raises_the_manual_steps(tmp_path: Path) -> None:
    study = mous.Schoffelen2019TwoRest(path=tmp_path)
    study.path.mkdir()  # as Study.download does before _download
    with pytest.raises(RuntimeError, match=mous.MOUS_COLLECTION) as err:
        study._download()
    msg = str(err.value)
    assert f"{tmp_path}/MOUS/download/participants.tsv" in msg
    assert f"{tmp_path}/Schoffelen2019TwoRest -> MOUS" in msg
    assert not hasattr(mous, "download_mous")  # the Donders download is not public
    for name in mous.MOUS_STUDY_NAMES:  # linked already, so data placed by hand resolves
        assert (tmp_path / name).resolve() == (tmp_path / "MOUS").resolve()
    data = tmp_path / "MOUS" / "download"
    data.mkdir()
    (data / "participants.tsv").write_text("participant_id\tsex\tage\n", "utf8")
    study._download()

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Missing scores stay visible and never require nonexistent cached figures."""

import json

import pytest
from lxml import html
from test_combine import source

from neuralreport._utils import record_path_for
from neuralreport.combine import combine_reports


@pytest.mark.parametrize("n_scored", [0, None, False, 0.0])
def test_unavailable_decoding_has_no_figure_requirement(tmp_path, n_scored):
    paths = [source(tmp_path, "video"), source(tmp_path, "action")]
    record_path = record_path_for(paths[1])
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["analyses"]["decoding"]["n_subjects_scored"] = n_scored
    record["index"]["figures"].pop("decoding")
    record["verdict"] = record["index"]["verdict"] = "no_signal_check"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    before = record_path.read_bytes()
    out = tmp_path / "study" / "combined_validation.html"
    combine_reports(paths, out, served_root=tmp_path)
    doc = html.fromstring(out.read_text(encoding="utf-8"))
    unavailable = doc.xpath('//*[@data-task-panel="action"]')[0]
    assert "No scored decoding subjects." in unavailable.text_content()
    assert not unavailable.xpath('.//img[contains(@class,"cached-decoding-frame")]')
    assert doc.xpath(
        '//*[@data-task-panel="video"]//img[contains(@class,"cached-decoding-frame")]'
    )
    assert record_path.read_bytes() == before
    assert (
        json.loads(record_path_for(out).read_text(encoding="utf-8"))["verdict"]
        == "no_signal_check"
    )


def test_scored_decoding_still_requires_figure(tmp_path):
    paths = [source(tmp_path, "video"), source(tmp_path, "action")]
    record_path = record_path_for(paths[1])
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["index"]["figures"].pop("decoding")
    record_path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="missing cached decoding figure"):
        combine_reports(
            paths, tmp_path / "study" / "combined_validation.html", served_root=tmp_path
        )

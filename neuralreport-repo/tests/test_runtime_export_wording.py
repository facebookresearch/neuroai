# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Runtime stays in Python; browser/server export messages share plain TOML."""

import copy
import json
from importlib import resources

from lxml import html

from neuralreport import _assets, single_file
from neuralreport._wording import wording
from neuralreport.export import collect_export_files
from neuralreport.report import runtime


def _messages(module: str) -> dict[str, str]:
    return json.loads(module.removeprefix("export const messages = ").removesuffix(";\n"))


def test_export_toml_is_packaged_text_and_returns_fresh_tables():
    name, table = "export", "messages"
    assert resources.files("neuralreport").joinpath("report", f"{name}.toml").is_file()
    original = wording(name, table)
    assert original and all(isinstance(value, str) for value in original.values())
    changed = wording(name, table)
    changed[next(iter(changed))] = "mutation"
    assert wording(name, table) == original


def test_runtime_templates_remain_in_python_and_escape_dynamic_values():
    assert (
        not resources.files("neuralreport").joinpath("report", "runtime.toml").is_file()
    )
    rendered = runtime.render_runtime(
        {"cluster": '<img src="x" onerror="bad()">'},
        previous={"mode": "force", "phases": {"decoding": 12.0}},
    )
    assert "may have been reused from cache" in rendered
    assert "it ran on" not in rendered
    assert "historical measurements, not this invocation's elapsed time" in rendered
    assert "Configured cluster: <code>&lt;img" in rendered
    assert not html.fromstring("<div>" + rendered + "</div>").xpath(".//img")


def test_runtime_tables_keep_measurements_labels_and_provenance():
    block = {
        "phases": {"decoding": 70.0},
        "steps": {"decoding": {"load": 30.0, "fit": 30.0}},
        "extractor_prepare": {"Feature": {"seconds": 12.0, "items": 0, "cached": 0}},
        "subject_compute": {
            "decoding": {
                "subject": {
                    "load_s": 0.0,
                    "fit_s": 2.0,
                    "score_s": 3.0,
                    "computed_at": "2026-11-07T12:00:00Z",
                }
            }
        },
        "slurm_jobs": {"job": 4.0},
        "slurm_queue": {"job": 0.0},
        "sections": {"results": 1.0},
    }
    original = copy.deepcopy(block)
    rendered = runtime.render_runtime(
        block, generated_at="2026-11-07T12:00:00Z", elapsed_snapshot={"total_s": 0.0}
    )
    tree = html.fromstring("<div>" + rendered + "</div>")
    assert tree.xpath(".//caption/text()") == [
        "Pipeline phases",
        "Decoding / encoding steps (driver)",
        "Extractor preparation",
        "Per-subject scoring jobs",
        "Per-subject decoding compute",
        "Report sections",
    ]
    assert '<td>decoding: other</td><td class="num">10.0s</td>' in rendered
    assert "Elapsed before report rendering: 0.0s" in rendered
    assert "unavailable, not zero" in rendered
    assert "Rows can overlap" in rendered
    assert "<th>Queued</th>" in rendered
    assert block == original


def test_runtime_unknown_is_not_zero_and_previous_date_is_not_current():
    absent = runtime._prepare_table({"Feature": {"seconds": 12.0}})
    measured = runtime._prepare_table(
        {"Feature": {"seconds": 12.0, "items": 0, "cached": 0}}
    )
    assert '<td class="num">0</td>' not in absent
    assert '<td class="num">0</td>' in measured
    assert "unavailable, not zero" in absent
    prior = runtime._prior_timings_note(
        {
            "mode": "<script>bad()</script>",
            "recorded_at": "2026-11-07T12:00:00Z",
            "recorded_at_source": "file_mtime",
        }
    )
    assert "on or before 2026-11-07 12:00 UTC (approximate, from file timestamp)" in prior
    assert "historical measurements" in prior
    assert not html.fromstring(prior).xpath(".//script")
    assert "date unknown" in runtime._prior_timings_note({})


def test_export_python_and_generated_browser_messages_are_identical():
    expected = wording("export", "messages")
    assets = _assets.static_bundle_contents()
    assert _assets.EXPORT_MESSAGES_FILE not in _assets.STATIC_MODULE_FILES
    assert _messages(assets[_assets.EXPORT_MESSAGES_FILE]) == expected
    assert single_file.NO_TWIN_NOTE == expected["no_twin"]
    assert single_file.EVENTS_NOTE == expected["events"]
    assert all(value == expected[key] for key, value in single_file._MESSAGES.items())
    js = _assets.read_static("single_file_export.js")
    assert 'import { messages } from "./export_messages.js";' in js
    for key in (
        "no_twin",
        "events",
        "media",
        "source_provenance",
        "exporting",
        "exported",
        "export_failed",
        "participants",
        "task_results",
    ):
        assert f"messages.{key}" in js
    assert expected["no_twin"] not in js and expected["events"] not in js
    assert "export_messages.js" not in _assets.bundle_export_chrome()


def test_generated_message_module_is_escaped_json_data(monkeypatch):
    values = {"message": '</script><img onerror="bad()">\u2028\u2029'}
    monkeypatch.setattr(_assets, "wording", lambda name, table: dict(values))
    module = _assets.static_bundle_contents()[_assets.EXPORT_MESSAGES_FILE]
    assert "<" not in module
    assert "\\u2028" in module and "\\u2029" in module
    assert _messages(module) == values


def test_static_writers_emit_message_module_for_reports_and_combined_assets(tmp_path):
    expected = _assets.static_bundle_contents()[_assets.EXPORT_MESSAGES_FILE]
    static = _assets.write_static_bundle(tmp_path)
    assert (static / _assets.EXPORT_MESSAGES_FILE).read_text(encoding="utf-8") == expected
    (tmp_path / "index.html").write_text("<html/>", encoding="utf-8")
    manifest = collect_export_files(tmp_path)
    assert any(
        item.path == static / _assets.EXPORT_MESSAGES_FILE for item in manifest.files
    )
    assert set(_assets.static_bundle_contents()) == {
        *_assets.STATIC_MODULE_FILES,
        _assets.EXPORT_MESSAGES_FILE,
    }

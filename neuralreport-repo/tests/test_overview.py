# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
from pathlib import Path

import numpy as np
import pytest

from neuralreport import _overview


def _sidecar(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _grid(value: float) -> dict:
    return {"kind": "topomap", "metric": "Pearson r", "grid": [[value, None]] * 2}


def test_spatial_figure_weighs_studies_and_reuses_drawings(tmp_path, monkeypatch):
    drawn = []

    def topomap(grid, metric):
        drawn.append((grid, metric))
        return "<svg/>"

    monkeypatch.setattr(_overview, "_topomap_svg", topomap)
    sources = [
        ("A", _sidecar(tmp_path / "a1.json", _grid(1)), "correlation"),
        ("A", _sidecar(tmp_path / "a2.json", _grid(3)), "correlation"),
        ("B", _sidecar(tmp_path / "b.json", _grid(6)), "correlation"),
        ("C", tmp_path / "missing.json", "correlation"),
        ("D", _sidecar(tmp_path / "d.json", {"kind": "unknown"}), "correlation"),
        ("E", _sidecar(tmp_path / "e.json", _grid(0.5)), "r2"),
        ("F", _sidecar(tmp_path / "f.json", _grid(100)), None),
    ]
    figure = _overview.spatial_figure(tmp_path, sources)
    assert figure is not None
    assert (figure["kind"], figure["map"], figure["n_studies"]) == ("image", "topomap", 2)
    assert (tmp_path / figure["url"]).read_text(encoding="utf-8") == "<svg/>"
    ((grid, metric),) = drawn
    msg = "study means first: (mean(1, 3) + 6) / 2, not (1 + 3 + 6) / 3"
    np.testing.assert_array_equal(grid, [[4, np.nan], [4, np.nan]], err_msg=msg)
    assert metric == "Pearson r"
    assert figure["mixed_metrics"] and figure["metric"] == "Pearson r"
    assert _overview.spatial_figure(tmp_path, sources) == figure
    assert len(drawn) == 1, "unchanged inputs reuse the drawn figure"
    path = sources[2][1]
    original_stat = path.stat()
    _sidecar(path, _grid(8))
    assert path.stat().st_size == original_stat.st_size
    os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    replacement = _overview.spatial_figure(tmp_path, sources)
    assert replacement is not None and replacement["url"] != figure["url"]
    np.testing.assert_array_equal(drawn[-1][0], [[5, np.nan], [5, np.nan]])
    assert _overview.spatial_figure(tmp_path, sources[3:5]) is None


def test_spatial_selection_counts_distinct_studies(tmp_path, monkeypatch):
    drawn = []
    monkeypatch.setattr(
        _overview, "_topomap_svg", lambda grid, metric: drawn.append(grid) or "<svg/>"
    )
    repeated = {**_grid(100), "metric": "Pearson r"}
    payloads = [("A", repeated, "accuracy")] * 3 + [
        ("A", {"kind": "surface"}, "accuracy")
    ] * 6
    payloads += [
        ("B", _grid(2), "correlation"),
        ("C", {**_grid(6), "metric": "Other label"}, "correlation"),
    ]
    sources = [
        (study, _sidecar(tmp_path / f"{i}.json", payload), scorer)
        for i, (study, payload, scorer) in enumerate(payloads)
    ]
    figure = _overview.spatial_figure(tmp_path, sources)
    assert figure is not None
    assert (figure["map"], figure["metric"], figure["n_studies"]) == (
        "topomap",
        "Pearson r",
        2,
    )
    np.testing.assert_array_equal(drawn[0], [[4, np.nan], [4, np.nan]])


def test_spatial_figure_surfaces_and_electrodes(tmp_path, monkeypatch):
    surfaces, electrodes = [], []
    monkeypatch.setattr(
        _overview,
        "_surface_html",
        lambda values, mesh, metric: surfaces.append((values, mesh)) or "<html/>",
    )
    monkeypatch.setattr(
        _overview,
        "_electrodes_html",
        lambda points, metric: electrodes.append(points) or "<html/>",
    )
    n3, n4 = 642, 2562
    fine = {"kind": "surface", "mesh": "fsaverage4", "values": [1] * n4 + [3] * n4}
    coarse = {"kind": "surface", "mesh": "fsaverage3", "values": [3] * n3 + [5] * n3}
    figure = _overview.spatial_figure(
        tmp_path,
        [
            ("A", _sidecar(tmp_path / "fine.json", fine), "correlation"),
            ("B", _sidecar(tmp_path / "coarse.json", coarse), "correlation"),
        ],
    )
    assert figure is not None and (figure["kind"], figure["map"]) == ("html", "surface")
    ((values, mesh),) = surfaces
    msg = "averaged on the coarsest mesh: its vertices lead every finer one"
    assert mesh == "fsaverage3", msg
    np.testing.assert_array_equal(values, [2] * n3 + [4] * n3, err_msg=msg)

    depth = {"kind": "electrodes", "points": [[0, 0, 0, 0.1], [0, 0, 1, 0.2]]}
    repeat = {**depth, "points": [[0, 0, 0, 0.9]]}
    sources = [
        ("A", _sidecar(tmp_path / "a_repeat.json", repeat), "correlation"),
        ("A", _sidecar(tmp_path / "a.json", depth), "correlation"),
        ("B", _sidecar(tmp_path / "b.json", depth), "correlation"),
    ]
    figure = _overview.spatial_figure(tmp_path, sources)
    assert figure is not None and figure["map"] == "electrodes"
    assert figure["n_studies"] == 2 and not figure["mixed_metrics"]
    assert electrodes == [
        [(study, point) for study in ("A", "B") for point in depth["points"]]
    ]
    assert _overview.spatial_figure(tmp_path, sources[1:]) == figure
    assert _overview.spatial_figure(tmp_path, sources[::-1]) == figure
    assert len(electrodes) == 1, "unused variants do not invalidate the pooled figure"


def test_failed_surface_render_is_not_stored(tmp_path, monkeypatch):
    from neuralreport import plots

    monkeypatch.setattr(
        plots, "_fmri_surface_stat_html", lambda *a, **k: "<p>unavailable</p>"
    )
    payload = {"kind": "surface", "mesh": "fsaverage3", "values": [0.1] * 1284}
    sources = [("A", _sidecar(tmp_path / "s.json", payload), "correlation")]
    with pytest.raises(RuntimeError, match="surface map for fsaverage3 failed"):
        _overview.spatial_figure(tmp_path, sources)
    msg = "nothing cached: a rebuild retries the render"
    assert not list((tmp_path / _overview.OVERVIEW_DIR_NAME).iterdir()), msg


def test_spatial_figure_rejects_non_regular_cache_entries(tmp_path, monkeypatch):
    monkeypatch.setattr(_overview, "_topomap_svg", lambda *args: "<svg/>")
    sources = [("A", _sidecar(tmp_path / "s.json", _grid(0.2)), "correlation")]
    figure = _overview.spatial_figure(tmp_path, sources)
    assert figure is not None
    path = tmp_path / figure["url"]
    path.unlink()
    path.mkdir()

    with pytest.raises(ValueError, match="not a regular file"):
        _overview.spatial_figure(tmp_path, sources)
    assert path.is_dir()


@pytest.mark.parametrize(
    "payload",
    [_grid(0.2), {"kind": "electrodes", "points": [[0, 0, 0, 0.1], [0, 1, 0, -0.2]]}],
)
def test_spatial_figure_renders(tmp_path, payload):
    study = "Study <A> & B"
    metric = "Score <C> & D"
    figure = _overview.spatial_figure(
        tmp_path,
        [
            (
                study,
                _sidecar(tmp_path / "s.json", {**payload, "metric": metric}),
                "correlation",
            )
        ],
    )
    assert figure is not None
    text = (tmp_path / figure["url"]).read_text(encoding="utf-8")
    if figure["kind"] == "image":
        assert "<svg" in text
    else:
        assert "plotly" in text
        assert study not in text and metric not in text
        assert "Study &lt;A&gt; &amp; B" in text
        assert "Score &lt;C&gt; &amp; D" in text

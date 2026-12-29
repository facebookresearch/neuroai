# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import logging
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from exca.steps.backends import Cached
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from neuralreport import connectivity_analysis as ca
from neuralreport.config import FmriMetaConfig, StudyValidation
from neuralreport.figures import ReportFigures
from neuralreport.plots import networks as nx
from neuralreport.report.connectivity import _run_connectivity_section

# both hemispheres, as router.build._MESH_N_VERTICES["fsaverage3"]
_FSAVERAGE3_N_VERTICES = 1284


def test_timed_array_to_timeseries() -> None:
    ta = types.SimpleNamespace(data=np.arange(12).reshape(3, 4))  # 3 chans, 4 times
    ts = ca._timed_array_to_timeseries(ta)
    assert ts.shape == (4, 3), "time moves to the front"
    msg = "column 0 is the first channel's time-course"
    np.testing.assert_array_equal(ts[:, 0], np.arange(4), err_msg=msg)
    ta = types.SimpleNamespace(data=np.zeros((2, 3, 4, 5)))
    msg = "a volumetric (X, Y, Z, T) array flattens its spatial axes"
    assert ca._timed_array_to_timeseries(ta).shape == (5, 2 * 3 * 4), msg
    ta = types.SimpleNamespace(data=np.arange(5))
    assert ca._timed_array_to_timeseries(ta).shape == (5, 1), "1-D: a column"


def test_sensor_timeseries_aligns_named_channels_before_concatenation() -> None:
    runs = [
        types.SimpleNamespace(
            data=np.array([[1, 2], [10, 20]]),
            ch_names=["A", "B"],
            ch_types=["eeg", "eeg"],
        ),
        types.SimpleNamespace(
            data=np.array([[30, 40], [3, 4]]),
            ch_names=["B", "A"],
            ch_types=["eeg", "eeg"],
        ),
    ]
    extractor = types.SimpleNamespace(
        _event_types_helper=types.SimpleNamespace(
            extract=lambda events: list(range(len(events)))
        ),
        _get_data=lambda events: (runs[pos] for pos in events),
    )
    events = pd.DataFrame({"subject": ["p1", "p1"]})
    actual = ca.load_subject_timeseries(extractor, events, "p1")
    np.testing.assert_array_equal(actual, [[1, 10], [2, 20], [3, 30], [4, 40]])

    runs[1].ch_names = ["B", "C"]
    assert ca.load_subject_timeseries(extractor, events, "p1") is None


def test_sensor_cohort_aligns_cached_channels_or_withholds_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = [f"EEG{idx:03d}" for idx in range(48)]
    data = np.arange(48)[:, None] * np.array([[1, 4, 2, 3]]) + np.eye(48, 4)
    order = np.roll(np.arange(len(names)), 1)
    runs = {
        "p1": types.SimpleNamespace(
            data=data, ch_names=names, ch_types=["eeg"] * len(names)
        ),
        "p2": types.SimpleNamespace(
            data=data[order],
            ch_names=[names[i] for i in order],
            ch_types=["eeg"] * len(names),
        ),
        "p3": types.SimpleNamespace(
            data=data, ch_names=names, ch_types=["eeg"] * (len(names) - 1) + ["mag"]
        ),
        "p4": types.SimpleNamespace(data=data),
    }
    events = pd.DataFrame({"subject": list(runs)})
    extractor = types.SimpleNamespace(
        _event_types_helper=types.SimpleNamespace(
            extract=lambda rows: rows["subject"].tolist()
        ),
        _get_data=lambda subjects: (runs[subject] for subject in subjects),
    )
    validation = StudyValidation.model_validate({"connectivity": {}})
    backend = Cached(folder=tmp_path)
    cold = ReportFigures(validation=validation, matrices_backend=backend)
    monkeypatch.setattr(ReportFigures, "_matrix_ctx", lambda self: (extractor, events))
    for subject in ("p1", "p2", "p3"):
        assert subject in cold.load_connectivity_matrices([subject])
    assert cold.load_connectivity_matrices(["p4"]) == {}

    def unavailable(self):
        pytest.fail(
            "Warm matrices should retain channel identity without reopening recordings"
        )

    monkeypatch.setattr(ReportFigures, "_matrix_ctx", unavailable)
    warm = ReportFigures(validation=validation, matrices_backend=backend)
    aligned = warm.load_connectivity_matrices(["p2", "p1"])
    assert set(aligned) == {"p1", "p2"}
    for matrix in aligned.values():
        np.testing.assert_allclose(matrix, np.cov(data))
    assert warm.load_connectivity_matrices(["p1", "p4"]) == {}
    assert "could not be verified" in (warm.connectivity_unavailable_reason or "")

    cohort = events[events["subject"] != "p4"]
    monkeypatch.setattr(ReportFigures, "_events", lambda self: cohort)
    monkeypatch.setattr(ReportFigures, "_all_scored_participants", lambda self: [])
    sections: dict[str, str] = {}
    _run_connectivity_section(
        validation,
        cohort,
        lambda title, group, body: sections.update({title: body}),
        tmp_path,
        warm,
        False,
        None,
        [],
    )
    assert list(sections) == ["Connectivity unavailable"]
    assert "different channel names or types" in sections["Connectivity unavailable"]
    assert warm._connectivity_section() == {}
    assert warm._connectivity_result() == {"n_subjects": 0, "predicted": False}


def test_compute_connectivity_matrix() -> None:
    ts = np.random.default_rng(0).standard_normal((200, 6))
    m = ca.compute_connectivity_matrix(ts, kind="correlation")
    assert m.shape == (6, 6)
    np.testing.assert_allclose(m, m.T, atol=1e-12, err_msg="symmetric")
    np.testing.assert_allclose(np.diag(m), 1.0, atol=1e-9, err_msg="unit diagonal")
    assert m.min() >= -1.0 and m.max() <= 1.0, "clipped to [-1, 1]"
    ts = np.column_stack([np.linspace(0, 1, 50), np.ones(50)])
    m = ca.compute_connectivity_matrix(ts, kind="correlation")
    msg = "a zero-variance column correlates 0, not NaN"
    assert np.isfinite(m).all() and m[0, 1] == 0.0, msg
    ts = np.column_stack([np.arange(50.0) * 10.0, np.arange(50.0) * 10.0])
    m = ca.compute_connectivity_matrix(ts, kind="covariance")
    assert m.shape == (2, 2)
    assert m[0, 0] > 1.0, "covariance is not clipped"


def test_get_network_sort_order_groups_by_network_lh_first() -> None:
    labels = np.array([1, 2, 0, 1, 2, 0])
    names = {0: "Unassigned", 1: "Visual", 2: "Default"}
    sort_idx, tick_info = ca.get_network_sort_order(labels, names)

    sorted_labels = labels[sort_idx]
    msg = "networks grouped and value-sorted, the background (0) last"
    assert sorted_labels.tolist() == [1, 1, 2, 2, 0, 0], msg
    net1_positions = [i for i, s in zip(sort_idx, sorted_labels) if s == 1]
    assert net1_positions == [0, 3], "LH (indices 0..2) before RH (3..5)"
    assert tick_info[0] == (0, "Visual"), "a tick names each block start"
    assert "Default" in [name for _, name in tick_info]


def test_get_fmri_spatial_sort_order_identity_with_hemi_ticks() -> None:
    sort_idx, tick_info = ca.get_fmri_spatial_sort_order(10)
    np.testing.assert_array_equal(sort_idx, np.arange(10))
    assert tick_info == [(0, "LH"), (5, "RH")]


def test_within_between_network_summary() -> None:
    labels = np.array([1, 1, 2, 2])
    matrix = np.array(  # strong within networks (0.9), weak between (0.1)
        [
            [1.0, 0.9, 0.1, 0.1],
            [0.9, 1.0, 0.1, 0.1],
            [0.1, 0.1, 1.0, 0.9],
            [0.1, 0.1, 0.9, 1.0],
        ]
    )
    summary = ca.within_between_network_summary(matrix, labels)
    assert summary is not None
    assert summary["within"] == pytest.approx(0.9)
    assert summary["between"] == pytest.approx(0.1)
    assert summary["difference"] == pytest.approx(0.8), "block structure: positive"
    assert summary["n_networks"] == 2
    msg = "a shape mismatch"
    assert ca.within_between_network_summary(np.zeros((3, 3)), labels[:2]) is None, msg
    msg = "all unassigned, or a single network"
    for single in ([0, 0, 0], [1, 1, 1]):
        summary = ca.within_between_network_summary(np.ones((3, 3)), np.array(single))
        assert summary is None, msg


def test_resolve_sort_order_falls_back_to_hemisphere_order() -> None:
    projection = {
        "name": "AtlasProjector",
        "atlas": "schaefer_2018",
        "atlas_kwargs": {"n_rois": 400},
    }
    for conn_cfg, kwargs in (
        (types.SimpleNamespace(), {}),  # no .atlas: the lookup raises
        # n_dim 8 != 400 ROIs: no Schaefer download, and yeo cannot match either
        (
            types.SimpleNamespace(atlas="yeo_2011", n_networks=7),
            {"projection": projection},
        ),
    ):
        sort_idx, tick_info, net_labels = ca.resolve_sort_order(
            conn_cfg, mesh=None, n_dim=8, **kwargs
        )
        np.testing.assert_array_equal(sort_idx, np.arange(8))
        assert tick_info == [(0, "LH"), (4, "RH")], "plain hemisphere order"
        assert net_labels is None


def _blocky_matrices(
    n_per_class: int = 6, n_dim: int = 8, seed: int = 0
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Two-class connectivity matrices with a class-dependent block offset."""
    rng = np.random.default_rng(seed)
    matrices: dict[str, np.ndarray] = {}
    targets: dict[str, str] = {}
    for cls_idx, cls in enumerate(("A", "B")):
        for i in range(n_per_class):
            base = rng.standard_normal((n_dim, n_dim)) * 0.05
            m = (base + base.T) / 2.0
            # Class-specific structure in the first block.
            m[:2, :2] += 0.6 if cls_idx == 0 else -0.6
            sid = f"{cls}{i}"
            matrices[sid] = m
            targets[sid] = cls
    return matrices, targets


def test_collapse_matrix_by_network_averages_blocks() -> None:
    matrix = np.array(
        [
            [1.0, 1.0, 2.0, 2.0],
            [1.0, 1.0, 2.0, 2.0],
            [3.0, 3.0, 4.0, 4.0],
            [3.0, 3.0, 4.0, 4.0],
        ]
    )
    out = ca.collapse_matrix_by_network(matrix, [(0, "A"), (2, "B")])
    assert out is not None
    collapsed, tick = out
    np.testing.assert_array_equal(collapsed, np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert tick == [(0, "A"), (1, "B")]
    assert ca.collapse_matrix_by_network(np.ones((3, 3)), [(0, "A")]) is None, (
        "fewer than two networks cannot be collapsed"
    )


def test_schaefer_rois_from_projection_recognises_atlas_projector() -> None:
    schaefer = {
        "name": "AtlasProjector",
        "atlas": "schaefer_2018",
        "atlas_kwargs": {"n_rois": 400},
    }
    assert ca._schaefer_rois_from_projection(schaefer) == 400
    assert ca._schaefer_rois_from_projection({"name": "SurfaceProjector"}) is None
    assert (
        ca._schaefer_rois_from_projection({"name": "AtlasProjector", "atlas": "yeo_2011"})
        is None
    )
    assert ca._schaefer_rois_from_projection(None) is None


def test_get_schaefer_parcel_vertex_map_projects_lh_then_rh(monkeypatch) -> None:
    ca.get_schaefer_parcel_vertex_map.cache_clear()

    class _Surf:
        parts = {"left": "LEFT_MESH", "right": "RIGHT_MESH"}

    monkeypatch.setattr(
        "nilearn.datasets.fetch_atlas_schaefer_2018",
        lambda **kw: {"maps": "ATLAS_IMG", "labels": []},
    )
    monkeypatch.setattr("nilearn.datasets.load_fsaverage", lambda mesh: {"pial": _Surf()})

    def _fake_vol_to_surf(atlas_img, surf_mesh):
        assert atlas_img == "ATLAS_IMG"
        # distinct per-hemisphere indices: the order is observable
        return np.array([0, 1]) if surf_mesh == "LEFT_MESH" else np.array([2, 1000])

    monkeypatch.setattr(ca, "_vol_to_surf_nearest", _fake_vol_to_surf)

    out = ca.get_schaefer_parcel_vertex_map("fsaverageTEST", n_rois=1000)
    msg = "projected on each hemisphere's pial surface, LH before RH as in fsaverage"
    np.testing.assert_array_equal(out, [0, 1, 2, 1000], err_msg=msg)
    assert out.dtype == int
    ca.get_schaefer_parcel_vertex_map.cache_clear()


@pytest.mark.parametrize("yeo_networks", [7, 17])
def test_parcel_vertex_map_reuses_atlas_labels(monkeypatch, yeo_networks) -> None:
    labels = np.array([0, 1, 2, 0])

    expected = yeo_networks

    def provider(*, mesh, n_rois, yeo_networks):
        assert mesh == "fsaverage5" and n_rois == 100
        assert yeo_networks == expected
        return labels, {}

    monkeypatch.setattr(ca, "get_schaefer_network_labels", provider)
    ca.get_schaefer_parcel_vertex_map.cache_clear()
    assert ca.get_schaefer_parcel_vertex_map("fsaverage5", 100, yeo_networks) is labels
    ca.get_schaefer_parcel_vertex_map.cache_clear()


def test_get_schaefer_parcel_network_labels_strips_background(monkeypatch) -> None:
    fake = {
        "labels": [
            b"Background",
            b"7Networks_LH_Vis_1",
            b"7Networks_LH_SomMot_1",
            b"7Networks_RH_Vis_1",
            b"7Networks_RH_SomMot_1",
        ]
    }
    monkeypatch.setattr("nilearn.datasets.fetch_atlas_schaefer_2018", lambda **kw: fake)

    labels, names = ca.get_schaefer_parcel_network_labels(n_rois=4, yeo_networks=7)
    msg = "newer nilearn prepends a Background label: dropped, 1:1 with the matrix"
    assert labels.shape == (4,), msg
    assert labels.tolist() == [1, 2, 1, 2], "Vis, SomMot, Vis, SomMot"
    assert set(names.values()) == {"Unassigned", "Vis", "SomMot"}, msg
    sort_idx, _ = ca.get_network_sort_order(labels, names)
    msg = "a 401-label list made the sort order overrun a 400x400 matrix"
    assert int(sort_idx.max()) < 4, msg


def test_predict_from_connectivity_categorical() -> None:
    matrices = {"s0": np.eye(4), "s1": np.eye(4)}
    targets = {"s0": "A", "s1": "B"}
    msg = "too few participants"
    assert ca.predict_from_connectivity(matrices, targets, "categorical") == {}, msg
    matrices, targets = _blocky_matrices(n_per_class=3)
    out = ca.predict_from_connectivity(matrices, targets, "categorical")
    assert np.isfinite(out["score"]), "3/class must not collapse the CV score to nan"
    assert out["confusion_matrix"].shape == (2, 2)
    matrices, targets = _blocky_matrices()
    out = ca.predict_from_connectivity(matrices, targets, "categorical")
    assert set(out["class_names"]) == {"A", "B"}
    assert out["scoring"] == "balanced_accuracy"
    assert 0.0 <= out["score"] <= 1.0
    assert out["confusion_matrix"].shape == (2, 2)
    assert len(out["per_class_accuracy"]) == 2
    msg = "feature importance is reshaped to the (n_dim, n_dim) matrix"
    assert out["feature_importance"].shape == (8, 8), msg
    assert out["pca"]["mode"] == "categorical"
    assert out["pca"]["coords"].shape[0] == len(out["subjects"])


def test_predict_from_connectivity_continuous_reports_r2_and_scatter() -> None:
    rng = np.random.default_rng(1)
    n = 15  # >= 2 samples per fold of 5: R^2 is defined per fold
    matrices: dict[str, np.ndarray] = {}
    targets: dict[str, float] = {}
    for i in range(n):
        base = rng.standard_normal((5, 5)) * 0.05
        m = (base + base.T) / 2.0
        m[0, 1] = m[1, 0] = 0.1 * i  # correlated with the target
        matrices[f"s{i}"] = m
        targets[f"s{i}"] = float(i)
    out = ca.predict_from_connectivity(matrices, targets, "continuous")
    assert out["scoring"] == "r2"
    assert "score" in out and np.isfinite(out["score"])
    avp = out["actual_vs_predicted"]
    assert avp["actual"] == [float(i) for i in range(n)]
    observed, predicted = np.array(avp["actual"]), np.array(avp["predicted"])
    fold_r2 = [r2_score(observed[t], predicted[t]) for _, t in KFold(5).split(observed)]
    assert out["score"] == pytest.approx(np.mean(fold_r2))
    assert len(avp["predicted"]) == n
    assert out["pca"]["mode"] == "continuous"


def test_connectivity_withholds_scores_for_unsupported_folds() -> None:
    matrices, targets = _blocky_matrices(n_per_class=5, n_dim=3)
    participants = list(matrices)
    continuous = dict(zip(participants, range(10)))
    cases = (
        ("continuous", dict(zip(participants[:9], range(9))), "Fold R²"),
        ("continuous", continuous | {participants[0]: 1}, "Fold R²"),
        ("categorical", targets | {participants[0]: "singleton"}, "per class"),
    )
    figures = ReportFigures(validation=StudyValidation())
    for target_type, values, reason in cases:
        out = ca.predict_from_connectivity(matrices, values, target_type)
        figures._memo["conn_pred"] = out
        assert figures._connectivity_result()["predicted"] is False
        assert reason in out["score_unavailable_reason"]
        assert (
            not {"score", "score_std", "actual_vs_predicted", "confusion_matrix"}
            & out.keys()
        )
        assert out["pca"]["mode"] == target_type
        assert out["feature_importance"].shape == (3, 3)
    figures._memo["conn_pred"] = {"score": 0.0}
    assert figures._connectivity_result()["predicted"] is True


def test_cabnp_names_are_twelve_networks_plus_unassigned() -> None:
    assert ca._CABNP_NAMES[0] == "Unassigned"
    assert len(ca._CABNP_NAMES) == 13, "12 networks and unassigned"
    assert set(ca._CABNP_NAMES) == set(range(13))
    msg = "the two networks of the fsaverage3 correctness check"
    assert ca._CABNP_NAMES[6] == "Language", msg
    assert ca._CABNP_NAMES[8] == "Auditory", msg


def test_get_cabnp_network_labels_caches_the_requested_mesh(tmp_path, monkeypatch):
    from neuralreport import _cabnp

    calls = []
    expected = np.arange(_FSAVERAGE3_N_VERTICES) % 13

    def generate(mesh):
        calls.append(mesh)
        return expected.copy()

    monkeypatch.setattr(_cabnp, "_cache_dir", lambda: tmp_path / "atlases")
    monkeypatch.setattr(_cabnp, "_generate_labels", generate)
    with pytest.raises(FileNotFoundError, match="not available for mesh"):
        ca.get_cabnp_network_labels("../not-a-mesh")
    assert calls == []

    labels, names = ca.get_cabnp_network_labels("fsaverage3")
    assert names is ca._CABNP_NAMES
    np.testing.assert_array_equal(labels, expected)
    labels[:] = 0
    np.testing.assert_array_equal(ca.get_cabnp_network_labels("fsaverage3")[0], expected)
    assert calls == ["fsaverage3"]


def test_cabnp_download_verifies_inputs_before_caching(tmp_path, monkeypatch):
    import hashlib
    import io

    from neuralreport import _cabnp

    url = _cabnp._INPUTS["atlas.dlabel.nii"][0]
    payload = b"synthetic atlas"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(_cabnp, "_INPUTS", {"atlas.dlabel.nii": (url, digest)})
    monkeypatch.setattr(_cabnp, "urlopen", lambda *a, **k: io.BytesIO(b"changed"))
    with pytest.raises(ValueError, match="failed SHA-256 verification"):
        _cabnp._download_inputs(tmp_path)
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(_cabnp, "urlopen", lambda *a, **k: io.BytesIO(payload))
    _cabnp._download_inputs(tmp_path)
    assert (tmp_path / "atlas.dlabel.nii").read_bytes() == payload


def test_fmri_meta_network_atlas_defaults_to_none() -> None:
    msg = "the network-breakdown figure is opt-in"
    assert FmriMetaConfig().network_atlas is None, msg


def test_network_atlas_spec_falls_back_to_yeo17_when_cabnp_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def _cabnp_unavailable(mesh: str = "fsaverage4"):
        raise FileNotFoundError(f"CAB-NP labels are unavailable for {mesh}")

    def _fake_yeo(mesh: str = "fsaverage4", n_networks: int = 17):
        labels = np.arange(10) % 18  # ids 0..9, all < 18
        names = {i: f"net{i}" for i in range(18)}
        return labels, names

    monkeypatch.setattr(ca, "get_cabnp_network_labels", _cabnp_unavailable)
    monkeypatch.setattr(ca, "get_yeo_network_labels", _fake_yeo)

    with caplog.at_level(logging.WARNING, logger="neuralreport.plots.networks"):
        labels, names, ids, colors = nx._network_atlas_spec("cabnp", "fsaverage4")

    msg = "a missing mesh falls back to Yeo-17 (CAB-NP: ids 1..12), keeping the panel"
    assert ids == list(range(1, 18)), msg
    assert len(colors) == 17
    assert isinstance(labels, np.ndarray)
    assert "falling back to Yeo-17" in caplog.text

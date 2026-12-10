# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_svg import FigureCanvasSVG
from matplotlib.figure import Figure

from neuralbench.plots import _constants, benchmark, category_summary, normalized_summary

FM1, FM2 = _constants.FM_DISPLAY[:2]  # real names, so task_max has modeled columns


@pytest.fixture(autouse=True)
def _few_bootstrap_replicates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(category_summary, "_N_BOOT", 50)


_TASK_METRIC = {
    # Audition & language
    "music": "test/bal_acc",
    "word": "test/full_retrieval/inv_norm_rank_median_subject-agg",
    "motor_imagery": "test/bal_acc",  # Motor
    "artifact": "test/bal_acc",  # Signal
    "not_a_task": "test/bal_acc",  # in no category
}
# (Dummy, FM1, FM2) per task; FM1 beats FM2 everywhere
_BASE = {
    "music": (50.0, 75.0, 62.5),
    "word": (0.5, 0.75, 0.6),
    "motor_imagery": (25.0, 75.0, 50.0),
    "artifact": (50.0, 75.0, 62.5),
}


def _row(model: str, task: str, value: float, seed: int = 0, **extra) -> dict:
    return {
        "model_name": model,
        "task_name": task,
        "metric_name": _TASK_METRIC[task],
        "metric_value": value,
        "seed": seed,
        **extra,
    }


def _base(drop: tuple[tuple[str, str], ...] = ()) -> pd.DataFrame:
    return pd.DataFrame(
        _row(model, task, value)
        for task, values in _BASE.items()
        for model, value in zip(("Dummy", FM1, FM2), values, strict=True)
        if (model, task) not in drop
    )


@pytest.mark.parametrize(
    ("ceiling", "model", "task", "expected"),
    [
        ("perfect", FM1, "music", 0.5),
        ("perfect", FM1, "word", 0.5),
        ("perfect", FM1, "motor_imagery", 50 / 75),
        ("task_max", FM1, "music", 1.0),
        ("task_max", FM2, "music", 0.5),
    ],
)
def test_normalized_score(ceiling, model, task, expected):
    long = normalized_summary.compute_normalized_long(_base(), ceiling=ceiling)
    norm = long.set_index(["model_name", "task_name"]).norm_score
    assert norm[(model, task)] == pytest.approx(expected)


def test_task_max_ceiling_counts_strategy_suffixed_models():
    df = pd.DataFrame(
        [
            _row("Dummy", "music", 50.0),
            _row(f"{FM1} (LP mean)", "music", 60.0),
            _row(f"{FM1} (AP-FT)", "music", 90.0),
        ]
    )
    norm = normalized_summary.compute_normalized_long(df, ceiling="task_max").set_index(
        "model_name"
    )
    assert norm.norm_score.to_dict() == pytest.approx(
        {"Dummy": 0.0, f"{FM1} (LP mean)": 0.25, f"{FM1} (AP-FT)": 1.0}
    )


def test_scores_below_dummy_are_clipped_on_request():
    df = pd.DataFrame([_row("Dummy", "music", 50.0), _row(FM1, "music", 40.0)])
    for clip, expected in ((False, -0.2), (True, 0.0)):
        norm = normalized_summary.compute_normalized_long(df, clip=clip).set_index(
            "model_name"
        )
        assert norm.norm_score[FM1] == pytest.approx(expected)


_SEEDS = range(3)


@pytest.mark.parametrize(
    ("rows", "category", "expected"),
    [
        pytest.param(
            [
                _row("Dummy", "music", 50.0),
                _row(FM1, "music", 100.0),
                _row("Dummy", "word", 0.5),
                _row(FM1, "word", 0.9),
                _row(FM1, "word", 0.5),
            ],
            "Audition & language",
            0.7,  # row-weighted: 0.6
            id="tasks-weigh-not-rows",
        ),
        pytest.param(
            [
                _row("Dummy", t, v, s)
                for t, v in (("music", 50.0), ("word", 0.5))
                for s in _SEEDS
            ]
            + [_row(FM1, "music", 100.0, s) for s in _SEEDS]
            + [_row(FM1, "word", 0.5)],
            "Audition & language",
            0.5,  # seed-weighted: 0.75
            id="tasks-weigh-not-seeds",
        ),
        pytest.param(
            [_row("Dummy", "music", 50.0, s) for s in (0, 1)]
            + [_row(FM1, "music", v, s) for s, v in enumerate((40.0, 60.0))],
            "Audition & language",
            0.0,  # clipping each seed: 0.1
            id="clip-after-seed-mean",
        ),
        pytest.param(
            [
                _row(model, "motor_imagery", value, dataset_name=dataset)
                for dataset, values in (("Binary", (50.0, 75.0)), ("Four", (25.0, 25.0)))
                for model, value in zip(("Dummy", FM1), values, strict=True)
            ],
            "Motor",
            0.25,  # floor shared across datasets: 0.2
            id="floor-per-dataset",
        ),
    ],
)
def test_category_score(rows, category, expected):
    summary = category_summary.compute_category_scores(pd.DataFrame(rows))
    assert summary.loc[(FM1, category), "mean"] == pytest.approx(expected)


def test_datasets_weigh_the_same_whatever_their_seed_count():
    # dataset A has two seeds, B one; Dummy's A seeds straddle its own floor
    df = pd.DataFrame(
        [
            _row(model, "motor_imagery", value, seed, dataset_name=dataset)
            for model, dataset, seed, value in (
                ("Dummy", "A", 0, 40.0),
                ("Dummy", "A", 1, 60.0),
                ("Dummy", "B", 0, 50.0),
                (FM1, "A", 0, 50.0),
                (FM1, "A", 1, 50.0),
                (FM1, "B", 0, 100.0),
            )
        ]
    )
    motor = category_summary.compute_category_scores(df).xs("Motor", level="category")
    assert motor.loc[FM1, "mean"] == pytest.approx(0.5)  # seed-weighted: 0.25
    assert motor.loc["Dummy", "mean"] == pytest.approx(0.0)  # seed-weighted: 0.05


def test_global_averages_the_included_categories():
    summary = category_summary.compute_category_scores(_base())
    fm1 = summary.xs(FM1, level="model_name")["mean"]
    included = ["Audition & language", "Motor"]  # not Signal
    assert fm1[category_summary.GLOBAL_LABEL] == pytest.approx(fm1[included].mean())
    only_signal = pd.DataFrame(
        [_row("Dummy", "artifact", 50.0), _row(FM1, "artifact", 75.0)]
    )
    categories = category_summary.compute_category_scores(
        only_signal
    ).index.get_level_values("category")
    assert set(categories) == {"Signal"}


def test_fixed_bounds_score_other_results_on_the_reference_scale():
    clean = pd.DataFrame(
        [
            _row("Dummy", "motor_imagery", 50.0, dataset_name="Binary"),
            _row(FM1, "motor_imagery", 90.0, dataset_name="Binary"),
        ]
    )
    bounds = normalized_summary.compute_item_bounds(clean, ceiling="task_max")
    assert bounds == {"motor_imagery|Binary": (50.0, 90.0)}
    noisy = pd.DataFrame([_row(FM1, "motor_imagery", 70.0, dataset_name="Binary")])
    summary = category_summary.compute_category_scores(noisy, bounds=bounds)
    assert summary.loc[(FM1, "Motor"), "mean"] == pytest.approx(0.5)


def test_partial_coverage_is_counted_per_model():
    dropped = _base(drop=((FM2, "word"),))
    nan = _base()
    nan.loc[(nan.model_name == FM2) & (nan.task_name == "word"), "metric_value"] = np.nan
    expected = {
        (FM1, "Audition & language"): [2, 2],
        (FM2, "Audition & language"): [1, 2],
        (FM1, category_summary.GLOBAL_LABEL): [3, 3],
        (FM2, category_summary.GLOBAL_LABEL): [2, 3],
    }
    for df in (dropped, nan):
        counts = category_summary.compute_category_scores(df)[
            ["n_tasks", "n_tasks_total"]
        ]
        got = counts.reindex(list(expected)).to_numpy().tolist()
        assert got == list(expected.values())


def test_tasks_without_a_category_are_reported():
    extra = [_row("Dummy", "not_a_task", 50.0), _row(FM1, "not_a_task", 75.0)]
    df = pd.concat([_base(), pd.DataFrame(extra)], ignore_index=True)
    with pytest.warns(UserWarning, match="not_a_task"):
        summary = category_summary.compute_category_scores(df)
    assert summary.loc[(FM1, category_summary.GLOBAL_LABEL), "n_tasks"] == 3


def test_bootstrap_ranks_match_the_point_scores():
    df = _base(drop=((FM2, "word"),))
    table = category_summary.bootstrap_ranks(df)
    summary = category_summary.compute_category_scores(df)
    assert "Dummy" not in table.index.get_level_values("model_name")
    np.testing.assert_allclose(table["score"], summary.loc[table.index, "mean"])
    assert (table["rank_lo"] <= table["rank"]).all()
    assert (table["rank"] <= table["rank_hi"]).all()
    assert (table["score_lo"] <= table["score_hi"]).all()
    # FM1 beats FM2 on every task, so no task set can flip them
    for col in (category_summary.GLOBAL_LABEL, "Audition & language", "Motor"):
        first = table.loc[(FM1, col), ["rank", "rank_hi", "p_first"]]
        assert first.tolist() == [1, 1, 1.0]
    glob = table.xs(category_summary.GLOBAL_LABEL, level="category")
    assert glob.loc[FM1, "score_lo"] > glob.loc[FM2, "score_hi"]


def test_no_podium_where_most_cells_are_partial():
    df = _base(drop=((FM1, "word"), (FM2, "word")))
    board = category_summary._display_leaderboard(
        category_summary.compute_category_scores(df)
    )
    assert (board.podium["Audition & language"] == 0).all()  # every cell partial
    assert board.podium.loc[FM1, "Motor"] == 1


def test_category_steps_run_in_the_benchmark_pipeline(tmp_path: Path):
    df = _base(drop=((FM2, "word"),))
    steps = benchmark._core_full_steps(df, df, tmp_path, tmp_path)
    for label, step in steps.items():
        if "category" in label:
            step()
    written = {p.name for p in tmp_path.iterdir()}
    for stem in ("category_dotplot", "category_rank_intervals"):
        assert f"{stem}_perfect.png" in written
    assert {
        "category_rank_intervals_perfect.csv",
        "category_scores_perfect.csv",
    } <= written
    saved = pd.read_csv(tmp_path / "category_scores_perfect.csv", index_col=[0, 1])
    assert list(
        saved.loc[(FM2, "Audition & language"), ["n_tasks", "n_tasks_total"]]
    ) == [
        1,
        2,
    ]
    md, tex, html = (
        (tmp_path / f"category_leaderboard_perfect.{ext}").read_text("utf8")
        for ext in ("md", "tex", "html")
    )
    fm1_row = next(line for line in md.splitlines() if line.startswith(f"| {FM1} "))
    fm2_row = next(line for line in md.splitlines() if line.startswith(f"| {FM2} "))
    assert "**" in fm1_row and "†" in fm2_row and "| Dummy |" not in md
    assert md.startswith("| Model | NeuralBench score |")  # not the CSVs' "Global"
    assert "\\textbf{" in tex and "\\underline{" in tex and "$^\\dagger$" in tex
    assert "<b>" in html and "†" in html


def test_html_leaderboard_escapes_model_names(tmp_path: Path):
    name = "<i>x</i>"
    df = pd.DataFrame([_row("Dummy", "music", 50.0), _row(name, "music", 75.0)])
    category_summary.save_category_leaderboard(df, tmp_path)
    html = (tmp_path / "category_leaderboard_perfect.html").read_text("utf8")
    assert "&lt;i&gt;x&lt;/i&gt;" in html and name not in html
    assert "<b>" in html  # the generated cell markup is kept


def test_rank_reference_follows_tied_global_ranks(tmp_path):
    df = pd.DataFrame(
        [_row(m, "music", v) for m, v in (("Dummy", 50.0), (FM1, 75.0), (FM2, 75.0))]
    )
    fig = category_summary.plot_rank_intervals(df, tmp_path)
    reference = [
        line
        for line in fig.axes[0].lines
        if line.get_color() == category_summary._DIAGONAL
    ]
    assert reference and list(reference[0].get_xdata()) == [1.0, 1.0]


def _degenerate(case: str) -> pd.DataFrame:
    rows = _base()
    return {
        "empty": rows.iloc[:0],
        "no_dummy": rows[rows.model_name != "Dummy"],
        "dummy_only": rows[rows.model_name == "Dummy"],
        "dummy_only_category": pd.concat(
            [
                rows[rows.task_name == "music"],
                pd.DataFrame([_row("Dummy", "motor_imagery", 25.0)]),
            ],
            ignore_index=True,
        ),
        "single_row": rows[rows.model_name.isin(["Dummy", FM1])],
        "all_nan_model": rows.assign(
            metric_value=rows.metric_value.where(rows.model_name != FM2)
        ),
        "misc_only": rows[rows.task_name == "artifact"],
    }[case]


@pytest.mark.parametrize(
    "case",
    [
        "empty",
        "no_dummy",
        "dummy_only",
        "dummy_only_category",
        "single_row",
        "all_nan_model",
        "misc_only",
    ],
)
def test_entry_points_survive_degenerate_inputs(case, tmp_path: Path):
    df = _degenerate(case)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        category_summary.compute_category_scores(df)
        category_summary.save_category_leaderboard(df, tmp_path)
        category_summary.bootstrap_ranks(df)
        category_summary.plot_category_dotplot(df, tmp_path)
        category_summary.plot_rank_intervals(df, tmp_path)


def test_latex_escape():
    assert category_summary._latex_escape("a_b & 50%") == "a\\_b \\& 50\\%"


def test_tidy_results_csv_carries_the_scoring_columns(tmp_path: Path):
    category_summary.make_tidy_results_csv(_base(), tmp_path)
    out = pd.read_csv(tmp_path / "core_results_long.csv")
    assert {"category", "model_group", "higher_is_better", "perfect_score"} <= set(out)
    assert set(out.loc[out.task_name == "music", "category"]) == {"Audition & language"}


def test_panel_titles_wrap_at_spaces():
    assert category_summary._panel_title("Motor") == "Motor"
    assert category_summary._panel_title("Executive function") == "Executive\nfunction"
    assert category_summary._panel_title("Audition & language") == "Audition &\nlanguage"


@pytest.mark.parametrize("canvas", [FigureCanvasAgg, FigureCanvasSVG])
def test_category_titles_do_not_overlap(canvas):
    fig = Figure(figsize=(7.0, 3.0))
    canvas(fig)  # the SVG canvas has no get_renderer()
    names = [category_summary.GLOBAL_LABEL, *_constants.CATEGORY_ORDER]
    axes = category_summary._panel_axes(fig, names, global_ratio=2.4)
    for ax, name in zip(axes, names):
        ax.set_title(category_summary._panel_title(name), fontsize=7)
    fig.subplots_adjust(left=0.15, right=0.99)
    category_summary._fit_panel_titles(axes[1:])
    boxes = [ax.title.get_window_extent() for ax in axes[1:]]
    assert len({ax.title.get_fontsize() for ax in axes[1:]}) == 1
    assert all(a.x1 <= b.x0 for a, b in zip(boxes, boxes[1:]))

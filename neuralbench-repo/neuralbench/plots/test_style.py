# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from neuralbench.plots import _style  # noqa: E402


@pytest.mark.parametrize(
    "models, dataset, expected",
    [
        (
            ["BIOT", "BIOT (LoRA r8)"],
            "Harati2015Tuev",
            ["///", "///"],
        ),
        (
            ["REVE", "REVE (EEG positions)", "REVE (EEG positions) (LoRA r8)"],
            "Lopez2017Tuab",
            ["///", "", ""],
        ),
    ],
)
def test_bars_hatch_dataset_exposure_including_training_only_splits(
    models: list[str], dataset: str, expected: list[str]
) -> None:
    agg = pd.DataFrame({"mean": 60.0, "sem": 0.0}, index=models)
    spec = _style.SubplotSpec("Clinical event", agg, dataset, "test/bal_acc")
    fig, ax = plt.subplots()
    colors = dict.fromkeys(models, "#888888")
    _style.render_bars_on_axis(ax, spec, models, colors, _style.BarStyle())
    assert [bar.get_hatch() for bar in ax.patches] == expected
    plt.close(fig)


def test_broken_axis_keeps_its_break_below_one_without_tick_labels() -> None:
    # Retrieval AUC: bars in [0.5, 0.65]; the letter style hides tick labels.
    models = ["a", "b", "c"]
    agg = pd.DataFrame({"mean": [0.5, 0.6, 0.65], "sem": [0.0, 0.0, 0.0]}, index=models)
    spec = _style.SubplotSpec(
        "Study", agg, "Study", "test/full_retrieval/inv_norm_rank_mean"
    )
    fig, ax = plt.subplots()
    colors = dict.fromkeys(models, "#000000")
    _style.render_bars_on_broken_axis(
        fig, ax, spec, models, colors, _style.BarStyle(compact=True)
    )
    ax_top = fig.axes[1]
    assert ax_top.get_ylim()[0] > 0.3
    labels = {t.get_text() for t in ax_top.texts}
    assert "0.4" in labels and "0" not in labels
    plt.close(fig)

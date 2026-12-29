# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Metric configs of the task YAMLs, by what a score is computed over: windows
(classification, regression), frames of a dense target, recordings (each scored on
its own, or pooled into one prediction) and retrieval sets."""

import typing as tp


def get_classification_metric_configs(
    n_classes_or_labels: int,
    task: tp.Literal["multiclass", "multilabel"] = "multiclass",
) -> list[dict[str, tp.Any]]:
    size = {"num_classes" if task == "multiclass" else "num_labels": n_classes_or_labels}
    metrics: list[tuple[str, str, dict[str, tp.Any]]] = [
        ("acc", "Accuracy", {"task": task, **size}),
        ("f1_score_micro", "F1Score", {"task": task, "average": "micro", **size}),
        ("f1_score_macro", "F1Score", {"task": task, "average": "macro", **size}),
    ]
    if task == "multiclass":
        metrics += [
            ("bal_acc", "Accuracy", {"task": task, **size, "average": "macro"}),
            ("auroc", "AUROC", {"task": task, **size}),
            ("auprc", "AveragePrecision", {"task": task, **size, "average": "macro"}),
        ]
    else:
        metrics += [
            ("exact_match", "ExactMatch", {"task": task, **size}),
            ("hamming", "HammingDistance", {"task": task, **size}),
        ]
    metrics.append(("confusion_matrix", "ConfusionMatrix", {"task": task, **size}))
    return [
        {"log_name": log_name, "name": name, "kwargs": kwargs}
        for log_name, name, kwargs in metrics
    ]


def get_regression_metric_configs(output_size: int) -> list[dict[str, tp.Any]]:
    outputs = {"num_outputs": output_size}
    return [
        {
            "log_name": "rmse",
            "name": "MeanSquaredError",
            "kwargs": {**outputs, "squared": False},
        },
        {"log_name": "mae", "name": "MeanAbsoluteError", "kwargs": dict(outputs)},
        {"log_name": "pearsonr", "name": "PearsonCorrCoef", "kwargs": dict(outputs)},
        {"log_name": "r2_score", "name": "R2Score", "kwargs": {}},
        {"log_name": "normalized_rmse", "name": "NormalizedRMSE", **outputs},
    ]


def get_sleep_onset_metric_configs() -> list[dict[str, tp.Any]]:
    """The regression metrics and the headline of the EEG 2026 sleep-onset task, the
    MAE within time-to-onset bins averaged over the bins (``bmae``)."""
    return get_regression_metric_configs(1) + [
        {
            "log_name": "bmae",
            "name": "BinnedMAE",
            "bin_boundaries": [0.0, 40.0, 90.0, 300.0, 600.0],
        },
    ]


def _per_group(
    log_name: str, metric_name: str, kwargs: dict[str, tp.Any], group_by: str
) -> dict[str, tp.Any]:
    """*metric_name* computed within each *group_by* group, averaged over the groups."""
    return {
        "log_name": log_name,
        "name": "PerGroupMetric",
        "metric_name": metric_name,
        "kwargs": kwargs,
        "reduction": "mean",
        "group_by": group_by,
    }


def get_per_group_classification_metric_configs(
    n_classes: int,
) -> list[dict[str, tp.Any]]:
    """Classification metrics whose ``bal_acc`` and ``auroc`` score each recording
    (``timeline_id``) on its own, averaged over the recordings.

    For splits that keep every group in train and test (e.g. each recording cut
    by time) while the class prevalence differs between groups: pooled over
    groups, recognizing the group beats chance without decoding anything, while
    per group a prediction constant within the group scores chance.  Every val
    and test group must hold every class: a group holding one class scores 1
    for a constant prediction of it (``Accuracy(average="macro")`` averages over
    the classes present or predicted), and 0 AUROC.  The pooled scores are kept
    as ``bal_acc_pooled`` and ``auroc_pooled``.
    """
    metrics = get_classification_metric_configs(n_classes)
    per_group = []
    for metric in metrics:
        if metric["log_name"] in ("bal_acc", "auroc"):
            per_group.append(
                _per_group(
                    metric["log_name"],
                    metric["name"],
                    dict(metric["kwargs"]),
                    "timeline_id",
                )
            )
            metric["log_name"] += "_pooled"
    return metrics + per_group


# no num_outputs (vector, unloggable) nor R2Score (misreads constant columns)
frame_regression_metrics: list[dict[str, tp.Any]] = [
    {"log_name": "mae", "name": "MeanAbsoluteError"},
    {"log_name": "rmse", "name": "MeanSquaredError", "kwargs": {"squared": False}},
    {
        "log_name": "pearsonr",
        "name": "OnlinePearsonCorr",
        "reduction": "mean",
        "dim": 0,
    },
]


def _frame_regression_metrics_per_group(group_by: str) -> list[dict[str, tp.Any]]:
    """``frame_regression_metrics`` with ``pearsonr`` computed within each ``group_by``
    group and averaged over groups, the pooled one logged as ``pearsonr_pooled``."""
    (pearsonr,) = [m for m in frame_regression_metrics if m["log_name"] == "pearsonr"]
    kwargs = {"dim": pearsonr["dim"], "reduction": pearsonr["reduction"]}
    return [
        *(m for m in frame_regression_metrics if m is not pearsonr),
        _per_group("pearsonr", pearsonr["name"], kwargs, group_by),
        {**pearsonr, "log_name": "pearsonr_pooled"},
    ]


frame_regression_metrics_per_recording = _frame_regression_metrics_per_group(
    "timeline_id"
)
# for timelines that are not recordings (e.g. one per epoch): data.group_ids' recording_id
frame_regression_metrics_per_recording_id = _frame_regression_metrics_per_group(
    "recording_id"
)


def _per_timeline(
    pool: str, metrics: list[dict[str, tp.Any]], names: tuple[str, ...]
) -> list[dict[str, tp.Any]]:
    """The *names* of *metrics*, on one prediction per timeline (recording), *pool*
    of its windows' predictions; logged as ``<split>/full/<name>``, see
    :class:`~neuraltrain.metrics.metrics.PooledMetric`."""
    return [
        {
            "log_name": "full",
            "name": "PooledMetric",
            "pool": pool,
            "group_by": "timeline_id",
            "metrics": {
                m["log_name"]: {"name": m["name"], "kwargs": m["kwargs"]}
                for m in metrics
                if m["log_name"] in names
            },
        }
    ]


def get_timeline_metric_configs(n_classes: int) -> list[dict[str, tp.Any]]:
    """Classification metrics on the majority vote of each recording's windows."""
    window = get_classification_metric_configs(n_classes)
    return _per_timeline("vote", window, ("acc", "bal_acc", "auroc"))


def get_timeline_regression_metric_configs(output_size: int) -> list[dict[str, tp.Any]]:
    """Regression metrics on the mean of each recording's window predictions."""
    window = get_regression_metric_configs(output_size)
    return _per_timeline("mean", window, ("pearsonr",))


retrieval_metrics = [
    # batch analogs of full_retrieval_metrics; *_mean is the val monitor
    {
        "log_name": "batch_inv_norm_rank_median",
        "name": "InverseNormalizedRank",
        "reduction": "median",
    },
    {
        "log_name": "batch_inv_norm_rank_mean",
        "name": "InverseNormalizedRank",
        "reduction": "mean",
    },
    {"log_name": "batch_top5_acc", "name": "TopkAcc", "topk": 5},
    {
        "log_name": "batch_pearson_corr",
        "name": "OnlinePearsonCorr",
        "reduction": "mean",
        "dim": 0,
    },
]


# against the retrieval set of the whole test split; headline: inv_norm_rank_mean
full_retrieval_metrics = [
    {
        "log_name": "full_retrieval",
        "name": "RetrievalSetMetric",
        "splits": ["test"],
        "aggregate_by": [None, "subject"],
        "metrics": {
            "inv_norm_rank_mean": {"name": "InverseNormalizedRank", "reduction": "mean"},
            "inv_norm_rank_median": {
                "name": "InverseNormalizedRank",
                "reduction": "median",
            },
            "top1_acc": {"name": "TopkAcc", "topk": 1},
            "top5_acc": {"name": "TopkAcc", "topk": 5},
        },
    }
]


# full_retrieval_metrics, also after averaging each stimulus's predictions over all
# its samples: the headline of word and sentence (plots._constants.DEVICE_TASK_METRICS),
# where per sample a frequent word or a long sentence counts many times
full_retrieval_metrics_per_item = [
    {**metric, "aggregate_by": [None, "instance", "subject"]}
    for metric in full_retrieval_metrics
]


# full_retrieval_metrics without averaging predictions per subject: for stimuli each
# subject meets once (each moment of a story, on speech), where it changes nothing
full_retrieval_metrics_per_window = [
    {**metric, "aggregate_by": [None]} for metric in full_retrieval_metrics
]

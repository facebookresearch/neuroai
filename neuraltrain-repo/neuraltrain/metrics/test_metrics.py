# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import numpy as np
import pydantic
import pytest
import torch
from sklearn.metrics import balanced_accuracy_score, root_mean_squared_error
from torchmetrics import PearsonCorrCoef
from torchmetrics.retrieval import RetrievalAUROC, RetrievalHitRate

from neuraltrain.metrics import BaseMetric

from . import metrics
from .base import (  # type: ignore[attr-defined]
    Accuracy,
    PerGroupMetric,
    PooledMetric,
    RetrievalSetMetric,
)


def _clip_importable() -> bool:
    """Whether ``openai-clip`` (and its ``pkg_resources`` dep) can be imported."""
    try:
        import clip  # noqa: F401
    except ImportError:
        return False
    return True


_requires_clip = pytest.mark.skipif(
    not _clip_importable(),
    reason="openai-clip not importable in this environment",
)


@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("reduction", [None, "mean", "sum"])
def test_pearson_corr(dim: int, reduction):
    shape = (10, 20)
    y_true = torch.rand(shape)
    y_pred = torch.rand(shape)

    metric = metrics.OnlinePearsonCorr(dim=dim, reduction=reduction)
    out = metric(y_pred, y_true)
    metric.reset()
    assert not metric._initialized
    out_same = metric(y_true, y_true)

    if reduction is None:
        assert len(out) == shape[1 - dim]
        assert all(out.abs() <= 1)
        assert torch.allclose(out_same, torch.tensor([1.0]))
    elif reduction == "mean":
        assert out.shape == torch.Size([])
        assert (out.abs() <= 1).all()
        assert torch.allclose(out_same, torch.tensor([1.0]))
    elif reduction == "sum":
        assert out.shape == torch.Size([])
        assert torch.allclose(out_same, torch.tensor([shape[1 - dim] * 1.0]))

    if reduction is None:
        ext_metric = PearsonCorrCoef(num_outputs=shape[1 - dim])
        ext_out = ext_metric(
            y_pred if dim == 0 else y_pred.T,
            y_true if dim == 0 else y_true.T,
        )
        assert torch.allclose(out, ext_out, atol=1e-6), "differs from torchmetrics"
    metric.reset()
    if reduction != "sum":  # a nansum
        assert torch.isnan(metric(y_pred, torch.ones(shape))).all(), "constant targets"
    metric.reset()
    for k in range(5):
        y_true = torch.rand(10 - k, 20)
        metric.update(2 * y_true + 3, y_true)
    if reduction == "mean":
        assert torch.allclose(metric.compute(), torch.tensor(1.0))


def test_pearson_corr_dim1_accumulation():
    metric_incremental = metrics.OnlinePearsonCorr(dim=1, reduction=None)
    with pytest.raises(ValueError, match="No samples"):
        metric_incremental.compute()
    torch.manual_seed(0)
    all_corrs = []
    for n in (8, 12, 5):
        y_true = torch.rand(n, 20)
        y_pred = y_true + 0.1 * torch.randn_like(y_true)
        metric_incremental.update(y_pred, y_true)
        all_corrs.append(metrics.OnlinePearsonCorr._batch_pearsonr(y_pred, y_true))
    expected = torch.cat(all_corrs)
    result = metric_incremental.compute()
    assert result.shape == expected.shape
    assert torch.allclose(result, expected), "differs from per-batch correlations"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("dim", [0, 1])
def test_pearson_corr_gpu(dim: int):
    device = torch.device("cuda:0")
    metric = metrics.OnlinePearsonCorr(dim=dim, reduction="mean").to(device)

    x = torch.randn(16, 20, device=device)
    metric.update(2 * x + 3, x)
    assert torch.allclose(metric.compute(), torch.tensor(1.0, device=device))

    metric.reset()
    x2 = torch.randn(16, 20, device=device)
    metric.update(2 * x2 + 3, x2)
    assert torch.allclose(metric.compute(), torch.tensor(1.0, device=device))


@pytest.mark.parametrize("num_outputs", [1, 3])
def test_normalized_rmse_matches_reference(num_outputs: int) -> None:
    torch.manual_seed(0)
    batches = [
        (torch.rand(b, num_outputs), torch.rand(b, num_outputs)) for b in (7, 5, 11)
    ]
    if num_outputs == 1:
        batches = [(p.squeeze(-1), t.squeeze(-1)) for p, t in batches]

    metric = metrics.NormalizedRMSE(num_outputs=num_outputs)
    for preds, target in batches:
        metric.update(preds, target)
    out = metric.compute()

    all_preds = torch.cat([p.reshape(-1, num_outputs) for p, _ in batches], dim=0).numpy()
    all_target = torch.cat(
        [t.reshape(-1, num_outputs) for _, t in batches], dim=0
    ).numpy()
    expected = np.array(
        [
            root_mean_squared_error(all_target[:, i], all_preds[:, i])
            / np.std(all_target[:, i])
            for i in range(num_outputs)
        ]
    )
    expected_tensor = torch.from_numpy(expected).float()
    if num_outputs == 1:
        expected_tensor = expected_tensor.squeeze()
    msg = "not RMSE / std(y) over the epoch"
    assert torch.allclose(out.float(), expected_tensor, atol=1e-5), msg
    metric.reset()
    assert metric.n_target.item() == 0
    assert not metric.target_sum.any() and not metric.target_sq_sum.any()


@pytest.mark.parametrize("reduction", ["median", "mean", "std"])
def test_rank(reduction):
    F = 8
    # item i has rank i in y_true
    template = torch.rand(1, F)
    y_pred = template.repeat(F, 1)
    y_true = torch.triu(y_pred)
    y_true_labels = torch.arange(y_true.shape[0]).tolist()
    y_pred_labels = torch.arange(y_pred.shape[0]).tolist()

    metric = metrics.Rank(reduction)
    out1 = metric(y_pred, y_true, None, None)
    metric.reset()
    out2 = metric(y_pred, y_true, y_pred_labels, y_true_labels)
    metric.reset()
    y_true_repeat = torch.cat([y_true, torch.zeros(F, F)])
    y_true_labels_repeat = torch.arange(y_true_repeat.shape[0]).tolist()
    out3 = metric(y_pred, y_true_repeat, y_pred_labels, y_true_labels_repeat)
    metric.reset()
    for _ in range(3):
        out4 = metric(y_pred, y_true, None, None)

    true_reduced_rank = {"mean": torch.mean, "median": torch.median, "std": torch.std}[
        reduction
    ](torch.Tensor(y_pred_labels))
    assert out1 == out2 == out3 == out4 == true_reduced_rank
    # without labels, the shapes must match
    for preds, trues in ((y_pred[: F // 2], y_true), (y_pred, y_true[: F // 2])):
        with pytest.raises(ValueError):
            metric(preds, trues, None, None)
    if reduction == "median":
        trues = torch.rand(4, F)
        trues[:2] = y_pred[0]
        assert metrics.Rank("median")(y_pred[:1], trues, [0], [0, 1, 2, 3]) == 0.5


@pytest.mark.parametrize("reduction", ["mean", "median"])
def test_inverse_normalized_rank(reduction):
    F = 8
    # item i has rank i in y_true
    template = torch.rand(1, F)
    y_pred = template.repeat(F, 1)
    y_true = torch.triu(y_pred)
    y_true_labels = torch.arange(y_true.shape[0]).tolist()
    y_pred_labels = torch.arange(y_pred.shape[0]).tolist()

    metric = metrics.InverseNormalizedRank(reduction)
    out = metric(y_pred, y_true, y_pred_labels, y_true_labels)

    # reduction(1 - ranks / (N - 1))
    reduce_fn = {"mean": torch.mean, "median": torch.median}[reduction]
    expected = reduce_fn(1.0 - torch.arange(F).float() / (F - 1))
    assert torch.isclose(out, expected)
    assert metric.higher_is_better is True

    with pytest.raises(ValueError):
        metrics.InverseNormalizedRank("std")


def _retrieval_triples(scores: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Turn an ``(N, M)`` similarity matrix with a diagonal ground truth into
    the ``(preds, target, indexes)`` layout torchmetrics retrieval expects."""
    n, m = scores.shape
    preds = scores.reshape(-1)
    target = torch.zeros(n, m, dtype=torch.bool)
    target[torch.arange(n), torch.arange(n)] = True
    target = target.reshape(-1)
    indexes = torch.arange(n).repeat_interleave(m)
    return preds, target, indexes


@pytest.mark.parametrize("with_labels", [False, True])
def test_inverse_normalized_rank_matches_retrieval_auroc(with_labels: bool) -> None:
    torch.manual_seed(0)
    n, f = 12, 8
    x = torch.randn(n, f)
    y = torch.randn(n, f)  # 1:1 diagonal ground truth

    metric = metrics.InverseNormalizedRank("mean")
    if with_labels:
        labels = list(range(n))
        out = metric(x, y, labels, labels)
    else:
        out = metric(x, y)

    scores = metrics.Rank._compute_sim(x, y)
    expected = RetrievalAUROC()(*_retrieval_triples(scores))
    assert torch.allclose(out.float(), expected.float(), atol=1e-6)


def test_inverse_normalized_rank_ties_and_multi_update() -> None:
    torch.manual_seed(1)
    n, f = 10, 6
    metric = metrics.InverseNormalizedRank("mean")
    all_scores = []
    for _ in range(3):
        x = torch.randn(n, f)
        y = torch.randn(n, f)
        y[0] = y[1]  # induce a tie in the candidate set
        metric.update(x, y)
        all_scores.append(metrics.Rank._compute_sim(x, y))

    out = metric.compute()
    aurocs = [RetrievalAUROC()(*_retrieval_triples(s)) for s in all_scores]
    expected = torch.stack(aurocs).mean()  # equal query counts per update
    assert torch.allclose(out.float(), expected.float(), atol=1e-6)


@pytest.mark.parametrize("topk", [1, 3, 5])
def test_topk_acc(topk: int):
    F = 8
    # item i has rank i in y_true
    template = torch.rand(1, F)
    y_pred = template.repeat(F, 1)
    y_true = torch.triu(y_pred)
    labels = torch.arange(F).tolist()
    out = metrics.TopkAcc(topk)(y_pred, y_true, labels, labels)
    assert out == (torch.arange(F) < topk).float().mean()
    torch.manual_seed(0)
    x, y = torch.randn(16, 8), torch.randn(16, 8)
    out = metrics.TopkAcc(topk)(x, y)
    expected = RetrievalHitRate(top_k=topk)(
        *_retrieval_triples(metrics.Rank._compute_sim(x, y))
    )
    assert torch.allclose(out.float(), expected.float(), atol=1e-6), "not the hit rate"


@pytest.mark.parametrize("topk", [1, 5])
@pytest.mark.parametrize("true_labels", ["first", "diagonal"])
def test_topk_acc_from_scores(topk: int, true_labels) -> None:
    batch_size, n_features = 10, 8
    n_negatives = 20

    if true_labels == "first":
        y_true = torch.rand(batch_size, 1, n_features)
        negatives = torch.rand(batch_size, n_negatives, n_features)
        targets = torch.cat([y_true, negatives], dim=1)
        scores = -1 * torch.cdist(y_true, targets).squeeze(1)
    elif true_labels == "diagonal":
        y_true = torch.rand(batch_size, n_features)
        scores = -1 * torch.cdist(y_true, y_true)

    scores += 10.0  # not only negative scores

    metric = metrics.TopkAccFromScores(topk, true_labels=true_labels)
    out = metric(scores)

    assert out == 1.0


def test_topk_acc_from_scores_diagonal_ranks_within_row() -> None:
    # the true score of query i is scores[i, i] and is ranked within row i
    scores = torch.tensor(
        [
            [0.9, 0.1, 0.2],  # best of its row: rank 0
            [0.8, 0.5, 0.7],  # worst of its row: rank 2
            [0.1, 0.6, 0.3],  # second of its row: rank 1
        ]
    )
    metric = metrics.TopkAccFromScores(true_labels="diagonal")
    assert metric._compute_ranks(scores).tolist() == [0.0, 2.0, 1.0]
    for topk, expected in [(1, 1 / 3), (2, 2 / 3), (3, 1.0)]:
        out = metrics.TopkAccFromScores(topk, true_labels="diagonal")(scores)
        assert out.item() == pytest.approx(expected)
    # extra candidates without a query only act as negatives
    wide = torch.cat([scores, torch.tensor([[0.95], [0.0], [0.0]])], dim=1)
    assert metric._compute_ranks(wide).tolist() == [1.0, 2.0, 1.0]


@pytest.mark.parametrize("topk", [1, 5])
def test_topk_acc_from_scores_diagonal_matches_topk_acc(topk: int) -> None:
    torch.manual_seed(0)
    x, y = torch.randn(16, 8), torch.randn(16, 8)
    scores = metrics.Rank._compute_sim(x, y)
    out = metrics.TopkAccFromScores(topk, true_labels="diagonal")(scores)
    assert out == metrics.TopkAcc(topk)(x, y)


@pytest.mark.parametrize(
    "reduction,expected",
    [(None, {"0": 1.0, "1": 0.5, "2": 0.0}), ("mean", 0.5), ("std", 0.5)],
)
def test_per_group_metric(reduction: str | None, expected: tp.Any) -> None:
    metric = PerGroupMetric(
        log_name="test_metric",
        metric_name="Accuracy",
        kwargs={"num_classes": 2, "task": "multiclass"},
        reduction=reduction,
    ).build()
    groups = {"subject_id": torch.LongTensor([0, 1, 1, 2])}
    metric.update(torch.LongTensor([0, 0, 0, 0]), torch.LongTensor([0, 1, 0, 1]), groups)
    assert metric.compute() == expected


@pytest.mark.parametrize("reduction", ["mean", "std"])
@pytest.mark.filterwarnings("ignore:The variance of predictions or target:UserWarning")
def test_per_group_metric_skips_undefined_groups(reduction: str) -> None:
    metric = PerGroupMetric(
        log_name="pearsonr",
        metric_name="OnlinePearsonCorr",
        kwargs={"dim": 0, "reduction": "mean"},
        reduction=reduction,
    ).build()
    preds = torch.tensor([[0.0], [1.0], [2.0], [0.0], [1.0], [2.0], [5.0]])
    target = torch.tensor([[0.0], [1.0], [2.0], [2.0], [1.0], [0.0], [3.0]])
    # group 2 holds one sample, whose Pearson r is undefined (NaN)
    groups = {"subject_id": torch.LongTensor([0, 0, 0, 1, 1, 1, 2])}
    metric.update(preds, target, groups)
    expected = {"mean": 0.0, "std": 2**0.5}[reduction]
    assert float(metric.compute()) == pytest.approx(expected, abs=1e-5)


def test_pooled_metric_vote() -> None:
    multiclass = {"num_classes": 3, "task": "multiclass"}
    metric = PooledMetric(
        log_name="full",
        pool="vote",
        metrics={
            "acc": {"name": "Accuracy", "kwargs": multiclass},
            "bal_acc": {"name": "Accuracy", "kwargs": {**multiclass, "average": "macro"}},
        },
    ).build()
    one_hot = torch.eye(3)

    def timelines(*ids: int) -> dict[str, torch.Tensor]:
        return {"timeline_id": torch.LongTensor(ids)}

    # group 0 votes [1, 1, 0] across both updates, group 5 votes [2, 1]
    metric.update(one_hot[[1, 2]], torch.LongTensor([1, 2]), timelines(0, 5))
    metric.update(one_hot[[1, 0, 1]], torch.LongTensor([1, 1, 2]), timelines(0, 0, 5))
    values = metric.compute()
    assert values["acc"] == 0.5, "group 0 is right, group 5's tie goes to class 1"
    assert values["bal_acc"] == 0.5, "class 1 recalled, class 2 missed"
    metric.update(one_hot[[0]], torch.LongTensor([0]), timelines(5))
    with pytest.raises(ValueError, match=r"group 5 has targets \[0, 2\]"):
        metric.compute()


def test_pooled_metric_mean_for_regression() -> None:
    def mae(pool):
        return PooledMetric(
            log_name="full", pool=pool, metrics={"mae": {"name": "MeanAbsoluteError"}}
        ).build()

    preds = torch.tensor([[1.0], [3.0], [4.0], [8.0]])
    target = torch.tensor([[2.0], [2.0], [5.0], [5.0]])
    groups = {"timeline_id": torch.LongTensor([0, 0, 1, 1])}
    with pytest.raises(ValueError, match="use pool='mean'"):
        mae("vote").update(preds, target, groups)
    metric = mae("mean")
    metric.update(preds, target, groups)
    assert metric.compute() == {"mae": 0.5}, "group means 2 and 6 vs targets 2 and 5"
    metric.update(
        preds[:1], torch.tensor([[7.0]]), {"timeline_id": torch.LongTensor([0])}
    )
    with pytest.raises(ValueError, match=r"group 0 has targets \[\[2.0\], \[7.0\]\]"):
        metric.compute()


def test_retrieval_set_metric_top1() -> None:
    metric = RetrievalSetMetric(
        log_name="full_retrieval",
        metrics={"top1_acc": {"name": "TopkAcc", "topk": 1}},
        aggregate_by=[None, "subject", "instance"],
    ).build()
    targets = torch.eye(3)
    # (subject, stimulus, prediction): subject 1 decodes all, 2 confuses 0 and 1
    samples = [
        (1, 0, [1.0, 0.1, 0.0]),
        (1, 0, [0.9, 0.0, 0.1]),
        (1, 1, [0.0, 1.0, 0.1]),
        (1, 2, [0.1, 0.0, 1.0]),
        (2, 0, [0.0, 1.0, 0.0]),
        (2, 1, [1.0, 0.0, 0.0]),
        (2, 1, [0.9, 0.2, 0.0]),
    ]
    subjects, stimuli, preds = (list(column) for column in zip(*samples))
    for batch in (slice(0, 3), slice(3, None)):
        groups = {
            "stimulus_id": torch.tensor(stimuli[batch]),
            "subject_id": torch.tensor(subjects[batch]),
        }
        metric.update(torch.tensor(preds[batch]), targets[stimuli[batch]], groups)
    assert metric.compute() == pytest.approx(
        {
            "top1_acc": 4 / 7,  # every sample of subject 1 right, none of subject 2
            "top1_acc_subject-agg": 3 / 5,  # (subject, stimulus): 1's 3 vs 2's 2
            "top1_acc_instance-agg": 2 / 3,  # over subjects, stimulus 1 still confused
        }
    )
    metric.reset()
    groups = {"stimulus_id": torch.tensor([0, 0]), "subject_id": torch.tensor([1, 2])}
    metric.update(torch.ones(2, 3), targets[[0, 0]], groups)
    with pytest.raises(ValueError, match="1 candidate"):
        metric.compute()
    with pytest.raises(
        ValueError, match=r"needs Rank metrics, e.g. TopkAcc, got \['mse'\]"
    ):
        RetrievalSetMetric(
            log_name="full_retrieval", metrics={"mse": {"name": "MeanSquaredError"}}
        ).build()


class Xp(pydantic.BaseModel):
    metric: BaseMetric


@pytest.mark.parametrize(
    "metric_cfg, perfect_res_lower_bound, perfect_res_upper_bound",
    [
        pytest.param(
            {
                "log_name": "clip",
                "name": "ImageSimilarity",
                "model_name": "clip",
                "layer": "final",
            },
            1.0,
            None,
            marks=_requires_clip,
        ),
        (
            {
                "log_name": "alexnet_2",
                "name": "ImageSimilarity",
                "model_name": "alexnet",
                "layer": 2,
            },
            1.0,
            None,
        ),
        (
            {
                "log_name": "alexnet_5",
                "name": "ImageSimilarity",
                "model_name": "alexnet",
                "layer": 5,
            },
            1.0,
            None,
        ),
        (
            {
                "log_name": "efficientnet",
                "name": "ImageSimilarity",
                "model_name": "efficientnet",
                "layer": "avgpool",
            },
            None,
            10e-7,
        ),
        (
            {
                "log_name": "swav",
                "name": "ImageSimilarity",
                "model_name": "swav",
                "layer": "avgpool",
            },
            None,
            10e-7,
        ),
    ],
)
def test_img_similarity_metrics_perfect_preds(
    metric_cfg: dict[str, tp.Any], perfect_res_lower_bound, perfect_res_upper_bound
) -> None:
    try:
        metric = Xp(metric=metric_cfg).metric.build()  # type: ignore
    except OSError as err:  # downloads the pretrained weights
        pytest.skip(f"{metric_cfg['model_name']} weights unreachable: {err}")
    images = torch.randn(2, 3, 224, 224)
    metric.update(images, images)  # type: ignore
    res = metric.compute()  # type: ignore
    if perfect_res_lower_bound is not None:
        lo = perfect_res_lower_bound
        assert res >= lo, f"Expected >={lo}, got {res}"
    if perfect_res_upper_bound is not None:
        hi = perfect_res_upper_bound
        assert res <= hi, f"Expected <={hi}, got {res}"


def test_bal_acc() -> None:
    batch_size, n_classes = 16, 5
    y_pred = torch.randn(batch_size, n_classes)
    y_true = torch.arange(batch_size) % n_classes

    metric = Accuracy(
        log_name="bal_acc",
        kwargs={
            "task": "multiclass",
            "num_classes": n_classes,
            "average": "macro",
        },
    ).build()

    out = metric(y_pred, y_true).float()
    out2 = metric(y_pred.argmax(dim=1), y_true).float()
    out_sklearn = balanced_accuracy_score(y_true, y_pred.argmax(dim=1))

    assert torch.isclose(out, out2, atol=1e-6)
    assert torch.isclose(out, torch.tensor(out_sklearn).float(), atol=1e-6)


def test_torchmetricskwargs_rank():
    metrics.Rank(torchmetrics_kwargs={"sync_on_compute": False})
    with pytest.raises(ValueError):
        metrics.Rank(torchmetrics_kwargs={"wrong_key": True})


def _ctc_y_true(seqs, null_class, max_len=8):
    """Blank-padded labels, as ``nn.CTCLoss`` and ``CharacterErrorRates`` read them."""
    labels = torch.full((len(seqs), max_len), null_class, dtype=torch.long)
    for i, s in enumerate(seqs):
        labels[i, : len(s)] = torch.tensor([ord(c) - ord("a") for c in s])
    return labels


@pytest.mark.parametrize("cut", (False, True))
def test_character_error_rates_perfect_predictions(cut):
    seqs = ("hey", "world")
    null_class = 26  # after the 26 letters

    y_true = _ctc_y_true(seqs, null_class)
    y_pred = torch.full((len(seqs), 30, null_class + 1), -100.0)
    for i, s in enumerate(seqs):
        for t, c in enumerate(s):
            y_pred[i, t, ord(c) - ord("a")] = 0.0
        y_pred[i, len(s) :, 0 if cut else null_class] = 0.0
    input_lengths = torch.tensor([len(s) for s in seqs]) if cut else None

    metric = metrics.CharacterErrorRates(blank_idx=null_class)
    metric.update(torch.log_softmax(y_pred, dim=-1), y_true, input_lengths)
    assert float(metric.compute()) == 0.0


def test_rank_scores_predictions_in_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    x, y = torch.randn(50, 8), torch.randn(20, 8)
    x_labels, y_labels = torch.randint(0, 20, (50,)).tolist(), list(range(20))
    whole = metrics.InverseNormalizedRank("mean")(x, y, x_labels, y_labels)
    top5 = metrics.TopkAcc(5)(x, y, x_labels, y_labels)
    monkeypatch.setattr(metrics.Rank, "chunk_size", 7)
    assert torch.equal(
        metrics.InverseNormalizedRank("mean")(x, y, x_labels, y_labels), whole
    )
    assert torch.equal(metrics.TopkAcc(5)(x, y, x_labels, y_labels), top5)


def test_rank_nan_prediction_at_chance() -> None:
    torch.manual_seed(0)
    x, y = torch.randn(50, 8), torch.randn(5, 8)  # queries >> candidates
    x_labels, y_labels = torch.randint(0, 5, (50,)).tolist(), list(range(5))
    valid = metrics.InverseNormalizedRank("mean")(x[10:], y, x_labels[10:], y_labels)
    x[:10] = float("nan")
    with pytest.warns(RuntimeWarning, match="NaN score"):
        out = metrics.InverseNormalizedRank("mean")(x, y, x_labels, y_labels)
    assert torch.isclose(out, (10 * 0.5 + 40 * valid) / 50)

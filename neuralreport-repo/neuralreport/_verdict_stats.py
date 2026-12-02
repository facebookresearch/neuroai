# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import math
import typing as tp

import numpy as np

logger = logging.getLogger("neuralreport.verdict")  # preserve verdict log filters


def column_means(matrix: np.ndarray) -> np.ndarray:
    finite = np.isfinite(matrix)
    counts = finite.sum(axis=0)
    totals = np.where(finite, matrix, 0.0).sum(axis=0)
    return np.divide(totals, counts, out=np.full(totals.shape, np.nan), where=counts > 0)


def loso_peak_values(matrix: np.ndarray) -> np.ndarray:
    """Score subjects at peaks selected using only other subjects' finite values."""
    finite = np.isfinite(matrix)
    observed = np.where(finite, matrix, 0.0)
    totals = observed.sum(axis=0)
    counts = finite.sum(axis=0)
    values = np.full(matrix.shape[0], np.nan)
    for i, row in enumerate(matrix):
        other_count = counts - finite[i]
        if not other_count.any():
            continue
        other_mean = np.divide(
            totals - observed[i],
            other_count,
            out=np.full(totals.shape, -np.inf),
            where=other_count > 0,
        )
        values[i] = row[np.argmax(other_mean)]
    return values


def _one_sided_normal_p(z: float) -> float:
    """Upper-tail p-value of a standard normal at *z* (no scipy dependency)."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def significance(
    values: np.ndarray | None,
    chance: float | np.ndarray,
    *,
    alpha: float,
    minimum_subjects: int,
) -> dict[str, tp.Any]:
    """Across-subject test that *values* exceed *chance* (a scalar or one per value).

    Returns a dict with a one-sided ``p_value`` (H1: mean > chance), the
    ``frac_above`` fraction of subjects beating chance, a binomial sign-test
    ``sign_p``, the subject count ``n``, and a ``significant`` boolean (``None``
    when undecidable, e.g. a single subject).  Uses scipy when importable and
    degrades to a normal approximation otherwise; a zero-variance sample (e.g.
    synthetic identical subjects) is decided by its mean alone.
    """
    out: dict[str, tp.Any] = {
        "p_value": None,
        "sign_p": None,
        "frac_above": None,
        "n": 0,
        "significant": None,
    }
    if values is None:
        return out
    excess = np.asarray(values, dtype=float) - np.asarray(chance, dtype=float)
    excess = excess[np.isfinite(excess)]
    n = int(excess.size)
    out["n"] = n
    if n == 0:
        return out
    above = int(np.sum(excess > 0))
    out["frac_above"] = float(above / n)
    if n < minimum_subjects:
        # Insufficient participants for the configured across-participant test.
        return out

    mean = float(excess.mean())
    std = float(excess.std(ddof=1))
    if std == 0.0:
        p = 0.0 if mean > 0 else 1.0
    else:
        try:
            from scipy import stats

            t_stat, p_two = stats.ttest_1samp(excess, popmean=0.0)
            # Convert the two-sided p to a one-sided (mean > chance) p.
            p = float(p_two) / 2.0 if t_stat > 0 else 1.0 - float(p_two) / 2.0
        except Exception:  # pragma: no cover - scipy nearly always present
            logger.debug(
                "scipy t-test unavailable; using normal approximation", exc_info=True
            )
            se = std / math.sqrt(n)
            p = _one_sided_normal_p(mean / se)
    out["p_value"] = float(p)
    out["significant"] = bool(p < alpha)

    # Binomial sign test: P(>= `above` of n beat chance) under a fair coin.
    try:
        from scipy import stats

        out["sign_p"] = float(
            stats.binomtest(above, n, 0.5, alternative="greater").pvalue
        )
    except Exception:  # pragma: no cover - scipy nearly always present
        logger.debug(
            "scipy binomtest unavailable; using normal approximation", exc_info=True
        )
        # Normal approximation to the binomial upper tail.
        mu, sigma = n * 0.5, math.sqrt(n * 0.25)
        out["sign_p"] = (
            _one_sided_normal_p((above - 0.5 - mu) / sigma) if sigma > 0 else None
        )
    return out

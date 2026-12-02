# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Validated verdict criteria from report/verdict.toml; no implicit defaults."""

import typing as tp

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ._wording import _load

VerdictId = tp.Literal[
    "alignment_suspect",
    "fail",
    "latency_suspect",
    "leakage_suspect",
    "no_signal_check",
    "ok",
]
FlagId = tp.Literal[
    "chance_unknown",
    "insufficient_support",
    "flat",
    "inconsistent",
    "latency_out_of_band",
    "leakage_suspect",
    "negative",
    "not_significant",
]
ModalityId = tp.Literal["emg", "fast_ep", "fmri", "fnirs", "spikes"]
NeuroMatch = tp.Literal["eeg", "emg", "fmri", "fnirs", "ieeg", "meg", "nirs", "spikes"]
UnitInterval = tp.Annotated[float, Field(ge=0, le=1)]
PositiveUnit = tp.Annotated[float, Field(gt=0, le=1)]


class _CriteriaModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False
    )


class MetricThresholds(_CriteriaModel):
    min_effect: UnitInterval
    leakage_high: PositiveUnit
    alpha: tp.Annotated[float, Field(gt=0, lt=1)]
    consistency_min: UnitInterval

    @model_validator(mode="after")
    def valid_order(self) -> tp.Self:
        if self.min_effect >= self.leakage_high:
            raise ValueError("min_effect must be below leakage_high")
        return self


class EncodingCriteria(_CriteriaModel):
    degenerate_corr: PositiveUnit
    degenerate_leakage_frac: UnitInterval


class MetricFamilies(_CriteriaModel):
    correlation: list[str]
    balanced_accuracy: list[str]

    @model_validator(mode="after")
    def unique_names(self) -> tp.Self:
        names = self.correlation + self.balanced_accuracy
        if not self.correlation or not self.balanced_accuracy:
            raise ValueError("Metric families must not be empty")
        if len(names) != len(set(names)) or any(
            not x or x != x.strip().lower() for x in names
        ):
            raise ValueError(
                "Metric names must be nonempty, lowercase and unique across families"
            )
        return self


class NeuroModality(_CriteriaModel):
    match: NeuroMatch
    modality: ModalityId


class VerdictCriteria(_CriteriaModel):
    minimum_subjects: tp.Annotated[int, Field(ge=2)]
    flag_priority: list[VerdictId]
    correlation: MetricThresholds
    classification: MetricThresholds
    encoding: EncodingCriteria
    correlation_leakage_by_modality: dict[str, PositiveUnit]
    peak_latency_bands: dict[ModalityId, list[tp.Annotated[float, Field(ge=0)]]]
    metric_families: MetricFamilies
    neuro_modalities: list[NeuroModality]
    verdict_flags: dict[VerdictId, list[FlagId]]
    severity: dict[VerdictId, tp.Annotated[int, Field(ge=0)]]

    @model_validator(mode="after")
    def coherent_tables(self) -> tp.Self:
        verdicts = set(tp.get_args(VerdictId))
        flagged = verdicts - {"ok"}
        if set(self.severity) != verdicts or len(set(self.severity.values())) != len(
            verdicts
        ):
            raise ValueError("Every verdict needs a unique severity rank")
        if set(self.flag_priority) != flagged or len(self.flag_priority) != len(flagged):
            raise ValueError("flag_priority must list each flagged verdict exactly once")
        if set(self.verdict_flags) != flagged:
            raise ValueError("verdict_flags must define each flagged verdict")
        flags = [flag for values in self.verdict_flags.values() for flag in values]
        if (
            any(not values for values in self.verdict_flags.values())
            or set(flags) != set(tp.get_args(FlagId))
            or len(flags) != len(set(flags))
        ):
            raise ValueError("Each known diagnostic flag must map to exactly one verdict")
        bands = self.peak_latency_bands
        if set(bands) != set(tp.get_args(ModalityId)) or any(
            len(band) != 2 or band[0] >= band[1] for band in bands.values()
        ):
            raise ValueError(
                "Latency bands need a modality and ordered lower/upper seconds"
            )
        if not set(self.correlation_leakage_by_modality).issubset(bands):
            raise ValueError("Leakage overrides must name a modality with a latency band")
        matches = [entry.match for entry in self.neuro_modalities]
        if (
            set(matches) != set(tp.get_args(NeuroMatch))
            or len(matches) != len(set(matches))
            or any(not x or x != x.strip().lower() for x in matches)
        ):
            raise ValueError("Every supported neuro match must appear exactly once")
        if any(entry.modality not in bands for entry in self.neuro_modalities):
            raise ValueError("Neuro mappings must name a modality with a latency band")
        return self


def load_verdict_criteria() -> VerdictCriteria:
    """Fail closed on absent, unknown, nonfinite, mistyped or inconsistent criteria."""
    return VerdictCriteria.model_validate(_load("verdict")["criteria"])

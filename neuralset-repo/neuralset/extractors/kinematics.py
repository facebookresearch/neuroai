# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import logging
import typing as tp

import numpy as np
import pydantic
from exca import MapInfra

from neuralset import base
from neuralset.base import TimedArray
from neuralset.events import etypes, eventquery
from neuralset.events.etypes import Kinematics

from .base import BaseExtractor

logger = logging.getLogger(__name__)


class KinematicsExtractor(BaseExtractor):
    """Feature extractor for continuous kinematics timeseries.

    Reads a ``Kinematics`` event whose ``read()`` returns an ordered dict mapping
    measurement names to float arrays of shape ``(time, n_features_for_that_measurement)``.

    The data is transposed to ``(n_features, time)`` to match neuralset's
    ``TimedArray`` convention (last dim = time) and then cropped /
    resampled like any other extractor.

    Parameters
    ----------
    frequency : ``"native"`` or float
        Target sampling frequency.  ``"native"`` keeps the event frequency.
    feature : sequence of str or None
        Measurement keys to concatenate (in the provided order). If None, all
        keys are concatenated in the dict insertion order.
    standardize : bool
        Z-score each feature over the event, so devices with different units or
        gains become comparable.
    fill_non_finite : float or None
        If a float, non-finite values (e.g. untracked pose frames) are
        replaced with this value after standardization
        and before resampling, which would spread each of them; with
        ``standardize``, 0.0 is the mean of the event. If None, they are kept.
    degrees : sequence of str
        Measurement keys holding angles in degrees, appended after the other
        features as their cosine and sine (continuous across 0/360 degrees),
        unstandardized.
    query : str or None
        Event query (see :func:`neuralset.events.eventquery.compile_event_query`)
        selecting the events to read, e.g. ``study == "<StudyName>"``, so
        that studies with different measurements feed different extractors.
    """

    event_types: tp.Literal["Kinematics"] = "Kinematics"
    frequency: tp.Literal["native"] | float = "native"
    feature: tp.Sequence[str] | None = None
    standardize: bool = False
    fill_non_finite: float | None = None
    degrees: tp.Sequence[str] = ()
    query: base.Query | None = None
    infra: MapInfra = MapInfra(timeout_min=5, cpus_per_task=2, version="v1")
    _query_predicate: tp.Callable[[etypes.Event], bool] | None = pydantic.PrivateAttr(
        default=None
    )

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if self.query is not None:
            self._query_predicate = eventquery.compile_event_query(self.query)

    def _exclude_from_cache_uid(self) -> list[str]:
        # the events are selected before their cached data is read
        return [*super()._exclude_from_cache_uid(), "query"]

    def _filter_events(self, events: list[etypes.Event]) -> list[etypes.Event]:
        if self._query_predicate is None:
            return events
        return [event for event in events if self._query_predicate(event)]

    def _stack(self, kinematics_data: dict[str, np.ndarray]) -> np.ndarray:
        """Selected measurements as one ``(time, n_features)`` array."""
        if self.feature is None:
            keys = list(kinematics_data.keys())
        else:
            keys = list(self.feature)
            missing = [k for k in keys if k not in kinematics_data]
            if missing:
                raise KeyError(f"{self.name}: missing kinematics measurements: {missing}")

        arrays: list[np.ndarray] = []
        for k in keys:
            arr = np.asarray(kinematics_data[k], dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[:, None]
            arrays.append(arr)
        return np.concatenate(arrays, axis=1)

    def _preprocess(self, event: Kinematics) -> TimedArray:
        data = event.read()
        if missing := sorted(set(self.degrees) - set(data)):
            raise KeyError(f"{self.name}: missing kinematics angles: {missing}")
        angles = [data.pop(key) for key in self.degrees]
        keys = list(data) if self.feature is None else self.feature
        features = []
        if keys or not angles:
            values = self._stack(data)
            if self.standardize:
                # non-finite frames left out of the statistics
                values = np.where(np.isfinite(values), values, np.nan)
                std = np.nanstd(values, axis=0)
                values = (values - np.nanmean(values, axis=0)) / np.where(
                    std > 0, std, 1.0
                )
            features.append(values)
        if angles:
            radians = np.deg2rad(
                np.concatenate([a.reshape(len(a), -1) for a in angles], 1)
            )
            features += [np.cos(radians), np.sin(radians)]
        preprocessed_data = np.concatenate(features, axis=1)
        if self.fill_non_finite is not None:
            preprocessed_data = np.nan_to_num(
                preprocessed_data,
                nan=self.fill_non_finite,
                posinf=self.fill_non_finite,
                neginf=self.fill_non_finite,
            )
        # (time, features) -> (features, time) for TimedArray
        preprocessed_data = preprocessed_data.T
        orig_freq = float(event.frequency)
        resamp_data, new_freq = preprocessed_data, orig_freq
        if self.frequency not in ("native", orig_freq):
            new_freq = float(self.frequency)
            n_timestamps = preprocessed_data.shape[-1]
            timestamps = np.arange(n_timestamps) / orig_freq
            new_timestamps = np.arange(
                0, timestamps[-1] + (1 / orig_freq) - (1 / new_freq), 1 / new_freq
            )
            resamp_data = np.stack(
                [
                    np.interp(new_timestamps, timestamps, value, right=value[-1])
                    for value in preprocessed_data
                ],
                axis=0,
            )
            # Evaluate how many timestamps were dropped at the end because of no extrapolation
            n_new_timestamps_without_extrapolation = int(timestamps[-1] * new_freq) + 1
            dropped_timestamps = (
                len(new_timestamps) - n_new_timestamps_without_extrapolation
            )
            if dropped_timestamps > 0:
                msg = (
                    f"{dropped_timestamps} invalid timestamps at the end of the timeline due to resampling without"
                    f" interpolation from f={orig_freq:0.2f}Hz to f={new_freq:0.2f}Hz. These invalid timestamps "
                    "have been filled with NaNs."
                )
                logger.warning(msg)
        return TimedArray(
            data=resamp_data.astype(np.float32, copy=False),  # np.interp gives float64
            frequency=new_freq,
            start=base._UNSET_START,
            duration=event.duration,
        )

    @infra.apply(
        item_uid=lambda event: (
            f"{hashlib.sha256(str(event.filepath).encode()).hexdigest()}_{event.offset:.2f}_{event.duration:.2f}"
        ),
        exclude_from_cache_uid="method:_exclude_from_cache_uid",
    )
    def _get_data(self, events: list[etypes.Event]) -> tp.Iterator[TimedArray]:
        for event in events:
            if not isinstance(event, Kinematics):
                raise ValueError(
                    f"Unsupported event type for Kinematics extractor: {type(event)}"
                )
            yield self._preprocess(event)

    def _get_timed_arrays(
        self,
        events: list[etypes.Event],
        start: float,
        duration: float,
    ) -> tp.Iterable[TimedArray]:
        for event, ta in zip(events, self._get_data(events)):
            yield ta.copy(start=event.start)

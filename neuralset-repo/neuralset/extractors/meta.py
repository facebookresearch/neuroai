# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import logging
import shutil
import typing as tp
from pathlib import Path

import exca
import numpy as np
import pandas as pd
import pydantic
import torch

from neuralset import events as _ev

from ..events import Event
from ..events.utils import extract_events
from . import base
from .hf import HuggingFaceMixin
from .image import HuggingFaceImage
from .text import HuggingFaceSentence, HuggingFaceText, HuggingFaceWord

logger = logging.getLogger(__name__)


class TimeAggregatedExtractor(base.BaseExtractor):
    """Remove the time dimension of a dynamic extractor, either by summing/averaging or by
    selecting the first, middle or last time point.

    NOTE: This is not exactly a static extractor because its output depends on the start and duration
    of the window (whereas static extractors only depend on the event). Hence, the get_static method
    is not implemented.

    Parameters
    ----------
    time_aggregation: str
        How to aggregate the time dimension.
        Can be "sum", "mean", "first", "middle", "last" or an integer.
    n_groups_concat: int | None
        If provided, the time dimension is divided into `n_groups` equal parts and the aggregation
        is carried out within each group, before being concatenated.
    extractor: BaseExtractor
        The extractor to aggregate.
    """

    time_aggregation: tp.Literal["sum", "mean", "first", "last"] = "mean"
    n_groups_concat: pydantic.PositiveInt | None = None
    event_types: str | tuple[str, ...] = "Event"
    extractor: base.BaseExtractor

    def _is_static(self) -> bool:
        return True

    def model_post_init(self, log__: tp.Any) -> None:
        self.event_types = self.extractor.event_types
        if self.frequency != 0:
            name = self.__class__.__name__
            raise ValueError(f"{name}.frequency must be 0")
        return super().model_post_init(log__)

    def prepare(self, events: pd.DataFrame) -> None:
        self.extractor.prepare(events)

    def _aggregate(self, out: torch.Tensor) -> torch.Tensor:
        match self.time_aggregation:
            case "sum":
                return out.sum(-1)
            case "mean":
                return out.mean(-1)
            case "first":
                return out[..., 0]
            case "last":
                return out[..., -1]
            case other:
                raise ValueError(f"Unknown time_aggregation: {other}")

    def extract(
        self,
        events: tp.Any,  # too complex: pd.DataFrame | list | dict | Event,
        start: float,
        duration: float,
        trigger: Event | pd.Series | dict | None = None,
    ) -> dict[str, torch.Tensor]:
        out = self.extractor(events, start, duration, trigger)
        if self.n_groups_concat is None:
            return {"": self._aggregate(out)}
        if self.n_groups_concat > out.shape[-1]:
            raise ValueError(
                f"n_groups_concat ({self.n_groups_concat}) cannot be greater than "
                f"the number of time points ({out.shape[-1]})."
            )
        subs = torch.tensor_split(out, self.n_groups_concat, dim=-1)
        return {"": torch.cat([self._aggregate(sub) for sub in subs])}

    def get_static(self, *args: tp.Any, **kwargs: tp.Any) -> torch.Tensor:
        msg = f"{type(self).__name__}.get_static should not be called as the extractor is dynamic"
        raise RuntimeError(msg)


class AggregatedExtractor(base.BaseExtractor):
    """Aggregate multiple extractors along the specified dimension.
    Note that self.extractor_aggregation determines how the extractors are aggregated for a given event,
    whereas self.aggregation determines how different events are aggregated
    (after the extractors have been aggregated).
    """

    event_types: str | tuple[str, ...] = "Event"
    extractors: list[base.BaseExtractor]
    extractor_aggregation: tp.Literal["cat", "stack", "mean", "sum"] = "cat"
    frequency: float | tp.Literal["native"] = "native"  # deferred to sub-extractors

    def model_post_init(self, log__: tp.Any) -> None:
        """Check stream compatibility and propagate the common frequency."""
        fts = self.extractors
        # BaseStatic extractors become temporal streams when configured with a
        # non-zero frequency, so classify by frequency rather than inheritance.
        static_count = sum(f.frequency == 0 for f in fts)
        if static_count not in (0, len(fts)):
            raise ValueError("Extractors must be either all static or all dynamic.")
        frequencies = {f.frequency for f in fts}
        if not static_count:
            if len(frequencies) > 1:
                raise ValueError("All extractors must have the same frequency.")
            self.frequency = frequencies.pop()
        all_event_types = {c for f in fts for c in f._event_types_helper.classes}
        self.event_types = tuple(sorted(c.__name__ for c in all_event_types))
        super().model_post_init(log__)

    def prepare(self, events: pd.DataFrame) -> None:
        for extractor in self.extractors:
            extractor.prepare(events)

    def extract(self, *args: tp.Any, **kwargs: tp.Any) -> dict[str, torch.Tensor]:
        out = [feat(*args, **kwargs) for feat in self.extractors]
        aggreg = self.extractor_aggregation
        if aggreg == "sum":
            return {"": sum(out)}  # type: ignore
        if aggreg == "mean":
            return {"": sum(out) / len(out)}  # type: ignore
        return {"": getattr(torch, aggreg)(out, dim=0)}


class ContinuousPCA(base.BaseExtractor):
    """Train-fitted PCA of post-aggregation continuous feature rows.

    Parameters
    ----------
    extractor: BaseExtractor
        Raw feature stream with a fixed positive output frequency.
    n_components: int
        Number of components, divided equally across blocks when configured; it
        must not exceed the training rank of the features (or of any block).
    whiten: bool
        Scale each component to unit training variance.
    scale: {"none", "std"}
        Optional train-fitted feature standardization before PCA.
    blocks: list of int or None
        Consecutive feature widths for separate block PCAs.
    balance_blocks: bool
        Give each block unit mean component variance; requires blocks and no whitening.

    Examples
    --------
    Separate PCAs for concatenated audio and text features. ``blocks`` lists the
    feature widths in concatenation order, and the 128 components are split equally
    (64 audio + 64 text); this equals fitting one PCA per modality and stacking them.
    Without whitening the two blocks keep their own scales, so ``balance_blocks``
    rescales each to unit mean component variance and neither dominates the
    shared ridge penalty:

    .. code-block:: python

        features = ns.extractors.AggregatedExtractor(
            extractors=[
                {"name": "Wav2VecBert", "frequency": 50},  # 1024 audio features
                {
                    "name": "HuggingFaceText",
                    "model_name": "Qwen/Qwen3-4B",
                    "frequency": 50,
                },  # 2560 text features
            ],
        )
        pca = ns.extractors.ContinuousPCA(
            extractor=features,
            n_components=128,
            whiten=False,
            blocks=[1024, 2560],
            balance_blocks=True,
        )
    """

    extractor: base.BaseExtractor
    n_components: int
    whiten: bool = True
    scale: tp.Literal["none", "std"] = "none"
    blocks: list[int] | None = None
    balance_blocks: bool = False
    event_types: str | tuple[str, ...] = "Event"
    frequency: float | tp.Literal["native"] = "native"
    _pca: tuple[torch.Tensor, torch.Tensor] | None = pydantic.PrivateAttr(None)

    def model_post_init(self, log__: tp.Any) -> None:
        if (
            "allow_missing" in self.model_fields_set
            and self.allow_missing != self.extractor.allow_missing
        ):
            raise ValueError(
                "ContinuousPCA.allow_missing must match its wrapped extractor's "
                f"({self.extractor.allow_missing!r})"
            )
        self.allow_missing = self.extractor.allow_missing
        self.event_types = self.extractor.event_types
        self.aggregation = self.extractor.aggregation
        self.frequency = self.extractor.frequency
        if (
            self.frequency == "native"
            or not np.isfinite(self.frequency)
            or self.frequency <= 0
        ):
            raise ValueError(
                "ContinuousPCA requires a fixed positive output frequency, "
                f"got {self.frequency!r}"
            )
        super().model_post_init(log__)
        if self.n_components < 1:
            raise ValueError("n_components must be positive")
        if self.balance_blocks and (self.blocks is None or self.whiten):
            raise ValueError("Block balancing requires blocks and whiten=False")
        if self.blocks is not None and (
            not self.blocks
            or any(size < 1 for size in self.blocks)
            or self.n_components < len(self.blocks)
        ):
            raise ValueError(
                "PCA blocks need positive sizes and at least one component each"
            )
        if self.blocks is not None and (
            self.n_components % len(self.blocks)
            or self.n_components // len(self.blocks) > min(self.blocks)
        ):
            raise ValueError(
                f"n_components={self.n_components} must split equally across "
                f"{len(self.blocks)} blocks, each at least as wide as its share"
            )

    def fit(self, X: np.ndarray | torch.Tensor) -> tp.Self:
        """Fit caller-selected (samples, features) training rows."""
        x = torch.as_tensor(X).detach()
        if x.ndim != 2 or len(x) < 2 or not x.shape[1]:
            raise ValueError("PCA fit needs at least two aligned training rows")
        if x.dtype not in (torch.float32, torch.float64) or not torch.isfinite(x).all():
            raise ValueError("PCA training samples must be finite float32/float64")
        sizes = self.blocks or [x.shape[1]]
        if sum(sizes) != x.shape[1]:
            raise ValueError("PCA block sizes must sum to the input feature width")
        share = self.n_components // len(sizes)
        if share > min(sizes):
            raise ValueError(
                f"n_components={self.n_components} exceeds the feature width {x.shape[1]}"
            )
        mean = x.mean(0)
        matrices = []
        offset = 0
        for size in sizes:
            block = x[:, offset : offset + size]
            std = (
                block.std(0).clamp_min(1e-8)
                if self.scale == "std"
                else torch.ones_like(mean[offset : offset + size])
            )
            centered = ((block - mean[offset : offset + size]) / std).double()
            cov = (centered.T @ centered) / (len(x) - 1)
            del centered
            values, vectors = torch.linalg.eigh(cov)
            # whitening near-null directions would amplify arbitrary held-out noise
            if not values[-1] > 0 or values[-share] <= 1e-8 * values[-1]:
                rank = int((values > 1e-8 * values[-1].clamp_min(0)).sum())
                raise ValueError(
                    f"PCA requests {share} components from a training block of "
                    f"rank {rank} (rows={len(x)}, width={size})"
                )
            axes = vectors[:, -share:].flip(1)
            variance = values[-share:].flip(0)
            if self.whiten:
                axes = axes / variance.sqrt()[None]
            elif self.balance_blocks:
                axes = axes / variance.mean().sqrt()
            axes = axes / std.double()[:, None]
            full = torch.zeros((x.shape[1], share), dtype=torch.float64, device=x.device)
            full[offset : offset + size] = axes
            matrices.append(full)
            offset += size
        axes = torch.cat(matrices, dim=1).to(x.dtype)
        self._pca = mean.detach().cpu().clone(), axes.detach().cpu().clone()
        self._effective_frequency = float(self.frequency)
        return self

    def _fitted_pca(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._pca is None:
            raise RuntimeError("PCA must be fitted on training data before use")
        return self._pca

    def transform(self, X: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        """Apply the learned affine projection to every row, including valid zeros."""
        mean, axes = self._fitted_pca()
        x = torch.as_tensor(X)
        if x.ndim != 2 or x.shape[1] != len(mean):
            raise ValueError("PCA input feature width/shape mismatch")
        if x.dtype != mean.dtype or not torch.isfinite(x).all():
            raise ValueError("PCA input dtype/nonfinite samples mismatch")
        if isinstance(X, np.ndarray):
            return (X - mean.numpy()) @ axes.numpy()
        return (x - mean.to(x)) @ axes.to(x)

    def extract(
        self,
        events: tp.Any,
        start: float,
        duration: float,
        trigger: Event | pd.Series | dict | None = None,
    ) -> dict[str, torch.Tensor]:
        self._fitted_pca()
        values = self.extractor(events, start, duration, trigger)
        if values.ndim != 2:
            raise ValueError("ContinuousPCA expects aggregated (features,time) tensors")
        return {"": tp.cast(torch.Tensor, self.transform(values.T)).T}

    def prepare(self, obj: tp.Any) -> None:
        if obj is not None:
            self.extractor.prepare(obj)
        self._effective_frequency = float(self.frequency)

    def _get_timed_arrays(
        self, events: list[_ev.Event], start: float, duration: float
    ) -> tp.Iterable[base.TimedArray]:
        trigger = (
            events[0] if self.aggregation == "trigger" and len(events) == 1 else None
        )
        values = self(events, start, duration, trigger)
        yield base.TimedArray(
            data=values.numpy(),
            frequency=float(self.frequency),
            start=start,
            duration=duration,
        )


class ExtractorPCA(base.BaseStatic):
    """Applies a PCA to another extractor's data
    The underlying extractor is first computed through the prepare method, and then
    the current extractor applies the PCA on it.
    Both caches are stored.

    Parameters
    ----------
    extractor: Extractor
        the underlying extractor on which the PCA must be applied
    n_components: int
        the number of components of the PCA
    whiten: bool
        whether the whiten post PCA
    """

    extractor: base.BaseExtractor
    n_components: int
    whiten: bool = True
    event_types: str | tuple[str, ...] = "Event"
    infra: exca.MapInfra = exca.MapInfra()
    _uid: str = pydantic.PrivateAttr("")

    def model_post_init(self, log__: tp.Any) -> None:
        self.event_types = self.extractor.event_types
        self.aggregation = self.extractor.aggregation
        self.frequency = self.extractor.frequency  # type: ignore
        super().model_post_init(log__)
        if self.infra.cluster is not None:
            raise ValueError(f"Cannot use a cluster on {self!r}")
        if self.extractor.frequency != 0 and not self._allows_frequency():
            msg = "Cannot handle extractors with a time axis (frequency != 0) for now"
            raise NotImplementedError(msg)
        if not hasattr(self.extractor, "infra"):
            raise NotImplementedError("Cannot handle extractor with no infra")
        if self.infra.folder is None:
            if self.extractor.infra.folder is not None:  # type: ignore
                self.infra.folder = self.extractor.infra.folder  # type: ignore
                msg = "Setting ExtractorPCA infra folder to the underlying extractor's"
                logger.warning(msg)

    def _allows_frequency(self) -> bool:
        """Whether the underlying extractor may have a non-zero frequency (its
        static data then being placed in time by the subclass)."""
        return False

    def _item_uid(self, event: _ev.Event) -> str:
        """Cache item uid of the event in the underlying extractor."""
        return self.extractor.infra.item_uid(event)  # type: ignore

    def _prepare_pca_uid(self, obj: tp.Any) -> dict[str, _ev.Event]:
        pca_events = {self._item_uid(e): e for e in self._event_types_helper.extract(obj)}
        # compute a unique hash for this set of data
        m = hashlib.sha256()
        for uid in sorted(pca_events):
            m.update(uid.encode("utf8"))
        self._uid = f"{m.hexdigest()[:8]},{len(pca_events)}"
        logger.debug("%r.prepare called for uid=%r", self, self._uid)
        # use this to have a specific folder for caching
        cache = self.infra.cache_dict
        pca_events = {self._to_uid(e): e for e in pca_events.values()}
        if cache:  # if cache is already filled, we should be done
            missing = set(pca_events) - set(cache)
            if not missing:
                return {}
            if len(missing) != len(pca_events):
                msg = "Cache exists but with missing items, something went wrong"
                msg += f"\n(eg: missing {list(missing)[0]} in {cache.folder})"
                raise RuntimeError(msg)
        return pca_events

    def prepare(self, obj: tp.Any) -> None:
        pca_events = self._prepare_pca_uid(obj)
        if not pca_events:
            logger.debug("In %r, all events for uid=%r are cached", self, self._uid)
            return  # all done
        # compute a unique hash for this set of data
        from sklearn.decomposition import PCA

        # Note: all the PCA has to be done on prepare (in the main thread)
        # because it cannot be split and distributed onto many machines
        events = list(pca_events.values())
        self.extractor.prepare(events)
        start = min(e.start for e in events)
        duration = max(e.start + e.duration for e in events) - start
        data = []
        for ta in self.extractor._get_timed_arrays(
            events, start=start, duration=duration
        ):
            main = ta[""] if isinstance(ta, dict) else ta
            if isinstance(main, base.TimedArray):
                if main.frequency:
                    raise RuntimeError("Dynamic extractors are not currently supported")
                main = np.asarray(main.data)
            data.append(main.ravel())
        pca = PCA(n_components=self.n_components, whiten=self.whiten, random_state=0)
        pca_data = pca.fit_transform(np.array(data))
        if len(events) != len(pca_data):
            raise RuntimeError("Something went wrong")
        # write to cache
        done = set()
        with self.infra.cache_dict.write() as w:
            for i_uid, d in zip(pca_events, pca_data):
                if i_uid not in done:
                    w[i_uid] = d
                    done.add(i_uid)
        logger.debug("%r.prepare finished with uid=%r", self, self._uid)

    def _to_uid(self, event: _ev.Event) -> str:
        if not self._uid:
            msg = f"prepare method must be called first for extractor {self!r}"
            raise RuntimeError(msg)
        uid = f"{self._uid},{self._item_uid(event)}"
        # apply item_uid because of automatic uid shortening
        return self.infra.item_uid(uid)

    @infra.apply(item_uid=str, exclude_from_cache_uid="method:_exclude_from_cache_uid")
    def _get_data(self, uids: tp.Iterable[str]) -> np.ndarray:
        uids = list(uids)
        msg = "Events should have been prepared first, trying to recover "
        msg += f"{uids[0]} (prepare uid: {self._uid!r})"
        raise RuntimeError(msg)

    def _get_timed_arrays(
        self, events: list[_ev.Event], start: float, duration: float
    ) -> tp.Iterable[base.TimedArray]:
        uids = [self._to_uid(e) for e in events]
        for event, d in zip(events, self._get_data(uids)):
            yield base.TimedArray(
                data=d, frequency=0.0, start=event.start, duration=event.duration
            )


_PCA_EXTRACTORS = (
    HuggingFaceWord,
    HuggingFaceSentence,
    HuggingFaceImage,
    HuggingFaceText,
)
_PCA_TYPE_ERROR = (
    "Only HuggingFaceWord, HuggingFaceSentence, HuggingFaceImage and HuggingFaceText "
    "are supported"
)


class HuggingFacePCA(ExtractorPCA):
    """Applies a PCA to the underlying HuggingFace extractor.
    The underlying extractor is first computed through the prepare method, and then
    the current extractor applies the PCA on it.
    Compared to the ExtractorPCA extractor, HuggingFacePCA handles caching of multiple
    layers at once in the cache: one PCA is fitted per cached layer
    (``cache_n_layers``), and layers are aggregated after the PCA.
    By default, the hugging face extractor cache is deleted afterwards.
    PCAs are seeded (``random_state=0``), so that their results are reproducible.

    With :class:`~neuralset.extractors.text.HuggingFaceText`, the PCA is fitted on
    the words of the prepared AlignedText events (each text counted once) instead
    of on the events: one ``(n_words, [n_layers,] n_components)`` array is cached
    per AlignedText, and the output follows the underlying extractor: its
    ``frequency`` (dynamic, or static with 0) and ``aggregation``, each word
    filling its own time span.

    Parameters
    ----------
    extractor: HuggingFace Extractor
        the underlying extractor on which the PCA must be applied
    n_components: int
        the number of components of the PCA
    whiten: bool
        whether the whiten post PCA
    use_tmp_cache: bool
        whether to use a temporary cache folder for the underlying
        extractor that gets deleted afterwards
    max_fit_samples: int or None
        if set, each layer's PCA is fitted on at most this many rows (words with
        HuggingFaceText, else events) drawn at random (with a fixed seed), then
        applied to all the rows, which bounds the memory of the fit. By default,
        the PCA is fitted on all the rows (one layer of them in memory at a time).
    """

    extractor: base.BaseExtractor
    # uses a temporary cache for the extractor which gets deleted afterwards
    use_tmp_cache: bool = True
    max_fit_samples: pydantic.PositiveInt | None = None

    def model_post_init(self, log__: tp.Any) -> None:
        if not isinstance(self.extractor, _PCA_EXTRACTORS):
            raise TypeError(_PCA_TYPE_ERROR)
        if self.extractor.infra.folder is None:
            raise RuntimeError("extractor's infra folder should be provided")
        super().model_post_init(log__)

    @classmethod
    def _exclude_from_cls_uid(cls) -> list[str]:
        return super()._exclude_from_cls_uid() + ["use_tmp_cache"]

    def _exclude_from_cache_uid(self) -> list[str]:
        excl = [f"extractor.{x}" for x in self.extractor._exclude_from_cache_uid()]
        if "extractor.frequency" in excl:
            excl.append("frequency")
        return super()._exclude_from_cache_uid() + excl

    def _allows_frequency(self) -> bool:
        return isinstance(self.extractor, HuggingFaceText)

    def _item_uid(self, event: _ev.Event) -> str:
        if isinstance(self.extractor, HuggingFaceText):  # keyed on the text
            (text,) = self.extractor._texts([tp.cast(_ev.etypes.AlignedText, event)])
            return self.extractor.infra.item_uid(text)
        return super()._item_uid(event)

    def prepare(self, obj: tp.Any) -> None:
        events = self._event_types_helper.extract(obj)
        if isinstance(self.extractor, HuggingFaceText) and not events:
            self.extractor.prepare(obj)  # raises if Words were left unaligned
            return
        self._prepare_pca(events)
        if events:  # populates the output shape, for allow_missing
            event = events[0]
            self(event, start=event.start, duration=0.001, trigger=event)

    def _prepare_pca(self, events: list[_ev.Event]) -> None:
        pca_events = self._prepare_pca_uid(events)
        if not isinstance(self.extractor, HuggingFaceMixin):  # for typing
            raise TypeError(_PCA_TYPE_ERROR)
        basefolder = Path(self.extractor.infra.folder)
        # uid-keyed (events + extractor): retries reuse it, other models can't rmtree it
        uid_folder = self.extractor.infra.uid_folder()
        staging = basefolder / f"HF-PCA-tmp-{self._uid},{uid_folder.name}"
        if not pca_events:
            logger.debug("In %r, all events for uid=%r are cached", self, self._uid)
            if self.use_tmp_cache:
                shutil.rmtree(staging, ignore_errors=True)  # kill leftover
            return  # all done

        # Note: all the PCA has to be done on prepare (in the main thread)
        # because it cannot be split and distributed onto many machines
        words = isinstance(self.extractor, HuggingFaceText)
        events = list(pca_events.values())
        feat_folder = staging if self.use_tmp_cache else basefolder
        feat = self.extractor.infra.clone_obj(**{"infra.folder": feat_folder})
        arrays: list[np.ndarray] = []
        try:
            feat.prepare(events)
            # kept as memmaps: may not fit in memory
            if words:  # rows are words: (n_words, *feature) per text
                arrays = list(feat._get_data(feat._texts(events)))
            else:  # one row per event
                arrays = [e[None] for e in feat._get_data(events)]
            pca_arrays = self._fit_transform(arrays)
        finally:
            # open fd + a peer's rmtree -> ".nfs*" ghost ("Device or resource busy")
            arrays.clear()
            del feat.infra._state.cache_dict
            del feat
        if not words:
            pca_arrays = [d[0] for d in pca_arrays]
        if len(events) != len(pca_arrays):
            raise RuntimeError("Something went wrong")
        # write to cache
        with self.infra.cache_dict.write() as w:
            for i_uid, d in zip(pca_events, pca_arrays):
                w[i_uid] = d
        # failures skip this: staging survives for the retry
        if self.use_tmp_cache:
            shutil.rmtree(staging, ignore_errors=True)
        logger.debug("%r.prepare finished with uid=%r", self, self._uid)

    def _fit_transform(self, arrays: list[np.ndarray]) -> list[np.ndarray]:
        """One PCA per layer (first feature axis, if several) on the rows of
        ``(n_rows, *feature)`` arrays, loading one layer at a time: returns one
        ``(n_rows, [n_layers,] n_components)`` array per input."""
        from sklearn.decomposition import PCA

        layered = arrays[0].ndim > 2
        bounds = np.cumsum([0] + [len(a) for a in arrays])
        n_rows = int(bounds[-1])
        n_features = int(np.prod(arrays[0].shape[2 if layered else 1 :]))
        dtype = arrays[0].dtype
        fit_rows: np.ndarray | None = None
        if self.max_fit_samples is not None and self.max_fit_samples < n_rows:
            rng = np.random.default_rng(0)
            fit_rows = np.sort(rng.choice(n_rows, self.max_fit_samples, replace=False))

        def read(array: np.ndarray, layer: int, rows: tp.Any = slice(None)) -> np.ndarray:
            data = np.asarray(array[rows, layer] if layered else array[rows])
            return data.reshape(len(data), -1)  # (n_rows, n_features)

        layers = []
        for k in range(arrays[0].shape[1] if layered else 1):
            pca = PCA(n_components=self.n_components, whiten=self.whiten, random_state=0)
            if fit_rows is None:
                data = np.empty((n_rows, n_features), dtype=dtype)
                for array, start in zip(arrays, bounds):
                    data[start : start + len(array)] = read(array, k)
                layers.append(pca.fit_transform(data))
            else:
                data = np.empty((len(fit_rows), n_features), dtype=dtype)
                owners = np.searchsorted(bounds, fit_rows, side="right") - 1
                for i in np.unique(owners):
                    mine = owners == i
                    data[mine] = read(arrays[i], k, fit_rows[mine] - bounds[i])
                pca.fit(data)
                layers.append(np.concatenate([pca.transform(read(a, k)) for a in arrays]))
            del data  # free memory before the next layer
        out = np.stack(layers, axis=1) if layered else layers[0]
        return [out[start:stop] for start, stop in zip(bounds[:-1], bounds[1:])]

    def _get_timed_arrays(
        self, events: list[_ev.Event], start: float, duration: float
    ) -> tp.Iterable[base.TimedArray]:
        uids = [self._to_uid(e) for e in events]
        feat = self.extractor
        if isinstance(feat, HuggingFaceText):  # each word fills its own time span
            texts = tp.cast(list[_ev.etypes.AlignedText], events)
            yield from feat._word_timed_arrays(
                texts, self._get_data(uids), start, duration
            )
            return
        if not isinstance(feat, HuggingFaceMixin):  # for typing
            raise TypeError(_PCA_TYPE_ERROR)
        for event, d in zip(events, self._get_data(uids)):
            if feat.cache_n_layers is not None:
                d = feat._aggregate_layers(d)
            yield base.TimedArray(
                data=d, frequency=0, start=event.start, duration=event.duration
            )


class CroppedExtractor(base.BaseExtractor):  # can be static or not
    """Crop a extractor to a given offset and duration.

    Parameters
    ----------
    extractor: BaseExtractor
        The extractor to crop.
    offset: float
        The offset (in seconds) from the start of the event to begin the crop.
    duration: PositiveFloat | None
        The duration (in seconds) of the crop. If None, the crop extends to the end of the event.
    frequency: float | Literal["native"]
        Mirrors the wrapped extractor's frequency (set in ``model_post_init``).
        Defaults to "native"; may be a float for static extractors. Never used
    """

    event_types: str | tuple[str, ...] = "Event"
    extractor: base.BaseExtractor
    offset: float = 0
    duration: pydantic.PositiveFloat | None = None
    # Mirrors the wrapped extractor's frequency in ``model_post_init`` (can be
    # a float for static extractors), so the annotation must permit floats too
    # for the dump/validate round-trip in ``infra.clone_obj`` to succeed.
    frequency: float | tp.Literal["native"] = "native"  # type: ignore

    def _is_static(self) -> bool:
        return self.extractor._is_static()

    def model_post_init(self, log__: tp.Any) -> None:
        self.event_types = self.extractor.event_types
        self.frequency = self.extractor.frequency  # type: ignore
        super().model_post_init(log__)

    def extract(
        self,
        events: tp.Any,
        start: float,
        duration: float,
        trigger: Event | pd.Series | dict | None = None,
    ) -> dict[str, torch.Tensor]:
        if self.duration is not None and (self.duration > duration - self.offset):
            msg = f"Crop duration ({self.duration}) cannot be greater than "
            msg += "segment duration minus offset ({duration} - {self.offset})"
            raise ValueError(msg)
        elif self.offset >= duration:
            msg = f"Crop offset ({self.offset}) must be less than event duration ({duration})"
            raise ValueError(msg)

        duration_ = duration - self.offset if self.duration is None else self.duration
        return self.extractor.extract(events, start + self.offset, duration_, trigger)

    def prepare(self, obj: tp.Any) -> None:
        self.extractor.prepare(obj)


class ToStatic(base.BaseExtractor):
    """
    Crop a extractor by a given offset and duration.

    Parameters
    ----------
    extractor: BaseExtractor
        The extractor to crop.
    """

    extractor: base.BaseExtractor
    event_types: str | tuple[str, ...] = "Event"
    frequency: float = 0.0
    aggregation: tp.Literal["trigger"] = "trigger"

    def _is_static(self) -> bool:
        return True

    def model_post_init(self, context: tp.Any) -> None:
        if self.frequency != 0:
            name = self.__class__.__name__
            raise ValueError(f"{name}.frequency must be 0")
        if self.extractor.frequency == 0:
            msg = "ToStatic cannot wrap an extractor with no time axis (frequency=0)."
            raise ValueError(msg)
        if self.extractor.aggregation != "single":
            raise NotImplementedError(
                f"ToStatic only accept extractor with `single` aggregation, got {self.extractor.aggregation}"
            )
        self.event_types = self.extractor.event_types
        super().model_post_init(context)

    def extract(
        self,
        events: tp.Any,
        start: float,
        duration: float,
        trigger: Event | pd.Series | dict | None = None,
    ) -> dict[str, torch.Tensor]:
        if not isinstance(trigger, Event):
            triggers = extract_events(trigger)
            if len(triggers) != 1:
                msg = f"trigger must be a single event, got {len(triggers)} from {trigger!r}"
                raise RuntimeError(msg)
            trigger = triggers[0]

        if trigger.start < start or trigger.start > start + duration:
            msg = (
                f"trigger {trigger.start} outside segment [{start}, {start + duration}]."
            )
            raise RuntimeError(msg)

        out = self.extractor(events, trigger.start, 0, None)
        if out.shape[-1] != 1:
            msg = "something went wrong, the extractor output should have 1 time sample"
            raise RuntimeError(msg)
        return {"": out[..., 0]}

    def prepare(self, obj: tp.Any) -> None:
        self.extractor.prepare(obj)

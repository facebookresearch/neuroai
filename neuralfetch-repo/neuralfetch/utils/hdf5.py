# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from collections.abc import Sequence
from pathlib import Path

import h5py
import mne
import numpy as np
from mne._fiff.utils import _mult_cal_one  # type: ignore[import-untyped]
from mne.io.constants import FIFF

__all__ = ["H5Raw"]


class H5Raw(mne.io.BaseRaw):
    """Lazy :class:`mne.io.Raw` over an HDF5 signal, reading requested samples only.

    For recordings too large to materialize as an :class:`mne.io.RawArray`. The
    signal may be laid out either as one 2-D dataset spanning every channel, or
    as one 1-D dataset per channel; the latter is read for the requested
    channels alone.

    Parameters
    ----------
    path : Path
        HDF5 file holding the signal.
    info : mne.Info
        Channel metadata, describing the dataset's channels in their on-disk
        order.
    dataset : str | Sequence[str]
        Name of the 2-D dataset holding every channel, or one 1-D dataset name
        per channel.
    time_axis : int
        Axis of a 2-D ``dataset`` running over time. Ignored for per-channel
        datasets.
    window : tuple[int, int], optional
        The stretch of the dataset to expose, as ``(first_sample, n_samples)``,
        for deposits concatenating several recordings into one dataset (trial
        cut-outs, say). Default: the whole dataset.
    cal : float
        Factor from the stored unit to volts, applied to the volt-measuring
        channels of ``info``.
    fill_nan : bool
        Replace non-finite samples with zero on read, e.g. for recording gaps
        stored as NaN.
    block_samples : int
        Samples per HDF5 read, capping what a preload adds above its result.
    stored_dtype : str, optional
        For reading only: the type that the bytes of a 2-D ``dataset`` really are, where
        the file declares another one (e.g. ``"<i2"`` voltages declared as float64). Its
        rows, over time, are read as consecutive samples of the channels of ``info``,
        which ``window`` and ``block_samples`` count.
    orig_format : str
        Precision of the stored signal, as reported by :attr:`mne.io.Raw.orig_format`.
    verbose : bool | str | int | None
        Verbosity level, passed to :class:`mne.io.BaseRaw`.
    """

    def __init__(
        self,
        path: Path,
        info: mne.Info,
        dataset: str | Sequence[str],
        *,
        time_axis: int = 0,
        window: tuple[int, int] | None = None,
        cal: float = 1.0,
        fill_nan: bool = False,
        block_samples: int = 1 << 21,
        stored_dtype: str | None = None,
        orig_format: str = "single",
        verbose: bool | str | int | None = None,
    ) -> None:
        if time_axis not in (0, 1):
            raise ValueError(f"time_axis={time_axis}: expected 0 (rows) or 1 (columns)")
        datasets: str | list[str] = dataset if isinstance(dataset, str) else list(dataset)
        if stored_dtype is not None and (time_axis or not isinstance(datasets, str)):
            raise ValueError("stored_dtype needs one 2-D dataset with time_axis=0")
        samples_per_row = 1
        with h5py.File(path, "r") as h5:
            if isinstance(datasets, str):
                shape = h5[datasets].shape
                if len(shape) != 2:
                    raise ValueError(
                        f"{path}: dataset '{datasets}' has shape {shape}; a lone "
                        "dataset must be 2-D, else pass one name per channel"
                    )
                n_samples, n_channels = shape[time_axis], shape[1 - time_axis]
                if stored_dtype is not None:
                    row = h5[datasets].dtype.itemsize * n_channels
                    sample = np.dtype(stored_dtype).itemsize * info["nchan"]
                    samples_per_row, rest = divmod(row, sample)
                    if rest or not samples_per_row:
                        raise ValueError(
                            f"{path}: rows of {row} bytes do not hold whole samples of "
                            f"{info['nchan']} {stored_dtype} channels"
                        )
                    n_samples, n_channels = n_samples * samples_per_row, info["nchan"]
            else:
                if not datasets:
                    raise ValueError(f"{path}: no dataset names given")
                shapes = {h5[name].shape for name in datasets}
                if len(shapes) != 1 or len(next(iter(shapes))) != 1:
                    raise ValueError(
                        f"{path}: per-channel datasets must be 1-D and of equal "
                        f"length, got shapes {sorted(shapes)}"
                    )
                n_samples, n_channels = next(iter(shapes))[0], len(datasets)
        if n_channels != info["nchan"]:
            raise ValueError(
                f"{path}: {n_channels} channels on disk against {info['nchan']} in "
                "`info`; `info` must describe the dataset's channels, in order"
            )
        offset, n_output = (0, n_samples) if window is None else window
        if offset < 0 or n_output <= 0 or offset + n_output > n_samples:
            raise ValueError(
                f"{path}: window {window} falls outside the dataset's {n_samples} "
                "samples; expected (first_sample, n_samples) within it"
            )
        # must precede super().__init__, which folds range*cal into self._cals
        for chan in info["chs"]:
            if chan["unit"] == FIFF.FIFF_UNIT_V:
                chan["cal"] = cal
        super().__init__(
            info=info,
            preload=False,
            first_samps=(0,),
            last_samps=(n_output - 1,),
            filenames=(Path(path),),
            raw_extras=(
                {
                    "datasets": datasets,
                    "time_axis": time_axis,
                    "fill_nan": fill_nan,
                    "block_samples": block_samples,
                    "offset": offset,
                    "stored_dtype": stored_dtype,
                    "samples_per_row": samples_per_row,
                },
            ),
            orig_format=orig_format,
            verbose=verbose,
        )

    def _read_segment_file(
        self,
        data: np.ndarray,
        idx: np.ndarray | slice,
        fi: int,
        start: int,
        stop: int,
        cals: np.ndarray,
        mult: np.ndarray | None,
    ) -> None:
        # `self` is mne's _ReadSegmentFileProtector: only _raw_extras/filenames resolve
        extras = self._raw_extras[fi]
        datasets = tp.cast(str | list[str], extras["datasets"])
        time_axis = tp.cast(int, extras["time_axis"])
        fill_nan = tp.cast(bool, extras["fill_nan"])
        block_samples = tp.cast(int, extras["block_samples"])
        stored_dtype = tp.cast(str | None, extras["stored_dtype"])
        per_row = tp.cast(int, extras["samples_per_row"])
        picks: list[int] = []
        if not isinstance(datasets, str):
            picks = (
                list(range(*idx.indices(len(datasets))))
                if isinstance(idx, slice)
                else np.asarray(idx, dtype=int).tolist()
            )
        offset = tp.cast(int, extras["offset"])
        with h5py.File(self.filenames[fi], "r") as h5:
            for lo in range(start, stop, block_samples):
                hi = min(lo + block_samples, stop)
                at, to = offset + lo, offset + hi
                if stored_dtype is not None:
                    first = at // per_row
                    rows = h5[datasets][first : -(-to // per_row)]
                    samples = rows.view(stored_dtype).reshape(len(rows) * per_row, -1)
                    block = samples[at - first * per_row : to - first * per_row].T
                    block_idx = idx
                elif isinstance(datasets, str):
                    signal = h5[datasets]
                    block = signal[at:to].T if time_axis == 0 else signal[:, at:to]
                    block_idx = idx
                else:
                    block = np.empty((len(picks), hi - lo), dtype=data.dtype)
                    for row, pick in enumerate(picks):
                        block[row] = h5[datasets[pick]][at:to]
                    block_idx = slice(None)
                if fill_nan:
                    block = np.nan_to_num(block, copy=False, posinf=0.0, neginf=0.0)
                _mult_cal_one(
                    data[:, lo - start : hi - start], block, block_idx, cals, mult
                )

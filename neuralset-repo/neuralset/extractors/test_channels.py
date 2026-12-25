# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import types
import typing as tp
from pathlib import Path
from unittest import mock

import mne
import numpy as np
import pytest
import scipy.signal
import torch
from exca.cachedict import DumpContext
from mne._fiff.tag import (  # type: ignore[import-untyped]
    _coil_trans_to_loc,
    _loc_to_coil_trans,
)

import neuralset as ns
from neuralset.events import etypes
from neuralset.extractors.channels import (
    FnirsChannelFeatures,
    _landmark_head_trans,
    _lateral_labels,
    _parse_ch_regions,
    _parse_ch_types_unknown,
    fsaverage_head_to_mni,
    fsaverage_scalp,
)
from neuralset.extractors.neuro import (
    ChannelOrder,
    MneTimedArray,
)


@pytest.mark.parametrize("normalize", ["min_max", "center_and_scale", None])
@pytest.mark.parametrize(
    "study, extractor, kwargs, n_spatial_dims",
    [
        ("Test2023Meg", "MegExtractor", {"offset": 1, "picks": "all"}, 3),
        ("Test2024Eeg", "EegExtractor", {}, 2),
        ("Test2024Eeg", "EegExtractor", {}, 3),
        ("Test2025Ieeg", "IeegExtractor", {}, 3),
    ],
)
def test_channel_positions(
    test_data_path: Path,
    study: str,
    extractor: str,
    kwargs: dict[str, tp.Any],
    n_spatial_dims: tp.Literal[2, 3],
    normalize: tp.Any,
) -> None:
    events = ns.Study(name=study, path=test_data_path, query="timeline_index<1").run()
    neuro = getattr(ns.extractors, extractor)(**kwargs)
    neuro.prepare(events)
    ch_pos = ns.extractors.ChannelPositions(
        neuro=neuro,
        layout_or_montage_name="EEG1005" if n_spatial_dims == 2 else None,
        n_spatial_dims=n_spatial_dims,
        normalize=normalize,
    )
    ch_pos.prepare(events)
    event = ns.events.Event.from_dict(events[events.type == neuro.event_types].iloc[0])
    ch_names = next(neuro._get_data([event])).ch_names
    positions = ch_pos(event, start=0.0, duration=1.0)
    assert positions.shape == (len(ch_names), n_spatial_dims)
    assert (positions[ch_names.index("INVALID_CHANNEL")] == ch_pos.INVALID_VALUE).all()


def test_channel_positions_build() -> None:
    eeg, meg = ns.extractors.EegExtractor(), ns.extractors.MegExtractor()
    config = ns.extractors.ChannelPositions(layout_or_montage_name="EEG1005")
    bound = ns.extractors.ChannelPositions(neuro=eeg, layout_or_montage_name="EEG1005")
    assert config.build(eeg).model_dump() == bound.model_dump()
    with_ref = ns.extractors.ChannelPositions(include_ref_eeg=True, n_spatial_dims=3)
    assert not with_ref.build(meg).include_ref_eeg, "no reference electrode in MEG"
    with pytest.raises(ValueError, match="must match neuro.event_types=Eeg"):
        ns.extractors.ChannelPositions(neuro=eeg, event_types="Meg")
    with pytest.raises(ValueError, match="Eeg and Ieeg"):
        ns.extractors.ChannelPositions(neuro=meg, include_ref_eeg=True)
    with pytest.raises(NotImplementedError, match="n_spatial_dims=2 is not supported"):
        ns.extractors.ChannelPositions(neuro=meg, n_spatial_dims=2)


def test_channel_positions_per_recording_across_channel_sets() -> None:
    first_ch_names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4"]
    second_ch_names = ["P3", "P4", "O1", "O2", "F7", "F8", "T7", "T8"]
    eeg = ns.extractors.EegExtractor(channel_order="per_recording")
    eeg._update_channels(first_ch_names)
    eeg._update_channels(second_ch_names)

    info = mne.create_info(second_ch_names, sfreq=100.0, ch_types="eeg")
    raw = mne.io.RawArray(np.zeros((len(second_ch_names), 10)), info, verbose=False)
    ch_pos = {name: np.array([i, i + 1, i + 2]) for i, name in enumerate(second_ch_names)}
    raw.set_montage(mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head"))
    ta = MneTimedArray.from_native(raw)
    positions_extractor = ns.extractors.ChannelPositions(
        neuro=eeg,
        layout_or_montage_name=None,
        n_spatial_dims=3,
        normalize=None,
    )

    positions = positions_extractor._compute_positions(ta)
    assert positions.shape == (len(second_ch_names), 3)


def test_per_channel_statics_cache_ignores_channel_map(
    test_data_path: Path, tmp_path: Path
) -> None:
    infra: tp.Any = {"folder": tmp_path}
    configs: list[tp.Any] = [
        ns.extractors.ChannelPositions(n_spatial_dims=3, normalize=None, infra=infra),
        ns.extractors.ChannelType(infra=infra),
        ns.extractors.ChannelRegions(infra=infra),
        ns.extractors.ChannelSpectra(nperseg=[10], bins=[(0, 3)], infra=infra),
    ]
    for config in configs:
        slots = []
        for query in ("subject_index<2", "subject_index==1"):
            events = ns.Study(name="Test2025Ieeg", path=test_data_path, query=query).run()
            event = ns.events.Event.from_dict(events[events.type == "Ieeg"].iloc[-1])
            assert isinstance(event, etypes.Ieeg)
            ieeg = ns.extractors.IeegExtractor(frequency=50.0)
            extractor = config.build(ieeg)
            extractor.prepare(events)
            out = extractor(event, start=0.0, duration=1.0)
            assert out.shape[0] == len(ieeg._channels), "stale slots from the cache"
            ch_names = next(ieeg._get_data([event])).ch_names
            slots.append(out[ieeg._get_channels(ch_names)])
        torch.testing.assert_close(*slots)


# 300 samples: blocks of one channel of the 200-sample crops, gathered from time slices
@pytest.mark.parametrize("read_samples", [2**28, 300])
def test_channel_spectra(
    test_data_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    read_samples: int,
) -> None:
    monkeypatch.setattr(ns.extractors.ChannelSpectra, "_READ_SAMPLES", read_samples)
    events = ns.Study(name="Test2025Ieeg", path=test_data_path).run()
    row = events[events.type == "Ieeg"].iloc[0].to_dict()
    # two trials of one file, each with its own statistics
    crops = [
        ns.events.Event.from_dict({**row, "offset": t, "duration": 4.0}) for t in (0, 4)
    ]
    infra: tp.Any = {"folder": tmp_path}  # cached time-first: channels not contiguous
    ieeg = ns.extractors.IeegExtractor(frequency=50.0, infra=infra)
    spectra = ns.extractors.ChannelSpectra(nperseg=[10], bins=[(0, 3)]).build(ieeg)
    spectra.prepare(crops)
    for crop in crops:
        assert isinstance(crop, etypes.Ieeg)
        ta = next(ieeg._get_data([crop]))
        rows = spectra(crop, start=crop.start, duration=1.0)
        signal = np.asarray(ta.data, dtype=np.float64)
        stft = scipy.signal.stft(
            signal, nperseg=10, noverlap=0, boundary=None, padded=False
        )
        magnitude = np.abs(stft[2][:, :4])  # (channels, freqs, frames)
        expected = np.stack([magnitude.mean(-1), magnitude.std(-1)], axis=1)
        channels = ieeg._get_channels(ta.ch_names)
        # float32 FFTs: errors scale with each frame's largest component
        atol = 1e-6 * np.abs(expected).max()
        np.testing.assert_allclose(rows[channels].numpy(), expected, rtol=1e-5, atol=atol)


def test_channel_spectra_cached_per_crop(test_data_path: Path, tmp_path: Path) -> None:
    events = ns.Study(name="Test2025Ieeg", path=test_data_path).run()
    row = events[events.type == "Ieeg"].iloc[0].to_dict()
    crops = [
        ns.events.Event.from_dict({**row, "offset": t, "duration": 4.0}) for t in (0, 4)
    ]
    infra: tp.Any = {"folder": tmp_path}
    ieeg_infra: tp.Any = {"folder": tmp_path / "x"}
    ieeg = ns.extractors.IeegExtractor(frequency=50.0, infra=ieeg_infra)
    # the montage is the file's, the statistics each trial's
    for extractor, n_items in [
        (ns.extractors.ChannelType(infra=infra), 1),
        (ns.extractors.ChannelSpectra(nperseg=[10], bins=[(0, 3)], infra=infra), 2),
    ]:
        built = extractor.build(ieeg)
        built.prepare(crops)
        items = list(built.infra.cache_dict.values())
        assert len(items) == n_items, type(extractor).__name__
    assert not torch.equal(*items), "each trial its own statistics"


def test_channel_spectra_frames_match_mapa_frontend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mapa = pytest.importorskip("braindecode.models.mapa")
    torchaudio = pytest.importorskip("torchaudio")
    # MAPA spectrogram (normalization="none"): 2048 Hz, centered 64-sample hops, unscaled
    config: dict[str, tp.Any] = dict(
        sample_rate=2048.0,
        nperseg=[1024, 256, 128],
        bins=[(1, 7), (2, 7), (4, 10)],
        hop=64,
        center=True,
        scaling="none",
        statistic="median_mad",
    )
    bands = [(n_fft, k0, k1) for _, n_fft, k0, k1, _ in mapa._BANDS]
    assert bands == [(n, *b) for n, b in zip(config["nperseg"], config["bins"])]
    # chunked reads and FFTs
    monkeypatch.setattr(ns.extractors.ChannelSpectra, "_READ_SAMPLES", 100_000)
    monkeypatch.setattr(ns.extractors.ChannelSpectra, "_FFT_FRAMES", 1000)
    rng = np.random.default_rng(0)
    frequency, n_times = 500.0, 180 * 500  # 3 minutes at MAPA's cache rate
    t = np.arange(n_times) / frequency
    signal = 1e-5 * rng.standard_normal((3, n_times)) + 3e-5 * np.sin(2 * np.pi * 9 * t)
    signal[2] = 0  # flat: its scale stays 0
    spectra = ns.extractors.ChannelSpectra(**config)
    recording: tp.Any = types.SimpleNamespace(data=signal, frequency=frequency)
    rows = spectra._per_recording(tp.cast(tp.Any, None), recording)

    resample = torchaudio.transforms.Resample(500, 2048, dtype=torch.float64)
    x = resample(torch.from_numpy(signal))  # as MAPA, in float64
    frontend = mapa._SpectrogramFrontend(normalization="none")
    expected = torch.cat(frontend._stft_bands(x[None].float()), dim=2)[0]
    n_frames = expected.shape[-1]  # MAPA keeps whole slow-band tokens: a few less
    mags = []
    for nperseg, (first, last) in zip(config["nperseg"], config["bins"]):
        mag = spectra._magnitudes(x[0], nperseg)[:, first : last + 1]
        mags.append(mag)
    torch.testing.assert_close(
        torch.cat(mags, dim=1)[:n_frames].T, expected[0].double(), rtol=1e-4, atol=1e-9
    )
    median = torch.cat(mags, dim=1).median(dim=0).values
    sigma = 1.4826 * (torch.cat(mags, dim=1) - median).abs().median(dim=0).values
    assert rows.shape == (3, 2, 20)
    torch.testing.assert_close(rows[0], torch.stack([median, sigma]).float())
    assert not rows[2, 1].any(), "a flat channel's scale is kept, not set to 1"


@pytest.mark.parametrize("channel_order", ["unique", "per_recording"])
def test_channel_type_pads_to_channel_map(
    channel_order: ChannelOrder, test_data_path: Path
) -> None:
    events = ns.Study(
        name="Test2025Ieeg", path=test_data_path, query="subject_index<2"
    ).run()
    ieeg = ns.extractors.IeegExtractor(frequency=50.0, channel_order=channel_order)
    ch_type = ns.extractors.ChannelType().build(ieeg)
    assert ch_type.event_types == "Ieeg", "unbound, it reads every raw modality"
    ch_type.prepare(events)
    seeg, ecog = (ch_type.CH_TYPES.index(name) for name in ("seeg", "ecog"))

    rows = events[events.type == "Ieeg"].iterrows()
    samples = [
        ch_type(ns.events.Event.from_dict(r), start=0.0, duration=1.0) for _, r in rows
    ]
    batch = ch_type.collate({"": samples})[""]
    counts = sorted(
        (int((types == seeg).sum()), int((types == ecog).sum())) for types in batch
    )

    assert batch.shape == (2, 61 if channel_order == "unique" else 51)
    assert counts == [(5, 6), (25, 26)], "each recording's own rows"
    assert int((batch == ch_type.INVALID_VALUE).sum()) == batch.numel() - 62


def test_channel_regions(test_data_path: Path, caplog) -> None:
    atlas = ns.extractors.ChannelRegions().atlas
    assert (atlas.index("ctx-lh-insula"), atlas.index("Left-Hippocampus")) == (31, 72), (
        "a moved label remaps every region embedding a model learned"
    )
    assert set(atlas) <= set(mne.read_freesurfer_lut()[0]), "not a FreeSurfer label"
    with pytest.raises(ValueError, match="distinct, non-empty labels"):
        ns.extractors.ChannelRegions(atlas=["insula", "insula"])
    assert _parse_ch_regions("resting state, eyes open") == {}
    with pytest.raises(ValueError, match="expected a {channel: label} dict"):
        _parse_ch_regions(json.dumps({"ch_regions": ["insula"]}))

    events = ns.Study(
        name="Test2025Ieeg", path=test_data_path, query="subject_index<1"
    ).run()
    event = ns.events.Event.from_dict(events[events.type == "Ieeg"].iloc[0])
    assert isinstance(event, etypes.Ieeg)
    labels = _parse_ch_regions(event.read().info["description"])
    pair = ("electrode-0-0", "electrode-0-1")
    bipolar = ns.extractors.BipolarReference(anodes=[pair[0]], cathodes=[pair[1]])
    anodes = {"-".join(pair): pair[0]}
    for reference in (None, bipolar):
        ieeg = ns.extractors.IeegExtractor(frequency=50.0, reference=reference)
        regions = ns.extractors.ChannelRegions().build(ieeg)
        regions.prepare(events)
        codes = regions(event, start=0.0, duration=1.0)
        ch_names = next(ieeg._get_data([event])).ch_names
        expected = [
            atlas.index(labels[anodes.get(ch, ch)])
            if anodes.get(ch, ch) in labels
            else regions.INVALID_VALUE
            for ch in ch_names
        ]
        assert codes.shape[-1] == regions.MAX_CODES
        assert codes[ieeg._get_channels(ch_names), 0].tolist() == expected
        assert (codes[:, 1] == regions.INVALID_VALUE).all(), "no hemisphere-less label"

    with pytest.raises(ValueError, match="missing from the atlas"):
        ns.extractors.ChannelRegions(atlas=["insula"]).build(ieeg).prepare(events)
    eeg_events = ns.Study(
        name="Test2024Eeg", path=test_data_path, query="timeline_index<1"
    ).run()
    unlabelled = ns.extractors.ChannelRegions().build(ns.extractors.EegExtractor())
    unlabelled.prepare(eeg_events)
    assert "No channel of" in caplog.text
    eeg_event = ns.events.Event.from_dict(eeg_events[eeg_events.type == "Eeg"].iloc[0])
    codes = unlabelled(eeg_event, start=0.0, duration=1.0)
    assert (codes == unlabelled.INVALID_VALUE).all()


def _eeg(*ch_names: str) -> MneTimedArray:
    info = mne.create_info(list(ch_names), sfreq=120.0, ch_types="eeg")
    raw = mne.io.RawArray(np.random.rand(len(ch_names), 3600), info, verbose=False)
    return MneTimedArray.from_native(raw)


def test_channel_positions_include_ref() -> None:
    ta = _eeg("Fp1-Fp2", "Fp2-T8", "This is not a channel name", "Oz")
    eeg = ns.extractors.EegExtractor()
    ch_pos = ns.extractors.ChannelPositions(
        neuro=eeg, layout_or_montage_name="EEG1005", include_ref_eeg=True
    )
    positions = ch_pos._compute_positions(ta)
    assert positions.shape == (4, 4)
    msg = "Oz, not bipolar, must have no reference position"
    assert (positions[-1, -2:] == ch_pos.INVALID_VALUE).all(), msg
    no_layout = ns.extractors.ChannelPositions(
        neuro=eeg, layout_or_montage_name=None, include_ref_eeg=True
    )
    with pytest.raises(ValueError, match="No valid layout found."):
        no_layout._compute_positions(ta)


def test_channel_positions_of_unknown_channels(caplog) -> None:
    ta = _eeg("Cz-Fz", *(str(i) for i in range(1, 11)))
    eeg = ns.extractors.EegExtractor()
    ch_pos = ns.extractors.ChannelPositions(neuro=eeg, layout_or_montage_name="EEG1005")
    ch_pos._compute_positions(ta)
    assert "Fewer than 10% of the channels have valid positions" in caplog.text
    zeroed = ns.extractors.ChannelPositions(
        neuro=eeg, layout_or_montage_name="EEG1005", normalize=None, zero_unknown=True
    )._compute_positions(ta)
    assert (zeroed[0] != 0).any() and (zeroed[1:] == 0).all(), "only Cz is known"


def test_channel_positions_include_optodes() -> None:
    ch_names = [f"S{i}_D1 {chromo}" for i in (1, 2, 3) for chromo in ("hbo", "hbr")]
    info = mne.create_info(ch_names, sfreq=10.0, ch_types=["hbo", "hbr"] * 3)
    optodes = np.array([[0.03, 0.0, 0.0, 0.0, 0.0, 0.0]] * 4 + [[np.nan] * 6] * 2)
    for ch, loc in zip(info["chs"], optodes):
        ch["loc"][3:9] = loc
    ta = MneTimedArray.from_native(mne.io.RawArray(np.random.rand(6, 100), info))
    ch_pos = ns.extractors.ChannelPositions(
        neuro=ns.extractors.FnirsExtractor(),
        n_spatial_dims=3,
        normalize=None,
        include_optodes=True,
    )
    positions = ch_pos._compute_positions(ta).numpy()
    np.testing.assert_allclose(positions[:4], optodes[:4])  # detector at origin kept
    assert (positions[4:] == ch_pos.INVALID_VALUE).all()
    with pytest.raises(ValueError, match="include_optodes"):
        ns.extractors.ChannelPositions(neuro=ch_pos.neuro, include_optodes=True)


def test_channel_positions_center_on_montage() -> None:
    names = [f"S{i}_D1 {chromo}" for i in (1, 2) for chromo in ("hbo", "hbr")]
    info = mne.create_info(names, sfreq=10.0, ch_types=["hbo", "hbr"] * 2)
    for ch, x in zip(info["chs"], (0.01, 0.01, 0.05, 0.05)):
        ch["loc"][3:9] = [x, 0.0, 0.0, 0.0, 0.0, 0.0]  # source at x, detector at 0
    raw = mne.io.RawArray(np.random.rand(4, 100), info)
    raw.info["bads"] = names[2:]  # a bad channel still belongs to the montage
    ta = MneTimedArray.from_native(raw.copy().pick(names[:2]))  # S2 dropped
    ch_pos = ns.extractors.ChannelPositions(
        neuro=ns.extractors.FnirsExtractor(),
        n_spatial_dims=3,
        normalize=None,
        include_optodes=True,
        center_on_montage=True,
    )
    positions = ch_pos._per_recording(mock.Mock(read=lambda: raw), ta).numpy()
    # the mean optode of the file, S2 included: x = (0.01 + 0.05 + 0 + 0) / 4
    np.testing.assert_allclose(positions[:, [0, 3]], [[-0.005, -0.015]] * 2, atol=1e-7)


def test_channel_positions_on_a_line() -> None:
    eeg = ns.extractors.EegExtractor()
    ch_pos = ns.extractors.ChannelPositions(neuro=eeg, layout_or_montage_name="EEG1005")
    assert (ch_pos._compute_positions(_eeg("Fpz", "Cz", "Pz"))[:, 0] == 0.0).all()


@pytest.mark.parametrize("montage_name", ["standard_1020", "standard_1005", "biosemi128"])
def test_channel_positions_head_frame(montage_name: str) -> None:
    montage = mne.channels.make_standard_montage(montage_name)
    ch_names = list(montage.get_positions()["ch_pos"].keys())[:8]
    sfreq = 128.0
    data = np.zeros((len(ch_names), int(sfreq)))
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_montage(montage_name, verbose=False)

    ta = MneTimedArray.from_native(raw)

    eeg = ns.extractors.EegExtractor()

    named = ns.extractors.ChannelPositions(
        neuro=eeg,
        layout_or_montage_name=montage_name,
        n_spatial_dims=3,
        normalize=None,
    )
    pos_named = named._get_montage_positions(ta)

    fallback = ns.extractors.ChannelPositions(
        neuro=eeg,
        layout_or_montage_name=None,
        n_spatial_dims=3,
        normalize=None,
    )
    pos_fallback = fallback._get_montage_positions(ta)

    common = sorted(set(pos_named) & set(pos_fallback))
    assert len(common) == len(ch_names)
    for name in common:
        np.testing.assert_allclose(
            pos_named[name],
            pos_fallback[name],
            atol=1e-10,
            err_msg=f"Head-frame mismatch for {name} with montage {montage_name}",
        )


@pytest.mark.parametrize("montage_name", ["colin27_1020", "colin27_1005"])
@pytest.mark.parametrize("named", [True, False])
def test_channel_positions_mni_frame(montage_name: str, named: bool) -> None:
    montage = mne.channels.make_standard_montage(montage_name)
    assert montage.get_positions()["coord_frame"] == "mri"
    ch_pos = montage.get_positions()["ch_pos"]
    ch_names = ["Fpz", "Cz", "Oz", "T7", "T8"]
    info = mne.create_info(ch_names, sfreq=128.0, ch_types="eeg")
    raw = mne.io.RawArray(np.zeros((len(ch_names), 128)), info, verbose=False)
    raw.set_montage(montage_name, verbose=False)
    positions = ns.extractors.ChannelPositions(
        neuro=ns.extractors.EegExtractor(),
        layout_or_montage_name=montage_name if named else None,
        n_spatial_dims=3,
        normalize=None,
        coord_frame="mni",
    )._compute_positions(MneTimedArray.from_native(raw))
    np.testing.assert_allclose(positions, [ch_pos[n] for n in ch_names], atol=1e-6)


def test_channel_positions_unknown_recordings() -> None:
    info = mne.create_info(["Fp1", "Cz"], sfreq=128.0, ch_types="eeg")
    raw = mne.io.RawArray(np.zeros((2, 128)), info, verbose=False)
    ta = MneTimedArray.from_native(raw)  # no channel position
    kwargs: dict[str, tp.Any] = dict(
        neuro=ns.extractors.EegExtractor(),
        n_spatial_dims=3,
        normalize=None,
        coord_frame="mni",
    )
    invalid = ns.extractors.ChannelPositions.INVALID_VALUE
    default = ns.extractors.ChannelPositions(**kwargs)._compute_positions(ta)
    assert (default == invalid).all(), "unknown recordings read as padding channels"
    unknown = ns.extractors.ChannelPositions(unknown_recordings=True, **kwargs)
    torch.testing.assert_close(unknown._compute_positions(ta), torch.zeros(2, 3))


def test_channel_positions_mni_frame_validation() -> None:
    with pytest.raises(ValueError, match="normalize=None"):
        ns.extractors.ChannelPositions(n_spatial_dims=3, coord_frame="mni")
    with pytest.raises(ValueError, match="n_spatial_dims=3"):
        ns.extractors.ChannelPositions(
            n_spatial_dims=2, normalize=None, coord_frame="mni"
        )
    with pytest.raises(ValueError, match="normalize=None"):  # center_and_scale default
        ns.extractors.MegChannelFeatures(coord_frame="mni")


def _meg_timed_array(dev_head_t: np.ndarray | None) -> tuple[MneTimedArray, np.ndarray]:
    """Two MEG sensors with a full loc, and a misc channel of unknown position."""
    ch_types = ["mag", "grad", "misc"]
    info = mne.create_info(["MEG 0111", "MEG 0112", "MISC 001"], 100.0, ch_types)
    locs = np.random.RandomState(0).randn(3, 12) * 0.05
    locs[2] = 0.0
    for ch, loc in zip(info["chs"], locs):
        ch["loc"][:] = loc
    if dev_head_t is not None:
        info["dev_head_t"] = mne.transforms.Transform("meg", "head", dev_head_t)
    raw = mne.io.RawArray(np.zeros((3, 10)), info, verbose=False)
    return MneTimedArray.from_native(raw), locs


def test_meg_channel_features(tmp_path: Path) -> None:
    trans = mne.transforms.rotation(x=0.3, y=-0.2, z=0.4) @ mne.transforms.translation(
        x=0.004, y=0.017, z=0.051
    )
    ta, locs = _meg_timed_array(trans)
    ctx = DumpContext(tmp_path)
    with ctx:
        dumped = ctx.dump_entry("meg", ta)
    ta = ctx.load(dumped["content"])
    np.testing.assert_allclose(ta.to_info()["dev_head_t"]["trans"], trans)

    head_locs = locs.copy()
    for i in range(2):
        head_locs[i] = _coil_trans_to_loc(trans @ _loc_to_coil_trans(locs[i]))
    # MNI: head-frame positions and orientations through fsaverage's head-to-MRI transform
    mni_locs = head_locs.copy()
    for i in range(2):
        mni_locs[i] = _coil_trans_to_loc(
            fsaverage_head_to_mni() @ _loc_to_coil_trans(head_locs[i])
        )
    frames: dict[tp.Literal["device", "head", "mni"], np.ndarray] = {
        "device": locs,
        "head": head_locs,
        "mni": mni_locs,
    }
    for coord_frame, expected in frames.items():
        kwargs: dict[str, tp.Any] = dict(
            neuro=ns.extractors.MegExtractor(), normalize=None, coord_frame=coord_frame
        )
        positions = ns.extractors.ChannelPositions(n_spatial_dims=3, **kwargs)
        np.testing.assert_allclose(
            positions._compute_positions(ta)[:2], expected[:2, :3], rtol=1e-6
        )
        extractor = ns.extractors.MegChannelFeatures(**kwargs)
        features = extractor._per_recording(mock.Mock(), ta)
        assert features.shape == (3, extractor.N_FEATURES)
        # position, mag coil normal ez or grad direction ex, then the coil one-hot
        np.testing.assert_allclose(
            features[:2, :6],
            np.c_[expected[:2, :3], [expected[0, 9:12], expected[1, 3:6]]],
            rtol=1e-6,
        )
        np.testing.assert_array_equal(features[:2, 6:], [[1, 0], [0, 1]])
        assert (features[2] == extractor.INVALID_VALUE).all()
    with pytest.raises(ValueError, match="min_max"):
        ns.extractors.MegChannelFeatures(normalize="min_max")


def test_meg_channel_features_coil_type() -> None:
    FIFF = mne.io.constants.FIFF
    coils = {  # MNE type, FIFF coil, magnetometer by coil type
        "MEG 0111": ("mag", FIFF.FIFFV_COIL_VV_MAG_T3, True),
        "MEG 0112": ("grad", FIFF.FIFFV_COIL_VV_PLANAR_T1, False),
        "MLC11": ("mag", FIFF.FIFFV_COIL_CTF_GRAD, False),
        "A1": ("mag", FIFF.FIFFV_COIL_MAGNES_MAG, True),
        "OPM1": ("mag", FIFF.FIFFV_COIL_QUSPIN_ZFOPM_MAG2, True),
    }
    info = mne.create_info(list(coils), 100.0, [t for t, _, _ in coils.values()])
    locs = np.random.default_rng(0).normal(size=(len(coils), 12)) / 10
    for ch, loc, (_, coil, _) in zip(info["chs"], locs, coils.values()):
        ch["loc"][:] = loc
        ch["coil_type"] = coil
    raw = mne.io.RawArray(np.zeros((len(coils), 10)), info, verbose=False)
    ta = MneTimedArray.from_native(raw)
    extractor = ns.extractors.MegChannelFeatures(
        neuro=ns.extractors.MegExtractor(),
        coord_frame="device",
        coil_class_source="coil_type",
    )
    expected = [is_mag for _, _, is_mag in coils.values()]
    assert (extractor._per_recording(mock.Mock(), ta)[:, 6] == 1).tolist() == expected
    del ta.header["ch_coil_types"]  # a cache written before the header kept them
    event = mock.Mock(read=mock.Mock(return_value=raw))
    assert (extractor._per_recording(event, ta)[:, 6] == 1).tolist() == expected


def test_meg_channel_features_without_dev_head_t(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("neuralset.utils.ISSUED_WARNINGS", set())
    ta, _ = _meg_timed_array(None)
    neuro = ns.extractors.MegExtractor()
    device = ns.extractors.MegChannelFeatures(neuro=neuro, coord_frame="device")
    head = ns.extractors.MegChannelFeatures(neuro=neuro)
    event = mock.Mock()
    expected = device._per_recording(event, ta)
    with pytest.warns(UserWarning, match="without dev_head_t"):
        torch.testing.assert_close(head._per_recording(event, ta), expected)
    # MNI: no position; unknown_recordings: 0 and the coil class, no direction
    monkeypatch.setattr("neuralset.utils.ISSUED_WARNINGS", set())
    kwargs: dict[str, tp.Any] = dict(neuro=neuro, normalize=None, coord_frame="mni")
    invalid = ns.extractors.MegChannelFeatures.INVALID_VALUE
    with pytest.warns(UserWarning, match="without dev_head_t"):
        features = ns.extractors.MegChannelFeatures(**kwargs)._per_recording(event, ta)
    assert (features == invalid).all()
    unknown = ns.extractors.MegChannelFeatures(unknown_recordings=True, **kwargs)
    features = unknown._per_recording(event, ta)
    np.testing.assert_array_equal(features[:2, :6], 0.0)
    np.testing.assert_array_equal(features[:2, 6:], [[1.0, 0.0], [0.0, 1.0]])
    assert (features[2] == invalid).all()  # misc channel: padding

    del ta.header["dev_head_t"]
    torch.testing.assert_close(device._per_recording(event, ta), expected)
    with pytest.raises(ValueError, match="no dev_head_t"):
        head._per_recording(event, ta)


def test_channel_regions_code_both_hemispheres_of_a_bare_label() -> None:
    regions = ns.extractors.ChannelRegions()
    atlas = regions.atlas

    assert _lateral_labels("ctx-insula") == ("ctx-lh-insula", "ctx-rh-insula")
    assert _lateral_labels("Hippocampus") == ("Left-Hippocampus", "Right-Hippocampus")
    assert regions._label_codes("Hippocampus") == [
        atlas.index("Left-Hippocampus"),
        atlas.index("Right-Hippocampus"),
    ]
    assert regions._label_codes("ctx-lh-insula") == [atlas.index("ctx-lh-insula")]
    assert regions._label_codes("not-a-region") == []


def test_parse_ch_types_unknown() -> None:
    assert _parse_ch_types_unknown(json.dumps({"ch_types_unknown": True}))
    assert not _parse_ch_types_unknown(json.dumps({"ch_regions": {}}))
    assert not _parse_ch_types_unknown("resting state")
    with pytest.raises(ValueError, match="expected a bool"):
        _parse_ch_types_unknown(json.dumps({"ch_types_unknown": "yes"}))


@pytest.mark.parametrize("unit", [1.0, 1e6])  # SNIRF landmarks read 1e6 x too large
@pytest.mark.parametrize("x", [1, -1])  # -1: a left-handed frame
def test_fnirs_landmarks_give_mni_positions(unit: float, x: int) -> None:
    nasion, lpa, rpa = np.array([[0, 0.1, 0], [-0.08 * x, 0, 0], [0.08 * x, 0, 0]]) * unit
    info = mne.create_info(["S1_D1 hbo"], 10.0, "hbo")
    montage = mne.channels.make_dig_montage(
        nasion=nasion, lpa=lpa, rpa=rpa, coord_frame="unknown"
    )
    with info._unlock():
        info["dig"] = montage.dig
    head = np.array([[0.0, 0.09, 0.05], [0.05, 0.0, 0.09]])

    event = mock.Mock(read=mock.Mock(return_value=mock.Mock(info=info)))
    mni = FnirsChannelFeatures._to_mni("landmarks", head * [x, 1, 1], event)

    expected = mne.transforms.apply_trans(fsaverage_head_to_mni(), head)
    np.testing.assert_allclose(mni, expected, atol=1e-6)


def test_fnirs_landmarks_in_another_unit_raise() -> None:
    dig = [{"ident": i, "kind": 1, "r": np.full(3, 0.3 * i)} for i in (1, 2, 3)]
    points = np.array([[0.0, 0.09, 0.05], [0.05, 0.0, 0.09]])
    with pytest.raises(ValueError, match="times the channel positions"):
        _landmark_head_trans(dig, points)
    with pytest.raises(ValueError, match="no nasion"):
        _landmark_head_trans(None, points)


def test_ieeg_and_fnirs_channel_features() -> None:
    unknown = ns.extractors.ChannelPositions.INVALID_VALUE
    points = fsaverage_scalp().data[[0, 5000]]

    def rows(extractor: ns.extractors.ChannelPositions, kind: str) -> np.ndarray:
        info = mne.create_info(["A1", "A2"], 10.0, kind)
        info["description"] = json.dumps({"ch_regions": {"A1": "ctx-lh-insula"}})
        for ch, point in zip(info["chs"], points):
            ch["loc"][:3] = point
        raw = mne.io.RawArray(np.zeros((2, 10)), info, verbose=False)
        event = mock.Mock(read=mock.Mock(return_value=raw), extra={"study": "S"})
        return extractor._per_recording(event, MneTimedArray.from_native(raw)).numpy()

    ieeg = ns.extractors.IeegChannelFeatures()
    seeg = ns.extractors.ChannelType.CH_TYPES.index("seeg")
    ids = [[ieeg.atlas.index("ctx-lh-insula"), unknown, seeg], [unknown, unknown, seeg]]
    np.testing.assert_allclose(rows(ieeg, "seeg"), np.c_[points, ids], rtol=1e-6)
    for frames, expected in (({"mni": ["S"]}, points), ({"mni": ["Other"]}, points * 0)):
        fnirs = FnirsChannelFeatures(frames=frames)  # type: ignore[arg-type]
        expected = np.c_[expected, np.full((2, 3), unknown)]
        np.testing.assert_allclose(rows(fnirs, "hbo"), expected, rtol=1e-6)
    with pytest.raises(ValueError, match="one position per channel"):
        FnirsChannelFeatures(include_optodes=True)


@pytest.mark.parametrize(
    "former, name",
    [
        ("MegChannelPositions", "MegChannelFeatures"),
        ("ChannelFeatures", "IeegChannelFeatures"),
    ],
)
def test_channel_features_load_from_their_former_names(former: str, name: str) -> None:
    extractor = ns.extractors.BaseExtractor(name=former)  # type: ignore[call-arg]
    assert isinstance(extractor, getattr(ns.extractors, name))

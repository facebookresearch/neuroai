# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import typing as tp
from pathlib import Path

import mne
import numpy as np
import pytest
import torch

import neuralset as ns
from neuralset.events import etypes
from neuralset.extractors.channels import _parse_ch_regions, fsaverage_head_to_mni
from neuralset.extractors.neuro import (
    ChannelOrder,
    MneTimedArray,
)


@pytest.mark.parametrize("n_spatial_dims", [3])
@pytest.mark.parametrize("normalize", ["min_max", "center_and_scale", None])
@pytest.mark.parametrize(
    "factor",
    [
        1.0,
        10.0,
    ],
)
def test_channel_positions_meg(
    test_data_path: Path, n_spatial_dims, normalize: tp.Any, factor: float
) -> None:
    # Create and prepare Meg extractors
    meg = ns.extractors.MegExtractor(offset=1, picks="all")
    events = ns.Study(
        name="Test2023Meg",
        path=test_data_path,
        query="timeline_index<1",
    ).run()
    meg.prepare(events)

    # Define and prepare channel positions extractor
    invalid_value = ns.extractors.ChannelPositions.INVALID_VALUE
    ch_pos = ns.extractors.ChannelPositions(
        neuro=meg,
        layout_or_montage_name=None,
        n_spatial_dims=n_spatial_dims,
        normalize=normalize,
    )
    ch_pos.prepare(events)

    event = ns.events.Event.from_dict(events[events.type == "Meg"].iloc[0])
    assert isinstance(event, etypes.Meg)
    ta = next(meg._get_data([event]))
    assert ta.header is not None
    ch_names = ta.header["ch_names"].split(",")
    positions = ch_pos(event, start=0.0, duration=1.0)
    assert positions.shape == (len(ch_names), n_spatial_dims)
    assert (positions[ch_names.index("INVALID_CHANNEL")] == invalid_value).all()


@pytest.mark.parametrize("n_spatial_dims", [2, 3])
@pytest.mark.parametrize("normalize", ["min_max", "center_and_scale", None])
def test_channel_positions_eeg(test_data_path: Path, n_spatial_dims, normalize) -> None:
    eeg = ns.extractors.EegExtractor()
    events = ns.Study(
        name="Test2024Eeg",
        path=test_data_path,
        query="timeline_index<1",
    ).run()
    eeg.prepare(events)

    # Define and prepare channel positions extractor
    invalid_value = ns.extractors.ChannelPositions.INVALID_VALUE
    ch_pos = ns.extractors.ChannelPositions(
        neuro=eeg,
        event_types="Eeg",
        layout_or_montage_name="EEG1005" if n_spatial_dims == 2 else None,
        n_spatial_dims=n_spatial_dims,
        normalize=normalize,
    )
    ch_pos.prepare(events)

    event = ns.events.Event.from_dict(events[events.type == "Eeg"].iloc[0])
    assert isinstance(event, etypes.Eeg)
    ta = next(eeg._get_data([event]))
    assert ta.header is not None
    ch_names = ta.header["ch_names"].split(",")
    positions = ch_pos(event, start=0.0, duration=1.0)
    assert positions.shape == (len(ch_names), n_spatial_dims)
    assert (positions[ch_names.index("INVALID_CHANNEL")] == invalid_value).all()


def test_channel_positions_wrong_event_type(test_data_path: Path) -> None:
    eeg = ns.extractors.EegExtractor()
    events = ns.Study(
        name="Test2024Eeg",
        path=test_data_path,
        query="timeline_index<1",
    ).run()
    eeg.prepare(events)

    with pytest.raises(
        ValueError, match="event_types=Meg must match neuro.event_types=Eeg"
    ):
        ns.extractors.ChannelPositions(neuro=eeg, event_types="Meg")


def test_channel_positions_build() -> None:
    eeg = ns.extractors.EegExtractor()
    original_ch_pos = ns.extractors.ChannelPositions(
        neuro=eeg,
        layout_or_montage_name="EEG1005",
    )
    ch_pos_config = ns.extractors.ChannelPositions(
        layout_or_montage_name="EEG1005",
    )
    ch_pos = ch_pos_config.build(eeg)
    assert ch_pos.model_dump() == original_ch_pos.model_dump()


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


def test_channel_positions_ieeg(test_data_path: Path) -> None:
    ieeg = ns.extractors.IeegExtractor()
    events = ns.Study(
        name="Test2025Ieeg",
        path=test_data_path,
        query="timeline_index<1",
    ).run()
    ieeg.prepare(events)

    # Define and prepare channel positions extractor
    invalid_value = ns.extractors.ChannelPositions.INVALID_VALUE
    ch_pos = ns.extractors.ChannelPositions(
        neuro=ieeg,
        event_types="Ieeg",
        layout_or_montage_name=None,
        n_spatial_dims=3,
        normalize=None,
    )
    ch_pos.prepare(events)

    event = ns.events.Event.from_dict(events[events.type == "Ieeg"].iloc[0])
    assert isinstance(event, etypes.Ieeg)
    ta = next(ieeg._get_data([event]))
    assert ta.header is not None
    ch_names = ta.header["ch_names"].split(",")
    positions = ch_pos(event, start=0.0, duration=1.0)
    assert positions.shape == (len(ch_names), 3)
    assert (positions[ch_names.index("INVALID_CHANNEL")] == invalid_value).all()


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
        assert codes[ieeg._get_channels(ch_names)].tolist() == expected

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


@pytest.fixture
def fake_bipolar_eeg() -> mne.io.Raw:
    ch_names = ["Fp1-Fp2", "Fp2-T8", "This is not a channel name", "Oz"]
    ch_types = ["eeg"] * len(ch_names)
    sfreq = 120.0
    data = np.random.rand(len(ch_names), int(sfreq * 30))
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types=ch_types)
    return mne.io.RawArray(data, info)


def test_channel_positions_include_ref(fake_bipolar_eeg) -> None:
    from neuralset.extractors.neuro import MneTimedArray

    eeg = ns.extractors.EegExtractor()
    ch_pos = ns.extractors.ChannelPositions(
        neuro=eeg,
        layout_or_montage_name="EEG1005",
        include_ref_eeg=True,
    )

    ta = MneTimedArray.from_native(fake_bipolar_eeg)
    positions = ch_pos._compute_positions(ta)
    assert positions.shape == (len(fake_bipolar_eeg.ch_names), 4)
    assert (
        positions[-1, -2:] == ch_pos.INVALID_VALUE
    ).all()  # No explicit anode for last channel


def test_channel_positions_no_valid_layout(fake_bipolar_eeg) -> None:
    from neuralset.extractors.neuro import MneTimedArray

    eeg = ns.extractors.EegExtractor()
    ch_pos = ns.extractors.ChannelPositions(
        neuro=eeg,
        layout_or_montage_name=None,
        include_ref_eeg=True,
    )
    ta = MneTimedArray.from_native(fake_bipolar_eeg)
    with pytest.raises(ValueError, match="No valid layout found."):
        ch_pos._compute_positions(ta)


@pytest.fixture
def fake_invalid_eeg() -> mne.io.Raw:
    ch_names = ["Cz-Fz", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
    ch_types = ["eeg"] * len(ch_names)
    sfreq = 120.0
    data = np.random.rand(len(ch_names), int(sfreq * 30))
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types=ch_types)
    return mne.io.RawArray(data, info)


def test_channel_positions_too_many_invalid(fake_invalid_eeg, caplog) -> None:
    from neuralset.extractors.neuro import MneTimedArray

    eeg = ns.extractors.EegExtractor()
    ch_pos = ns.extractors.ChannelPositions(
        neuro=eeg,
        layout_or_montage_name="EEG1005",
        include_ref_eeg=False,
    )
    ta = MneTimedArray.from_native(fake_invalid_eeg)
    ch_pos._compute_positions(ta)
    assert "Fewer than 10% of the channels have valid positions" in caplog.text


def test_channel_positions_zero_unknown(fake_invalid_eeg) -> None:
    from neuralset.extractors.neuro import MneTimedArray

    eeg = ns.extractors.EegExtractor()
    ch_pos = ns.extractors.ChannelPositions(
        neuro=eeg, layout_or_montage_name="EEG1005", normalize=None, zero_unknown=True
    )
    ta = MneTimedArray.from_native(fake_invalid_eeg)
    positions = ch_pos._compute_positions(ta)
    assert (positions[0] != 0).any()  # Cz
    assert (positions[1:] == 0).all()


def test_channel_positions_require_eeg() -> None:
    meg = ns.extractors.MegExtractor()
    with pytest.raises(ValueError):
        ns.extractors.ChannelPositions(
            neuro=meg,
            layout_or_montage_name=None,
            include_ref_eeg=True,
        )


@pytest.fixture
def fake_eeg_on_a_line() -> mne.io.Raw:
    ch_names = ["Fpz", "Cz", "Pz"]
    ch_types = ["eeg"] * len(ch_names)
    sfreq = 120.0
    data = np.random.rand(len(ch_names), int(sfreq * 30))
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types=ch_types)

    return mne.io.RawArray(data, info)


def test_channel_positions_on_a_line(fake_eeg_on_a_line) -> None:
    from neuralset.extractors.neuro import MneTimedArray

    eeg = ns.extractors.EegExtractor()
    ch_pos = ns.extractors.ChannelPositions(
        neuro=eeg,
        layout_or_montage_name="EEG1005",
    )
    ta = MneTimedArray.from_native(fake_eeg_on_a_line)
    pos = ch_pos._compute_positions(ta)
    assert (pos[:, 0] == 0.0).all()


@pytest.mark.parametrize("montage_name", ["standard_1020", "standard_1005", "biosemi128"])
def test_channel_positions_head_frame(montage_name: str) -> None:
    """Both the named-montage and ch_locs paths must return head-frame coordinates."""
    from neuralset.extractors.neuro import MneTimedArray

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


def test_meg_channel_positions(tmp_path: Path) -> None:
    """Sensor features follow dev_head_t in the head frame, and dev_head_t survives caching."""
    from exca.cachedict import DumpContext

    trans = mne.transforms.rotation(x=0.3, y=-0.2, z=0.4) @ mne.transforms.translation(
        x=0.004, y=0.017, z=0.051
    )
    ta, locs = _meg_timed_array(trans)
    ctx = DumpContext(tmp_path)
    with ctx:
        dumped = ctx.dump_entry("meg", ta)
    ta = ctx.load(dumped["content"])
    np.testing.assert_allclose(ta.to_info()["dev_head_t"]["trans"], trans)

    from mne._fiff.tag import (  # type: ignore[import-untyped]
        _coil_trans_to_loc,
        _loc_to_coil_trans,
    )

    head_locs = locs.copy()
    for i in range(2):
        head_locs[i] = _coil_trans_to_loc(trans @ _loc_to_coil_trans(locs[i]))
    mni_locs = head_locs.copy()  # head frame through fsaverage's head-to-MRI transform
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
        extractor = ns.extractors.MegChannelPositions(**kwargs)
        features = extractor._compute_positions(ta)
        assert features.shape == (3, extractor.N_FEATURES)
        # position, then the coil normal ez of the magnetometer and the gradient
        # direction ex of the gradiometer, then the one-hot coil class
        np.testing.assert_allclose(
            features[:2, :6],
            np.c_[expected[:2, :3], [expected[0, 9:12], expected[1, 3:6]]],
            rtol=1e-6,
        )
        np.testing.assert_array_equal(features[:2, 6:], [[1, 0], [0, 1]])
        assert (features[2] == extractor.INVALID_VALUE).all()
    with pytest.raises(ValueError, match="min_max"):
        ns.extractors.MegChannelPositions(normalize="min_max")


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
    with pytest.raises(ValueError, match="normalize=None"):
        ns.extractors.ChannelPositions(n_spatial_dims=3, coord_frame="mni")
    with pytest.raises(ValueError, match="n_spatial_dims=3"):
        ns.extractors.ChannelPositions(
            n_spatial_dims=2, normalize=None, coord_frame="mni"
        )


def test_meg_channel_positions_without_dev_head_t(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without dev_head_t, sensors stay in the device frame; caches predating it raise."""
    monkeypatch.setattr("neuralset.utils.ISSUED_WARNINGS", set())
    ta, _ = _meg_timed_array(None)
    neuro = ns.extractors.MegExtractor()
    device = ns.extractors.MegChannelPositions(neuro=neuro, coord_frame="device")
    head = ns.extractors.MegChannelPositions(neuro=neuro)
    expected = device._compute_positions(ta)
    with pytest.warns(UserWarning, match="without dev_head_t"):
        torch.testing.assert_close(head._compute_positions(ta), expected)

    mni = ns.extractors.MegChannelPositions(
        neuro=neuro, normalize=None, coord_frame="mni"
    )
    monkeypatch.setattr("neuralset.utils.ISSUED_WARNINGS", set())
    with pytest.warns(UserWarning, match="without dev_head_t"):
        features = mni._compute_positions(ta)
    assert (features == mni.INVALID_VALUE).all(), "no MNI position without dev_head_t"

    del ta.header["dev_head_t"]
    torch.testing.assert_close(device._compute_positions(ta), expected)
    with pytest.raises(ValueError, match="no dev_head_t"):
        head._compute_positions(ta)


# ---------------------------------------------------------------------------
# ChannelPositions.build include_ref_eeg override for non-EEG
# ---------------------------------------------------------------------------


def test_channel_positions_build_include_ref_override() -> None:
    """build() overrides include_ref_eeg to False for MEG extractors."""
    meg = ns.extractors.MegExtractor()
    ch_pos = ns.extractors.ChannelPositions(
        neuro=meg,
        include_ref_eeg=False,
        n_spatial_dims=3,
    )
    built = ch_pos.build(meg)
    assert built.include_ref_eeg is False


# ---------------------------------------------------------------------------
# MEG + n_spatial_dims=2 is rejected
# ---------------------------------------------------------------------------


def test_channel_positions_meg_2d_rejected() -> None:
    """ChannelPositions rejects n_spatial_dims=2 for MegExtractor."""
    meg = ns.extractors.MegExtractor()
    with pytest.raises(
        NotImplementedError, match="n_spatial_dims=2 is not supported for MEG"
    ):
        ns.extractors.ChannelPositions(neuro=meg, n_spatial_dims=2)

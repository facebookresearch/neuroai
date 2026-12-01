# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Channel positions of recordings: EEG from standard montages or from a digitization
without fiducials, KIT MEG from the BIDS head digitization."""

import logging
from pathlib import Path

import mne
import numpy as np

logger = logging.getLogger(__name__)

_FSAVERAGE = Path(mne.__file__).parent / "data" / "fsaverage"


def set_template_montage(
    raw: mne.io.BaseRaw, aliases: dict[str, str] | None = None
) -> None:
    """Set the positions of ``raw``'s EEG channels from MNE's realistic 10-05 template
    (``colin27_1005``), matched by name regardless of case, in the head frame of the
    template's fiducials. CB1 and CB2 take the positions of their published aliases
    POO7 and POO8, and channels named in ``aliases`` those of the template electrodes
    it maps them to; other channels the template lacks get no position.

    Use it when a recording's positions are a cap layout rather than a digitization:
    MNE reads idealized layouts without fiducials (BrainVision ``[Coordinates]``,
    EEGLAB ``.locs``) as head-frame positions, centimetres too low on the head.
    """
    match_alias = {"CB1": "POO7", "CB2": "POO8"}  # MNE's, not its T5/T6 -> T9/T10
    if aliases is not None:
        match_alias |= aliases
    raw.set_montage(
        "colin27_1005", match_case=False, match_alias=match_alias, on_missing="ignore"
    )


def set_head_frame_from_scalp(raw: mne.io.BaseRaw) -> None:
    """Put ``raw``'s digitized EEG electrodes in fsaverage's head frame, translated
    onto fsaverage's scalp.

    For a digitization without fiducials: MNE reads its positions as head-frame
    coordinates around the digitizer's origin and makes up spherical fiducials
    around that origin, which can be centimetres from the head's. The electrodes
    are shifted, without rotation or scaling, to the least-squares fit of their
    distance to fsaverage's scalp (MNE's ``fsaverage-head.fif``, through
    ``fsaverage-trans.fif``), and fsaverage's fiducials define the head frame. The
    fit needs electrodes over the whole scalp. Channels without a position keep
    none.
    """
    from scipy.optimize import least_squares
    from scipy.spatial import cKDTree

    head_mri = mne.read_trans(_FSAVERAGE / "fsaverage-trans.fif")
    scalp = mne.read_bem_surfaces(_FSAVERAGE / "fsaverage-head.fif", verbose=False)[0]
    tree = cKDTree(scalp["rr"])
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    locs = np.array([raw.info["chs"][i]["loc"][:3] for i in picks]).reshape(-1, 3)
    known = np.isfinite(locs).all(axis=1) & np.any(locs != 0, axis=1)
    names = [raw.ch_names[i] for i, k in zip(picks, known) if k]
    points = mne.transforms.apply_trans(head_mri, locs[known])

    def distances(shift: np.ndarray) -> np.ndarray:
        moved = points + shift
        _, nearest = tree.query(moved)
        return ((moved - scalp["rr"][nearest]) * scalp["nn"][nearest]).sum(axis=1)

    fit = least_squares(distances, np.zeros(3), loss="soft_l1", f_scale=0.005)
    mri_head = mne.transforms.invert_transform(head_mri)
    fiducials = {
        int(d["ident"]): mne.transforms.apply_trans(mri_head, d["r"])
        for d in mne.io.read_fiducials(_FSAVERAGE / "fsaverage-fiducials.fif")[0]
    }
    montage = mne.channels.make_dig_montage(
        ch_pos=dict(zip(names, mne.transforms.apply_trans(mri_head, points + fit.x))),
        lpa=fiducials[mne.io.constants.FIFF.FIFFV_POINT_LPA],
        nasion=fiducials[mne.io.constants.FIFF.FIFFV_POINT_NASION],
        rpa=fiducials[mne.io.constants.FIFF.FIFFV_POINT_RPA],
        coord_frame="head",
    )
    raw.set_montage(montage, on_missing="ignore")


def set_bipolar_montage(raw: mne.io.BaseRaw, montage: str = "standard_1005") -> None:
    """Set the positions of ``raw``'s channels from a standard MNE ``montage``.

    A channel named after an electrode of ``montage`` (e.g. ``Fp1``) gets its
    position; a bipolar channel ``A-B`` (e.g. ``Fp1-F7``) gets the position of its
    first electrode ``A``, as ``neuralset.extractors.ChannelPositions`` names it.
    Other channels get no position.
    """
    standard = mne.channels.make_standard_montage(montage).get_positions()
    electrodes = standard["ch_pos"]
    positions = {}
    for name in raw.ch_names:
        first = name.split("-")[0]
        if name in electrodes:
            positions[name] = electrodes[name]
        elif "-" in name and first in electrodes:
            positions[name] = electrodes[first]
    dig = mne.channels.make_dig_montage(
        ch_pos=positions,
        nasion=standard["nasion"],
        lpa=standard["lpa"],
        rpa=standard["rpa"],
        coord_frame=standard["coord_frame"],
    )
    raw.set_montage(dig, on_missing="ignore")


def set_kit_digitization(raw: mne.io.BaseRaw, fpath: Path) -> None:
    """Set the head digitization and ``dev_head_t`` of ``raw``, read from the BIDS KIT
    file ``fpath``, from the ``_markers.mrk`` and ``_acq-ELP`` / ``_acq-HSP``
    ``_headshape.pos`` sidecars of the file, the most specific of each (BIDS
    inheritance).

    Read without them, as by ``mne_bids.read_raw_bids`` or ``mne.io.read_raw``, a KIT
    recording has an identity ``dev_head_t``: its sensors stay in the device frame, as
    they do here, with a warning, when a sidecar is missing. MNE reads the FastSCAN
    ``.pos`` files (text, in mm) only under other extensions.
    """
    entities = fpath.name.split("_")[:-1]
    sidecars: dict[str, Path] = {}
    for suffix in ("markers.mrk", "acq-ELP_headshape.pos", "acq-HSP_headshape.pos"):
        names = ("_".join([*entities[:n], suffix]) for n in range(len(entities), 0, -1))
        path = next((p for p in map(fpath.with_name, names) if p.exists()), None)
        if path is None:
            logger.warning(
                "No %s for %s: sensors left in the device frame", suffix, fpath
            )
            return
        sidecars[suffix] = path
    elp, hsp = (
        np.loadtxt(sidecars[f"acq-{acq}_headshape.pos"], comments="%", ndmin=2) / 1000
        for acq in ("ELP", "HSP")
    )
    kit = mne.io.read_raw_kit(
        fpath, mrk=sidecars["markers.mrk"], elp=elp, hsp=hsp, verbose="ERROR"
    )
    with raw.info._unlock():
        raw.info["dig"] = kit.info["dig"]
    raw.info["dev_head_t"] = kit.info["dev_head_t"]

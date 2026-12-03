# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Interactive 3D sensor/electrode location visualization.

Provides helpers to extract per-channel positions from a prepared
:class:`mne.Info` (or a named standard montage) and render them as an
interactive, rotatable Plotly ``Scatter3d`` figure.

Positions are returned in MNE's **head coordinate frame** (origin at the
midpoint of the LPA/RPA fiducials, x-axis toward RPA, y-axis toward the
nasion, z-axis upward), the same frame the evoked / encoding topomaps use.
See https://mne.tools/stable/documentation/implementation.html#coordinate-systems
for details.
"""

from __future__ import annotations

import logging
import typing as tp

import numpy as np

from ._common import _plot_text

if tp.TYPE_CHECKING:
    import mne
    import plotly.graph_objects as go

logger = logging.getLogger(__name__)

#: Scale factor from MNE's native meters to the centimeters shown in the plots.
_M_TO_CM = 100.0


def get_channel_positions(
    info: mne.Info,
    layout_or_montage_name: str | None = None,
) -> dict[str, np.ndarray]:
    """Return ``{channel_name: (x, y, z)}`` positions in head coordinates.

    Two sources are supported:

    * ``layout_or_montage_name is None`` (default): positions are read from
      the channel locations already present in *info* (``ch["loc"][:3]``).
      EEG and intracranial channels are already in MNE's head coordinate frame
      once the extractor has been prepared; MEG sensors are stored in the
      *device* frame and so are transformed with the recording's ``dev_head_t``
      (a recording with none keeps the device frame, with a warning).  Channels
      with an unknown ``[0, 0, 0]`` or non-finite location are skipped.
    * ``layout_or_montage_name`` set: positions come from
      :func:`mne.channels.make_standard_montage`, transformed into the head
      frame via :func:`mne.channels.compute_native_head_t`.

    Parameters
    ----------
    info : mne.Info
        Measurement info from the prepared neuro extractor.
    layout_or_montage_name : str or None
        Optional standard montage name (see
        :func:`mne.channels.get_builtin_montages`).

    Returns
    -------
    dict[str, np.ndarray]
        Mapping from channel name to a length-3 array of head-frame
        coordinates (meters).  Empty when no valid positions are found.
    """
    if layout_or_montage_name is not None:
        return _positions_from_montage(layout_or_montage_name)
    return _positions_from_info(info)


def _positions_from_info(info: mne.Info) -> dict[str, np.ndarray]:
    import mne
    from mne.io.constants import FIFF

    # MEG sensor locations are stored in the *device* frame, and MNE says so per
    # channel via ``coord_frame``.  Head coordinates are what this function
    # promises, so those channels go through ``dev_head_t`` -- on a real
    # recording that is a translation of several centimetres plus a rotation, so
    # reading the locs raw would misplace the whole array.
    dev_head_t = info["dev_head_t"]
    warned = False
    mapping: dict[str, np.ndarray] = {}
    for ch in info["chs"]:
        loc = np.asarray(ch["loc"][:3], dtype=float)
        # [0, 0, 0] means the position is unknown; non-finite guards against
        # NaN/inf entries that would break the plot axes.
        if not np.all(np.isfinite(loc)) or np.all(loc == 0):
            continue
        if ch["coord_frame"] == FIFF.FIFFV_COORD_DEVICE:
            if dev_head_t is None:
                # Nothing to transform with: better to plot the device frame
                # than to drop the sensors, but the reader should know.
                if not warned:
                    logger.warning(
                        "%s is in device coordinates but the recording has no "
                        "dev_head_t; sensor positions stay in the device frame.",
                        ch["ch_name"],
                    )
                    warned = True
            else:
                loc = mne.transforms.apply_trans(dev_head_t["trans"], loc)
        mapping[ch["ch_name"]] = loc
    if not mapping:
        logger.warning(
            "No valid channel positions found in mne.Info; the 3D sensor "
            "plot will be empty. Consider setting layout_or_montage_name."
        )
    return mapping


def _positions_from_montage(name: str) -> dict[str, np.ndarray]:
    import mne

    montage = mne.channels.make_standard_montage(name)
    native_head_t = mne.channels.compute_native_head_t(montage)
    ch_pos = montage.get_positions()["ch_pos"]
    mapping: dict[str, np.ndarray] = {}
    for ch_name, pos in ch_pos.items():
        pos = np.asarray(pos, dtype=float)
        if not np.all(np.isfinite(pos)) or np.all(pos == 0):
            continue
        mapping[ch_name] = np.asarray(
            mne.transforms.apply_trans(native_head_t["trans"], pos), dtype=float
        )
    if not mapping:
        logger.warning("No valid montage positions found for %r.", name)
    return mapping


def get_channel_types(info: mne.Info, data_only: bool = False) -> dict[str, str]:
    """Return ``{channel_name: channel_type}`` for every channel in *info*.

    Channel types are the MNE labels (e.g. ``"mag"``, ``"grad"``, ``"eeg"``,
    ``"seeg"``, ``"ecog"``), used to colour the 3D scatter by sensor type.

    Parameters
    ----------
    info : mne.Info
        Measurement info from the prepared neuro extractor.
    data_only : bool
        Keep only the types MNE picks as data (``picks="data"``): the sensor
        types, dropping stim, EOG, misc and the other auxiliary channels.  Note
        that a digitised EOG *does* carry a position, so filtering on position
        alone would not remove it.  Deferring to MNE rather than listing the
        types here keeps this in step as MNE gains new ones.
    """
    import mne

    types = {
        ch_name: mne.channel_type(info, idx)
        for idx, ch_name in enumerate(info["ch_names"])
    }
    if not data_only:
        return types
    data_types = set(info.get_channel_types(picks="data"))
    return {name: kind for name, kind in types.items() if kind in data_types}


# Human-readable labels for the common MNE channel types.
_CH_TYPE_LABELS: dict[str, str] = {
    "mag": "Magnetometers",
    "grad": "Gradiometers",
    "eeg": "EEG",
    "seeg": "sEEG",
    "ecog": "ECoG",
    "dbs": "DBS",
    "fnirs_cw_amplitude": "fNIRS (amplitude)",
    "fnirs_fd_ac_amplitude": "fNIRS (AC amplitude)",
    "fnirs_fd_phase": "fNIRS (phase)",
    "fnirs_od": "fNIRS (optical density)",
    "fnirs_td_gated_amplitude": "fNIRS (TD gated amplitude)",
    "fnirs_td_moments_intensity": "fNIRS (TD moments, intensity)",
    "fnirs_td_moments_mean": "fNIRS (TD moments, mean)",
    "fnirs_td_moments_variance": "fNIRS (TD moments, variance)",
    "hbo": "fNIRS (HbO)",
    "hbr": "fNIRS (HbR)",
}


# Color/marker for a participant's bad/excluded channels, shared by the
# interactive and static builders.
_BAD_CHANNEL_COLOR = "#d62728"  # red
_BAD_CHANNEL_LABEL = "Bad / excluded"


def _sensor3d_groups(
    positions: dict[str, np.ndarray],
    ch_types: dict[str, str] | None,
    bad_channels: set[str] | None,
) -> list[tuple[str, list[str]]]:
    """Group channel names for plotting: one "bad" group plus per-type groups.

    A channel in *bad_channels* is pulled out into a single ``"__bad__"`` group
    (rendered distinctly) regardless of its type; the rest are grouped by
    ``ch_types`` (or a single ``"sensor"`` group when no types are given).
    Returns an ordered list of ``(group_key, channel_names)`` with the bad group
    last so it renders on top.
    """
    bad = bad_channels or set()
    good_groups: dict[str, list[str]] = {}
    bad_names: list[str] = []
    for ch_name in positions:
        if ch_name in bad:
            bad_names.append(ch_name)
            continue
        key = (ch_types or {}).get(ch_name, "sensor") if ch_types else "sensor"
        good_groups.setdefault(key, []).append(ch_name)
    ordered: list[tuple[str, list[str]]] = sorted(good_groups.items())
    if bad_names:
        ordered.append(("__bad__", bad_names))
    return ordered


def _group_label(group_key: str) -> str:
    """Human-readable legend label for a group key from :func:`_sensor3d_groups`."""
    if group_key == "__bad__":
        return _BAD_CHANNEL_LABEL
    return _CH_TYPE_LABELS.get(group_key, group_key.upper() if group_key else "Sensors")


def build_sensor3d_figure(
    positions: dict[str, np.ndarray],
    ch_types: dict[str, str] | None = None,
    title: str = "Sensor Locations (3D)",
    bad_channels: set[str] | None = None,
) -> go.Figure:
    """Build an interactive 3D scatter of channel positions.

    Parameters
    ----------
    positions : dict[str, np.ndarray]
        ``{channel_name: (x, y, z)}`` head-frame coordinates from
        :func:`get_channel_positions`.
    ch_types : dict[str, str] or None
        Optional ``{channel_name: channel_type}`` map (from
        :func:`get_channel_types`).  When given, points are grouped into one
        legend trace per channel type; otherwise all sensors share a single
        trace.
    title : str
        Figure title.
    bad_channels : set[str] or None
        Optional set of channel names to mark as bad/excluded.  These are pulled
        into their own distinctly coloured legend trace (rendered on top),
        overriding their channel-type grouping.

    Returns
    -------
    plotly.graph_objects.Figure
        A rotatable ``Scatter3d`` figure with equal-aspect axes (centimeters)
        and per-channel hover labels.
    """
    import plotly.graph_objects as go

    fig = go.Figure()
    for group_key, names in _sensor3d_groups(positions, ch_types, bad_channels):
        coords = np.array([positions[n] for n in names], dtype=float) * _M_TO_CM
        is_bad = group_key == "__bad__"
        marker = (
            dict(size=5, color=_BAD_CHANNEL_COLOR, symbol="x") if is_bad else dict(size=4)
        )
        fig.add_trace(
            go.Scatter3d(
                x=coords[:, 0],
                y=coords[:, 1],
                z=coords[:, 2],
                mode="markers",
                marker=marker,
                name=_plot_text(_group_label(group_key)),
                text=[_plot_text(name) for name in names],
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "x=%{x:.1f} cm<br>y=%{y:.1f} cm<br>z=%{z:.1f} cm<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=_plot_text(title),
        scene=dict(
            xaxis_title="x (cm)",
            yaxis_title="y (cm)",
            zaxis_title="z (cm)",
            aspectmode="data",
        ),
        margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(title="Channel type"),
    )
    return fig


#: The fNIRS channel types, every one of them an optode on the scalp: the raw
#: amplitudes, the optical density derived from them, and the haemoglobin
#: concentrations derived from that.  Which of these a recording carries is a
#: question of how far it has been processed, not of where the optodes sit, so
#: the layout must treat them alike -- ``plots.encoding`` already renders
#: ``hbo`` / ``hbr`` on a topomap.
_FNIRS_CH_TYPES = frozenset(
    {
        "fnirs_cw_amplitude",
        "fnirs_fd_ac_amplitude",
        "fnirs_fd_phase",
        "fnirs_od",
        # time-domain types, added in MNE 1.13
        "fnirs_td_gated_amplitude",
        "fnirs_td_moments_intensity",
        "fnirs_td_moments_mean",
        "fnirs_td_moments_variance",
        "hbo",
        "hbr",
    }
)

#: Channel types that have a meaningful flat 2D form: those on the scalp, plus
#: MEG, which gets its device layout rather than a projection.  Depth and grid
#: electrodes (sEEG, ECoG, DBS) lie inside or under the skull, and flattening
#: them onto a 2D head would place them somewhere they are not -- those montages
#: keep the 3D scatter.
_SCALP_CH_TYPES = frozenset({"eeg", "csd", "mag", "grad"}) | _FNIRS_CH_TYPES

#: Above this channel count, per-sensor name labels overlap into an unreadable
#: smear, so the layout is drawn with dots only.  A standard 64-channel cap
#: still labels legibly -- `plot_sensors` offsets each name to the right of its
#: dot, so the crowded frontal row stays readable.  Denser nets (128-channel
#: geodesic and up) do not.
_MAX_LABELLED_SENSORS = 64


#: Channel types drawn as the manufacturer's flattened helmet plan rather than
#: projected onto a head outline (see :func:`_meg_device_layout_figure`).
_MEG_CH_TYPES = frozenset({"mag", "grad"})


def _has_meg(ch_types: dict[str, str] | None) -> bool:
    """Whether any channel is a MEG sensor, which is not scalp-mounted."""
    if not ch_types:
        return False
    return bool(set(ch_types.values()) & _MEG_CH_TYPES)


def _non_meg_types(ch_types: dict[str, str] | None) -> set[str]:
    """Sensor types that a MEG device layout has no place for."""
    if not ch_types:
        return set()
    return set(ch_types.values()) - _MEG_CH_TYPES


def _opm_head_layout_figure(
    info: mne.Info,
    positions: dict[str, np.ndarray],
    bad_channels: set[str] | None,
    title: str,
) -> tp.Any:
    """Registered OPM sensors on a head outline, in head coordinates.

    OPM sensors are placed per subject rather than fixed in a helmet, so there
    is no manufacturer plan to draw, and MNE's auto layout projects the device
    frame, which for a tilted OPM frame distorts the array.  With a head
    registration the sensors go through ``dev_head_t`` and the same projection
    and sphere as the encoding topomap (:func:`~neuralreport.plots.encoding.
    _topomap_head_frame`), so the two figures line up.

    Returns ``None`` for a SQUID array or an unregistered recording, leaving
    the caller to the device layout.
    """
    import mne

    from .encoding import _topomap_head_frame, _with_opm_coils

    picks = [
        info["ch_names"].index(name) for name in positions if name in info["ch_names"]
    ]
    if not picks:
        return None
    head_info, sphere = _topomap_head_frame(_with_opm_coils(mne.pick_info(info, picks)))
    if sphere is None:
        return None
    head_info["bads"] = sorted(set(bad_channels or ()) & set(head_info["ch_names"]))
    fig = mne.viz.plot_sensors(
        head_info,
        kind="topomap",
        ch_type="all",
        sphere=sphere,
        show_names=len(picks) <= _MAX_LABELLED_SENSORS,
        show=False,
    )
    fig.set_size_inches(6, 5)
    fig.suptitle(title)
    note = "OPM sensors in head coordinates (dev_head_t)"
    if head_info["bads"]:
        note += f"; {_BAD_CHANNEL_LABEL} shown in red"
    fig.text(0.5, 0.02, note, ha="center", fontsize="small")
    return fig


def _meg_device_layout_figure(
    info: mne.Info,
    positions: dict[str, np.ndarray],
    ch_types: dict[str, str] | None,
    bad_channels: set[str] | None,
    title: str,
) -> tp.Any:
    """The manufacturer's 2D device layout for a MEG array.

    MEG sensors sit at fixed points in a helmet rather than on the scalp, and
    their ``loc`` is in *device* coordinates.  Projecting those onto a head
    outline would take the subject's ``dev_head_t`` (a translation of several
    centimetres, so ignoring it misplaces every sensor) and would still draw
    sensors that are centimetres clear of the scalp as though they touched it.

    The conventional presentation is instead the flattened helmet plan the
    manufacturer ships -- ``CTF-275``, ``Vectorview-all`` and friends -- which
    :func:`mne.find_layout` returns keyed by channel name, independent of head
    position entirely.

    Returns ``None`` when no layout matches, leaving the caller to fall back.
    """
    import mne
    from matplotlib import pyplot as plt

    try:
        # ``exclude`` defaults to ``"bads"``, which drops exactly the sensors
        # this figure is meant to call out in red -- and it reads them from the
        # same ``info["bads"]`` the caller derived *bad_channels* from, so a
        # partially bad array would lose them twice over.
        layout = mne.find_layout(info, exclude=())
    except RuntimeError as exc:  # no layout for this system
        logger.warning("No MEG device layout for this recording: %s", exc)
        return None
    if layout is None:
        # Documented as "Layout instance | None"; the caller has a 3D fallback.
        logger.warning("No MEG device layout matched this recording")
        return None
    index = {name: i for i, name in enumerate(layout.names)}
    omitted = sorted(name for name in positions if name not in index)
    if len(omitted) == len(positions):
        logger.warning("MEG layout %r matches none of the channels", layout.kind)
        return None
    if omitted:
        # The caller only routes an all-MEG array here, so whatever is left is
        # off-array -- a digitised EOG, say, which has no place on a helmet
        # plan.  Dropping it is right; dropping it silently is not.
        logger.info(
            "%d channel(s) are not on the %s layout and are left out: %s",
            len(omitted),
            layout.kind,
            ", ".join(omitted),
        )
    layout_pos = np.asarray(layout.pos, dtype=float)

    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111)
    labelled = len(positions) <= _MAX_LABELLED_SENSORS
    for group_key, names in _sensor3d_groups(positions, ch_types, bad_channels):
        drawn = [n for n in names if n in index]
        if not drawn:
            continue
        # Layout entries are (x, y, width, height) boxes in normalised
        # coordinates; the sensor sits at the centre of its box.
        box = layout_pos[[index[n] for n in drawn]]
        x = box[:, 0] + box[:, 2] / 2
        y = box[:, 1] + box[:, 3] / 2
        is_bad = group_key == "__bad__"
        ax.scatter(
            x,
            y,
            s=36 if is_bad else 18,
            marker="x" if is_bad else "o",
            color=_BAD_CHANNEL_COLOR if is_bad else None,
            label=_group_label(group_key),
        )
        if labelled:
            for name, xi, yi in zip(drawn, x, y):
                ax.annotate(name, (xi, yi), fontsize="xx-small", ha="left", va="bottom")
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize="small", frameon=False)
    fig.text(
        0.5,
        0.02,
        f"{layout.kind} device layout (sensor plane, not head coordinates)",
        ha="center",
        fontsize="small",
    )
    return fig


def _is_scalp_montage(ch_types: dict[str, str] | None) -> bool:
    """Whether every channel type projects sensibly onto a 2D head outline.

    With no types given the positions still came from a head-frame montage, so
    a scalp layout is the right assumption.
    """
    if not ch_types:
        return True
    return set(ch_types.values()) <= _SCALP_CH_TYPES


def _info_from_positions(
    positions: dict[str, np.ndarray],
    ch_types: dict[str, str] | None,
    bad_channels: set[str] | None,
) -> mne.Info:
    """Rebuild a minimal :class:`mne.Info` carrying *positions* as its montage.

    The 2D projection is MNE's own, so it needs an ``Info`` rather than a bare
    coordinate mapping.  Reconstructing one from the same dict the 3D figure
    uses -- instead of threading the original ``Info`` through -- keeps the two
    views showing exactly the same sensors even when the positions came from a
    named standard montage rather than the recording itself.
    """
    import mne

    names = list(positions)
    types = [(ch_types or {}).get(name, "eeg") for name in names]
    info = mne.create_info(names, sfreq=1.0, ch_types=types)
    # Write the coordinates straight into each channel's ``loc`` rather than
    # routing them through ``set_montage``.  A DigMontage only assigns
    # EEG-family positions -- MEG channels keep their zeros, which leaves
    # ``plot_sensors`` with nothing to draw -- and it rejects fNIRS channels
    # whose names don't follow MNE's ``S#_D# <freq>`` convention.  Every channel
    # kind carries a ``loc`` and the topomap projection reads it directly, so
    # this covers mag / grad / fnirs as well, and yields coordinates identical
    # to the montage route for EEG.
    for ch, name in zip(info["chs"], names):
        ch["loc"][:3] = np.asarray(positions[name], dtype=float)
    # MNE draws channels listed here in red, which is the same convention the
    # 3D builder applies by hand.
    info["bads"] = sorted(set(bad_channels or ()) & set(names))
    return info


def build_sensor_layout_figure(
    positions: dict[str, np.ndarray],
    ch_types: dict[str, str] | None = None,
    title: str = "Sensor Locations (2D)",
    bad_channels: set[str] | None = None,
    *,
    geometry_types: dict[str, str] | None = None,
    fallback_title: str | None = None,
    info: mne.Info | None = None,
) -> tp.Any:
    """Static 2D head-outline layout: the downloadable twin of the 3D figure.

    The interactive figure can be rotated, so a 3D scatter reads fine there. A
    *static* copy cannot, and a fixed-angle projection of a head-shaped point
    cloud is hard to read -- overlapping sensors, no anatomical reference. This
    renders the familiar topomap layout instead, which is flat by construction.

    Falls back to :func:`build_sensor3d_static_figure` for montages that are not
    scalp-mounted (see :data:`_SCALP_CH_TYPES`), and for MEG paired with other
    sensors, which neither flat form can show in full.

    Parameters
    ----------
    positions, ch_types, bad_channels
        Same meaning as :func:`build_sensor3d_figure`; ``ch_types=None`` draws
        every sensor in one colour.
    title : str
        Title for the 2D layout.
    geometry_types : dict[str, str] or None
        Channel types used *only* to choose between the 2D layout and the 3D
        fallback.  Defaults to *ch_types*, but colouring and geometry are
        separate decisions: a caller that disables type colouring still passes
        the real types here so a depth montage is not flattened onto a head.
    fallback_title : str or None
        Title for the 3D fallback, which would otherwise inherit a *title*
        advertising a 2D projection it did not use.  Defaults to *title*.
    info : mne.Info or None
        The recording's info, needed only for MEG: its 2D form is the
        manufacturer's device layout, which :func:`mne.find_layout` resolves
        from the system rather than from coordinates.  Without it a MEG montage
        takes the 3D fallback rather than a head projection it does not suit.

    Returns
    -------
    matplotlib.figure.Figure
        A 2D sensor layout, or a 3D scatter for a non-scalp montage.  Empty
        (axis only) when *positions* is empty.
    """
    from matplotlib import pyplot as plt

    if not positions:
        fig = plt.figure(figsize=(6, 5))
        fig.add_subplot(111).set_title(title)
        return fig

    def scatter_3d() -> tp.Any:
        """The one form that fits any montage, at the cost of a fixed angle."""
        return build_sensor3d_static_figure(
            positions,
            ch_types=ch_types,
            title=fallback_title or title,
            bad_channels=bad_channels,
        )

    geom = ch_types if geometry_types is None else geometry_types
    if not _is_scalp_montage(geom):
        return scatter_3d()

    if _has_meg(geom):
        non_meg = _non_meg_types(geom)
        if non_meg:
            # The device layout can only place channels the manufacturer's
            # plan names, so a simultaneous EEG/MEG recording would lose every
            # EEG sensor -- and projecting the MEG array onto a head outline
            # instead is the thing that layout exists to avoid.
            logger.info(
                "Recording pairs MEG with %s; keeping the 3D sensor layout, "
                "which can show both.",
                ", ".join(sorted(non_meg)),
            )
            return scatter_3d()
        if info is None:
            return scatter_3d()  # the layout is looked up from the system
        opm_fig = _opm_head_layout_figure(info, positions, bad_channels, title)
        if opm_fig is not None:
            return opm_fig
        meg_fig = _meg_device_layout_figure(
            info, positions, ch_types, bad_channels, title
        )
        return meg_fig if meg_fig is not None else scatter_3d()

    import mne

    info = _info_from_positions(positions, ch_types, bad_channels)
    fig = mne.viz.plot_sensors(
        info,
        kind="topomap",
        # ``None`` means MNE's first-priority type, not every channel.  A
        # processed fNIRS recording commonly contains both hbo and hbr, so the
        # default silently drew only half of the optodes.
        ch_type="all",
        show_names=len(positions) <= _MAX_LABELLED_SENSORS,
        show=False,
    )
    fig.set_size_inches(6, 5)
    fig.suptitle(title)
    if info["bads"]:
        # `plot_sensors` colours bad channels but never says so.
        fig.text(
            0.5,
            0.02,
            f"{_BAD_CHANNEL_LABEL} shown in red",
            ha="center",
            fontsize="small",
            color=_BAD_CHANNEL_COLOR,
        )
    return fig


def build_sensor3d_static_figure(
    positions: dict[str, np.ndarray],
    ch_types: dict[str, str] | None = None,
    title: str = "Sensor Locations (3D)",
    bad_channels: set[str] | None = None,
) -> tp.Any:
    """Static matplotlib 3D-scatter twin of :func:`build_sensor3d_figure`.

    Kept for montages a 2D head outline would misrepresent;
    :func:`build_sensor_layout_figure` is the default static twin and delegates
    here for those.

    Renders the same channel positions / type grouping / bad-channel highlight
    as the interactive Plotly figure, at a fixed viewing angle, so a
    downloadable / copyable SVG can be produced (mirroring decoding's
    interactive-HTML + static-SVG pair).

    Parameters
    ----------
    positions, ch_types, title, bad_channels
        Same meaning as :func:`build_sensor3d_figure`.

    Returns
    -------
    matplotlib.figure.Figure
        A 3D scatter figure. Empty (axis only) when *positions* is empty.
    """
    from matplotlib import pyplot as plt

    # matplotlib >= 3.2 auto-registers the "3d" projection, so no explicit
    # ``mpl_toolkits.mplot3d`` import is needed.
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection="3d")
    for group_key, names in _sensor3d_groups(positions, ch_types, bad_channels):
        coords = np.array([positions[n] for n in names], dtype=float) * _M_TO_CM
        is_bad = group_key == "__bad__"
        ax.scatter(
            coords[:, 0],
            coords[:, 1],
            coords[:, 2],
            s=36 if is_bad else 18,
            marker="x" if is_bad else "o",
            color=_BAD_CHANNEL_COLOR if is_bad else None,
            depthshade=True,
            label=_group_label(group_key),
        )
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    ax.set_zlabel("z (cm)")
    ax.set_title(title)
    if positions:
        # Equal aspect: matplotlib 3d has no aspectmode="data", so set equal box
        # aspect from the coordinate spans.
        all_coords = np.array(list(positions.values()), dtype=float) * _M_TO_CM
        try:
            ax.set_box_aspect(np.ptp(all_coords, axis=0))
        except Exception:  # pragma: no cover - older matplotlib
            logger.debug(
                "ax.set_box_aspect unsupported; leaving default aspect", exc_info=True
            )
        ax.legend(loc="upper right", fontsize="small")
    ax.view_init(elev=20, azim=-60)
    return fig

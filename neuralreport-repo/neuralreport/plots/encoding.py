# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Encoding plots: topomaps, evoked butterfly, and the encoding / brain / 3D-sensor comparison widgets."""

from __future__ import annotations

import html
import json
import logging
import typing as tp
import uuid

import numpy as np
from matplotlib import pyplot as plt

from ..cache_urls import figure_asset_url
from ._common import _figure_toolbar_html

if tp.TYPE_CHECKING:
    import mne

logger = logging.getLogger(__name__)


def _opm_coil_types() -> set[int]:
    """Coil types MNE recognises as OPM sensors."""
    from mne.io.constants import FIFF

    return {
        FIFF.FIFFV_COIL_QUSPIN_ZFOPM_MAG,
        FIFF.FIFFV_COIL_QUSPIN_ZFOPM_MAG2,
        FIFF.FIFFV_COIL_FIELDLINE_OPM_MAG_GEN1,
        FIFF.FIFFV_COIL_KERNEL_OPM_MAG_GEN1,
    }


def _with_opm_coils(info: mne.Info) -> mne.Info:
    """Mark colocated magnetometers as OPM coils when the coil type was lost.

    MNE recognises OPM sensors (and merges their colocated axes) by
    ``coil_type`` only, but an ``Info`` rebuilt from a neuro cache written before
    neuralset stored coil types carries the default magnetometer coil.
    Conventional (SQUID) magnetometers are never colocated, so colocated
    magnetometers can only be OPM axes.  Returns *info* unchanged when it
    already has an OPM coil or no colocated magnetometers, else a copy.
    """
    from mne.io.constants import FIFF

    opm_coils = _opm_coil_types()
    mags = [
        i
        for i, ch in enumerate(info["chs"])
        if ch["kind"] == FIFF.FIFFV_MEG_CH and ch["unit"] == FIFF.FIFF_UNIT_T
    ]
    if not mags or any(info["chs"][i]["coil_type"] in opm_coils for i in mags):
        return info
    pos = np.round([info["chs"][i]["loc"][:3] for i in mags], 6)
    if np.unique(pos, axis=0).shape[0] == len(mags):
        return info  # no colocated magnetometers
    info = info.copy()
    for i in mags:
        info["chs"][i]["coil_type"] = FIFF.FIFFV_COIL_QUSPIN_ZFOPM_MAG2
    return info


def _topomap_head_frame(
    info: mne.Info,
) -> tuple[mne.Info, tuple[float, float, float, float] | None]:
    """Put registered OPM sensors in head coordinates for the topomap.

    MNE's MEG topomap projects the device-frame ``ch["loc"]`` positions and only
    shifts the head sphere within the device x/y plane by ``dev_head_t``.  That
    suits SQUID helmets, whose device z axis runs up through the head, but OPM
    device frames can be tilted well away from it.  For OPM recordings with a
    head registration, this applies ``dev_head_t`` to the device-frame (MEG)
    positions and coil orientations, leaving head-frame channels as they are,
    and uses MNE's default head-frame sphere (centred on the
    fiducial plane, ``HEAD_SIZE_DEFAULT`` radius), so the nasion and
    preauricular points land on the drawn nose and ears.  MNE would otherwise
    fit a sphere to any extra digitisation points, which for OPM pen points
    are often all on the face.

    Returns ``(info, sphere)``: a copy in head coordinates plus the sphere, or
    *info* unchanged and ``None`` (MNE's default) for non-OPM channels or an
    identity / missing ``dev_head_t``.
    """
    import mne
    from mne.defaults import HEAD_SIZE_DEFAULT
    from mne.io.constants import FIFF

    trans = info["dev_head_t"]
    if trans is None or np.allclose(trans["trans"], np.eye(4)):
        return info, None
    if not any(ch["coil_type"] in _opm_coil_types() for ch in info["chs"]):
        return info, None
    rot, shift = trans["trans"][:3, :3], trans["trans"][:3, 3]
    info = info.copy()
    for ch in info["chs"]:
        # MEG locations are device-frame; EEG and the like already in head.
        if ch["coord_frame"] != FIFF.FIFFV_COORD_DEVICE:
            continue
        loc = ch["loc"]
        loc[:3] = rot @ loc[:3] + shift
        for k in (3, 6, 9):  # coil orientation axes
            loc[k : k + 3] = rot @ loc[k : k + 3]
    info["dev_head_t"] = mne.transforms.Transform("meg", "head", np.eye(4))
    return info, (0.0, 0.0, 0.0, HEAD_SIZE_DEFAULT)


def _project_encoding_scores(
    scores_np: np.ndarray,
    info: mne.Info | None,
    ch_names: list[str] | None = None,
) -> tuple[np.ndarray | None, mne.Info | None]:
    """Align a named score axis to the recording's channel order."""
    if info is None or ch_names is None:
        return None, None
    values = np.asarray(scores_np, dtype=float)
    names = info.ch_names
    if (
        values.shape != (len(ch_names),)
        or len(set(ch_names)) != len(ch_names)
        or not names
        or len(set(names)) != len(names)
    ):
        return None, None
    by_name = dict(zip(ch_names, values, strict=True))
    if not all(name in by_name for name in names):
        return None, None
    return np.array([by_name[name] for name in names]), info


def _spatial_channel_picks(info: mne.Info) -> list[int]:
    """Channels with finite, non-sentinel positions in a known head frame."""
    from mne.io.constants import FIFF

    trans = info["dev_head_t"]
    device_registered = False
    if trans is not None and (trans["from"], trans["to"]) == (
        FIFF.FIFFV_COORD_DEVICE,
        FIFF.FIFFV_COORD_HEAD,
    ):
        matrix = np.asarray(trans["trans"])
        rotation = matrix[:3, :3]
        device_registered = bool(
            np.isfinite(matrix).all()
            and np.allclose(matrix[3], [0, 0, 0, 1])
            and np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
            and np.isclose(np.linalg.det(rotation), 1)
        )
    return [
        i
        for i, ch in enumerate(info["chs"])
        if np.isfinite(ch["loc"][:3]).all()
        and np.any(ch["loc"][:3] != 0)
        and (
            ch["coord_frame"] == FIFF.FIFFV_COORD_HEAD
            or (ch["coord_frame"] == FIFF.FIFFV_COORD_DEVICE and device_registered)
        )
    ]


def _topomap_inputs(
    scores: np.ndarray, info: mne.Info | None, ch_names: list[str] | None
) -> tuple[np.ndarray, mne.Info] | None:
    import mne

    values, info = _project_encoding_scores(scores, info, ch_names)
    if values is None or info is None:
        return None
    scalp = {"eeg", "mag", "grad"}
    types = info.get_channel_types()
    picks = [
        i
        for i in _spatial_channel_picks(info)
        if types[i] in scalp and np.isfinite(values[i])
    ]
    if not picks:
        return None
    return values[picks], mne.pick_info(info, picks)


def _encoding_topomap_figure(
    scores_np: np.ndarray,
    info: mne.Info | None,
    title: str = "",
    metric_name: str = "",
    ch_names: list[str] | None = None,
) -> plt.Figure:
    """Encoding topomap with a colorbar.

    Renders through :meth:`mne.Evoked.plot_topomap`, which merges colocated
    channels (MNE >= 1.13): a triaxial OPM layout gives two maps, the signed
    *radial* channel and the RMS of the *tangential* ones, and MEGIN
    planar-gradiometer pairs merge by RMS.  Other layouts give one map; a mixed
    system shows MNE's first channel type (magnetometers for MEGIN).
    Registered OPM sensors are first put in head coordinates
    (:func:`_topomap_head_frame`) and drawn as solid dots.  Colour limits and colormaps are MNE's,
    per map: symmetric and diverging for signed maps, from zero and sequential
    for merged (RMS) maps; each map has its own colorbar labelled with
    *metric_name*.  Returns a small placeholder figure when *info* / sensor positions are
    unavailable.

    Parameters
    ----------
    scores_np : np.ndarray, shape (n_channels,)
        Per-channel scores to visualise.
    info : mne.Info or None
        MNE channel info providing sensor positions.
    title : str
        Title shown above the topomap.
    metric_name : str
        Colorbar label.
    ch_names : list of str or None
        Ordered channel names for *scores_np*, used to realign to *info*.
    """
    import mne

    inputs = _topomap_inputs(scores_np, info, ch_names)
    if inputs is not None:
        values, proj_info = inputs
        topo_info, sphere = _topomap_head_frame(proj_info)
        evoked = mne.EvokedArray(values[:, np.newaxis], topo_info, tmin=0)
        types = set(evoked.get_channel_types())
        try:
            # MNE plots one channel type, its first of mag, grad, eeg, ...
            fig = evoked.plot_topomap(
                times=[0.0],
                sphere=sphere,  # None: MNE's default head sphere
                # MNE's default sensor marks are 0.5 pt rings, which vanish for
                # a sparse OPM array's isolated sensors; draw solid dots there
                sensors="k." if sphere is not None else True,
                # scores are unitless: no scaling, the metric as the unit (a
                # non-default scaling makes MNE read the unit from "misc")
                scalings=dict.fromkeys(types, 1.0),
                units={**dict.fromkeys(types, metric_name), "misc": metric_name},
                contours=4,
                # empty time label; MNE still prefixes the "radial" /
                # "tangential" group label (time_format="" would drop it)
                time_format="%.0s",
                cbar_fmt="%.2f",  # scores such as r are small; %3.1f shows 0.0
                size=2.5,  # inches per map (MNE's default 1 is too small to read)
                show=False,
            )
            if title:
                fig.suptitle(title)
            return fig
        except Exception as exc:  # pragma: no cover
            logger.warning("Encoding topomap failed (%s): %s", title, exc)

    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    reason = (
        "\n(channel identity or sensor geometry unavailable)" if inputs is None else ""
    )
    ax.text(
        0.5,
        0.5,
        f"topomap unavailable{reason}",
        ha="center",
        va="center",
        fontsize=10,
        color="gray",
    )
    ax.set_axis_off()
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


#: Pixels per side of the head-normalized grid topomaps are averaged on.
_HEAD_GRID_RES = 64

#: Half-width of that grid in head radii: a little past the head outline.
_HEAD_GRID_MARGIN = 1.1


def _encoding_head_grid(
    scores_np: np.ndarray,
    info: mne.Info | None,
    ch_names: list[str] | None = None,
    res: int = _HEAD_GRID_RES,
) -> np.ndarray | None:
    """The encoding topomap resampled onto a head-normalized ``res x res`` grid.

    Interpolates exactly as :func:`_encoding_topomap_figure` does, then reads
    MNE's image back in head radii (``[-1.1, 1.1]`` on both axes, nose up, row 0 at
    the back of the head), so maps from different sensor layouts can be averaged
    pixel by pixel.  Pixels off the interpolated map, or more than
    :data:`_HEAD_GRID_MARGIN` head radii out, are NaN; the margin lets a
    renderer clip the map to the head circle without a ragged edge.  Only MNE's first map is kept (the radial one for triaxial OPM).
    Returns ``None`` when no topomap can be drawn.
    """
    import mne

    inputs = _topomap_inputs(scores_np, info, ch_names)
    if inputs is None:
        return None
    values, proj_info = inputs
    topo_info, sphere = _topomap_head_frame(proj_info)
    evoked = mne.EvokedArray(values[:, np.newaxis], topo_info, tmin=0)
    types = set(evoked.get_channel_types())
    try:
        fig = evoked.plot_topomap(
            times=[0.0],
            sphere=sphere,
            sensors=False,
            contours=0,
            colorbar=False,
            scalings=dict.fromkeys(types, 1.0),
            res=res,
            show=False,
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("Encoding head grid failed: %s", exc)
        return None
    try:
        ax = fig.axes[0]
        if not ax.images or not ax.lines:
            return None
        image = ax.images[0]
        data: np.ndarray = np.ma.filled(
            np.ma.asarray(image.get_array(), dtype=float), np.nan
        )
        left, right, bottom, top = image.get_extent()
        # The head outline is the longest line MNE draws (nose and ears are
        # short), so it gives the drawn head's center and radius in plot units.
        head = max(ax.lines, key=lambda line: len(line.get_xdata()))
        hx, hy = np.asarray(head.get_xdata()), np.asarray(head.get_ydata())
    finally:
        plt.close(fig)
    cx, cy = (hx.max() + hx.min()) / 2, (hy.max() + hy.min()) / 2
    radius = (hx.max() - hx.min()) / 2
    if image.origin == "upper":
        data = data[::-1]
    u = np.linspace(-_HEAD_GRID_MARGIN, _HEAD_GRID_MARGIN, res)
    cols = np.floor((cx + u * radius - left) / (right - left) * data.shape[1])
    rows = np.floor((cy + u * radius - bottom) / (top - bottom) * data.shape[0])
    col_ok = (cols >= 0) & (cols < data.shape[1])
    row_ok = (rows >= 0) & (rows < data.shape[0])
    grid = np.full((res, res), np.nan)
    rr, cc = np.ix_(np.flatnonzero(row_ok), np.flatnonzero(col_ok))
    grid[rr, cc] = data[rows[row_ok].astype(int)[:, None], cols[col_ok].astype(int)]
    grid[np.hypot(*np.meshgrid(u, u)) > _HEAD_GRID_MARGIN] = np.nan
    return grid


def _evoked_butterfly_figure(
    evoked: mne.Evoked,
    *,
    title: str = "",
    native: bool = False,
    ylim: dict[str, list[float]] | None = None,
) -> plt.Figure:
    """Evoked butterfly plot via :meth:`mne.Evoked.plot` (spatial colors + GFP).

    Each trace is one channel coloured by sensor position (``spatial_colors=True``)
    with the global field power overlaid (``gfp=True``); registered OPM sensors
    are placed in head coordinates (:func:`_topomap_head_frame`).  With
    ``native=True`` the
    evoked is in SI units and MNE's default scalings/units apply (fT for
    magnetometers, fT/cm for gradiometers, µV for EEG).  Otherwise it is still in
    the neuro extractor's scaled units (e.g. ``RobustScaler``), so per-channel-type
    ``scalings`` are overridden to 1 and the y-axis is labelled
    ``"Arbitrary Units (AU)"``.

    Parameters
    ----------
    evoked : mne.Evoked
        Trial-averaged response to plot.
    title : str
        Title shown above the plot (per channel type).
    native : bool
        Whether ``evoked`` is in native (SI) units.
    ylim : dict or None
        Per-channel-type y-limits in the plotted units, passed to
        :meth:`mne.Evoked.plot` (e.g. to share one range across panels).
    """
    # Incomplete or unregistered geometry must not drop signal traces or color
    # them as if their locations were known.
    spatial_colors = len(_spatial_channel_picks(evoked.info)) == len(evoked.ch_names)
    head_info, sphere = (
        _topomap_head_frame(evoked.info) if spatial_colors else (evoked.info, None)
    )
    if sphere is not None:
        evoked = evoked.copy()
        for ch, head_ch in zip(evoked.info["chs"], head_info["chs"]):
            ch["loc"][:] = head_ch["loc"]
            ch["coil_type"] = head_ch["coil_type"]
        evoked.info["dev_head_t"] = head_info["dev_head_t"]

    ch_types = sorted(set(evoked.get_channel_types()))
    if native:
        scalings, units = None, None  # MNE defaults: fT, fT/cm, µV, ...
    else:
        scalings = dict.fromkeys(ch_types, 1.0)
        units = dict.fromkeys(ch_types, "Arbitrary Units (AU)")
    titles = dict.fromkeys(ch_types, title) if title else None
    return evoked.plot(
        spatial_colors=spatial_colors,
        gfp=True,
        scalings=scalings,
        units=units,
        titles=titles,
        ylim=ylim,
        sphere=sphere,
        show=False,
    )


def _figure_switch_attr(**cfg: str | None) -> str:
    """Build the ``x-data="figureSwitch(...)"`` config for a switch ``<select>``.

    The config (base URL, swap target/extension, toolbar button ids, download
    filename parts) travels as a JSON-serialized, HTML-escaped attribute value,
    so a hostile ``base_url``/``label`` stays a JSON *data* value and is never
    interpolated into a JS code context (defense-in-depth against breaking out
    of an inline handler).  Keys with a ``None`` value are dropped.
    """
    payload = {key: value for key, value in cfg.items() if value is not None}
    return html.escape(json.dumps(payload))


def _panel_title_html(title: str, *, extra_style: str = "") -> str:
    """The bold, centred heading row above a figure panel."""
    return f"""<div style="display:flex; align-items:center; justify-content:center;
                min-height:31px; margin-bottom:4px; font-weight:600;{extra_style}">
      {html.escape(title)}
    </div>"""


def _encoding_comparison_html(
    default_short_id: str,
    entries: list[dict[str, str]],
    *,
    base_url: str,
    label: str = "encoding",
    n_participants: int | None = None,
    has_grand_average: bool = True,
) -> str:
    """Side-by-side topomaps: fixed grand average vs a selectable participant.

    Images load from *base_url* (the report-relative URL of the exca-cached figure
    directory, e.g. ``.cache/.../encoding-<hash>``).  SVG in ``<img>`` needs no
    fetch, so it works over ``file://`` too.  The participant dropdown is
    right-aligned above the right-hand (participant) panel; an Alpine
    ``figureSwitch`` component swaps that image while the left grand-average image
    stays fixed.

    Parameters
    ----------
    default_short_id : str
        Short ID whose topomap is shown on the right initially.
    entries : list of dict
        ``[{"short_id", "label"}, ...]`` for the participant dropdown.
    base_url : str
        Report-relative URL of the cached figure directory holding the SVGs
        (``grand_average.svg`` and one ``<short_id>.svg`` per participant), with
        no trailing slash.
    label : str
        Lower-case section label used in the image ``alt`` text.
    n_participants : int or None
        Number of participants in the grand average.  Taken from the analysed
        participant set, not from *entries*: a participant whose panel failed
        to render is missing from *entries* but still in the grand average.
        ``None`` (unknown) keeps the side-by-side layout.

    Returns
    -------
    str
        An HTML fragment (select + two side-by-side ``<img>`` panels + handler).
        With one participant (*n_participants* is 1, so the grand average is
        identical to it) only the participant's panel is shown, titled, with no
        dropdown.
    """
    no_average = (
        "<p><em>Grand average withheld: compatible geometry or source data could not be verified for all participants.</em></p>"
        if not has_grand_average
        else ""
    )
    if len(entries) == 1 and (n_participants == 1 or not has_grand_average):
        (entry,) = entries
        sid = entry["short_id"]
        src = figure_asset_url(base_url, f"{sid}.svg")
        toolbar = _figure_toolbar_html(src, f"{sid}_{label}.svg")
        return f"""{no_average}
<div style="display:flex; flex-wrap:wrap; gap:16px; align-items:flex-start;">
  <figure style="margin:0; flex:1 1 360px; max-width:520px;">
    {_panel_title_html(entry["label"])}
    {toolbar}
    <img src="{html.escape(src)}"
         alt="{html.escape(entry["label"])} {html.escape(label)} panel"
         style="width:100%; height:auto;">
  </figure>
</div>
"""
    uid = uuid.uuid4().hex[:8]
    sel_id = f"enc-select-{uid}"
    img_id = f"enc-img-{uid}"
    options = "".join(
        f'<option value="{html.escape(e["short_id"])}"'
        + (" selected" if e["short_id"] == default_short_id else "")
        + f">{html.escape(e['label'])}</option>"
        for e in entries
    )
    ga_src = figure_asset_url(base_url, "grand_average.svg")
    default_src = figure_asset_url(base_url, f"{default_short_id}.svg")
    ga_toolbar = _figure_toolbar_html(ga_src, f"grand_average_{label}.svg")
    part_toolbar = _figure_toolbar_html(
        default_src,
        f"{default_short_id}_{label}.svg",
        button_id_suffix=uid,
    )
    # The dropdown swaps the participant image and repoints the toolbar buttons.
    # It is an Alpine ``figureSwitch`` component (registered via ``Alpine.data()``);
    # all URL/filename parts travel as a JSON-serialized, HTML-escaped config
    # value, so nothing is interpolated into a JS code context.
    fs_attr = _figure_switch_attr(
        base=base_url,
        swapTarget=img_id,
        swapExt=".svg",
        toolbarExt=".svg",
        dlBtn=f"dl-btn-{uid}",
        copyBtn=f"copy-btn-{uid}",
        fileSuffix=f"_{label}.svg",
    )
    grand_panel = (
        f"""
  <figure style="margin:0; flex:1 1 360px; max-width:520px;">
    {_panel_title_html("Grand Average")}
    {ga_toolbar}
    <img src="{html.escape(ga_src)}" alt="Grand average {html.escape(label)} panel"
         style="width:100%; height:auto;">
  </figure>"""
        if has_grand_average
        else ""
    )
    return f"""{no_average}
<div style="display:flex; flex-wrap:wrap; gap:16px; align-items:flex-start;">
  {grand_panel}
  <figure style="margin:0; flex:1 1 360px; max-width:520px;">
    <div style="display:flex; align-items:center; justify-content:flex-end;
                gap:8px; min-height:31px; margin-bottom:4px;">
      <label for="{sel_id}" style="font-weight:600; margin:0;">Select:</label>
      <select id="{sel_id}" class="form-select form-select-sm figure-switch"
              style="width:auto; min-width:140px;"
              x-data="figureSwitch({fs_attr})" @change="swap($event.target.value)">
        {options}
      </select>
    </div>
    {part_toolbar}
    <img id="{img_id}" src="{html.escape(default_src)}"
         alt="Participant {html.escape(label)} panel" style="width:100%; height:auto;">
  </figure>
</div>
"""


def _brain_comparison_html(
    default_short_id: str,
    entries: list[dict[str, str]],
    *,
    base_url: str,
    label: str = "encoding",
    n_participants: int | None = None,
) -> str:
    """Stacked brain panels: fixed grand average above a selectable participant.

    The fMRI analogue of :func:`_encoding_comparison_html`.  Each panel is an
    ``<iframe>`` loading a standalone nilearn surface stat-map page from
    *base_url* (the report-relative URL of the exca-cached figure directory, e.g.
    ``.cache/.../encoding-<hash>``), holding ``grand_average.html`` and one
    ``<short_id>.html`` per participant.  Each page shows both hemispheres
    (lateral + medial views), and the two panels are stacked — grand average on
    top, individual results below.  The dropdown swaps the lower iframe's ``src``
    while the grand-average iframe stays fixed.  Because the panels are fetched
    ``<iframe>`` documents, the report must be served over HTTP (e.g.
    ``python -m http.server``) for them to load.

    Parameters
    ----------
    default_short_id : str
        Short ID whose surface is shown on the right initially.
    entries : list of dict
        ``[{"short_id", "label"}, ...]`` for the participant dropdown.
    base_url : str
        Report-relative URL of the cached figure directory holding the pages
        (``grand_average.html`` and one ``<short_id>.html`` per participant), with
        no trailing slash.
    label : str
        Lower-case section label used in the iframe ``title`` text.
    n_participants : int or None
        Number of participants in the grand average (see
        :func:`_encoding_comparison_html`).

    Returns
    -------
    str
        An HTML fragment (two stacked ``<iframe>`` panels + select + handler).
        With one participant (*n_participants* is 1) only that participant's
        panel is shown, titled, with no dropdown.
    """
    uid = uuid.uuid4().hex[:8]
    if n_participants == 1 and len(entries) == 1:
        (entry,) = entries
        src = figure_asset_url(base_url, f"{entry['short_id']}.html")
        return f"""
<div style="display:flex; flex-direction:column; gap:8px;">
  <figure style="margin:0; width:100%;">
    {_panel_title_html(entry["label"], extra_style=" font-size:1.05em;")}
    <iframe sandbox src="{html.escape(src)}"
            title="{html.escape(entry["label"])} {html.escape(label)} brain surface"
            style="width:100%; height:430px; border:0;"></iframe>
  </figure>
</div>
"""
    sel_id = f"brain-select-{uid}"
    frame_id = f"brain-frame-{uid}"
    options = "".join(
        f'<option value="{html.escape(e["short_id"])}"'
        + (" selected" if e["short_id"] == default_short_id else "")
        + f">{html.escape(e['label'])}</option>"
        for e in entries
    )
    ga_src = figure_asset_url(base_url, "grand_average.html")
    default_src = figure_asset_url(base_url, f"{default_short_id}.html")
    # Isolated frames use a fixed viewport rather than parent DOM sizing.
    fs_attr = _figure_switch_attr(
        base=base_url,
        swapTarget=frame_id,
        swapExt=".html",
    )
    return f"""
<div style="display:flex; flex-direction:column; gap:8px;"
     x-data="figureSwitch({fs_attr})">
  <figure style="margin:0; width:100%;">
    <div style="display:flex; align-items:center; justify-content:center;
                min-height:31px; margin-bottom:4px; font-weight:600; font-size:1.05em;">
      Grand Average
    </div>
    <iframe sandbox src="{html.escape(ga_src)}"
            title="Grand average {html.escape(label)} brain surface"
            style="width:100%; height:430px; border:0;"></iframe>
  </figure>
  <figure style="margin:0; width:100%;">
    <div style="display:flex; align-items:center; justify-content:center;
                gap:8px; min-height:31px; margin-bottom:4px;">
      <label for="{sel_id}" style="font-weight:600; font-size:1.05em; margin:0;">Select:</label>
      <select id="{sel_id}" class="form-select form-select-sm figure-switch"
              style="width:auto; min-width:140px;"
              @change="swap($event.target.value)">
        {options}
      </select>
    </div>
    <iframe sandbox id="{frame_id}" src="{html.escape(default_src)}"
            title="Individual results {html.escape(label)} brain surface"
            style="width:100%; height:430px; border:0;"></iframe>
  </figure>
</div>
"""


def _sensor3d_widget_html(
    default_short_id: str,
    entries: list[dict[str, str]],
    *,
    base_url: str,
) -> str:
    """Dropdown-only per-participant 3D sensor widget.

    Unlike :func:`_brain_comparison_html` there is no fixed "grand average"
    companion — a 3D sensor layout has no natural group average, so each
    participant's own recorded geometry (and bad-channel highlight) is shown on
    its own.  A single ``<iframe>`` loads the selected participant's interactive
    Plotly page (``<short_id>.html``), and a download/copy toolbar points at the
    matching static twin (``<short_id>.svg``); both swap together via the
    dropdown's Alpine ``figureSwitch`` component.

    Parameters
    ----------
    default_short_id : str
        Short ID shown initially.
    entries : list of dict
        ``[{"short_id", "label"}, ...]`` for the dropdown, in display order.
    base_url : str
        Report-relative URL of the cached figure directory (no trailing slash)
        holding ``<short_id>.html`` / ``<short_id>.svg`` pairs.

    Returns
    -------
    str
        An HTML fragment (toolbar + select + single ``<iframe>`` + handler).
        With a single participant the dropdown is replaced by its label.
    """
    uid = uuid.uuid4().hex[:8]
    sel_id = f"s3d-select-{uid}"
    frame_id = f"s3d-frame-{uid}"
    options = "".join(
        f'<option value="{html.escape(e["short_id"])}"'
        + (" selected" if e["short_id"] == default_short_id else "")
        + f">{html.escape(e['label'])}</option>"
        for e in entries
    )
    frame_src = figure_asset_url(base_url, f"{default_short_id}.html")
    toolbar = _figure_toolbar_html(
        figure_asset_url(base_url, f"{default_short_id}.svg"),
        f"sensor_3d_{default_short_id}.svg",
        button_id_suffix=uid,
    )
    # Self-contained Alpine ``figureSwitch`` component: the dropdown swaps the
    # iframe to ``<base>/<value>.html`` and repoints the toolbar at
    # ``<base>/<value>.svg`` (download name ``sensor_3d_<value>.svg``). The base
    # URL travels as a JSON-serialized, HTML-escaped config value, never inline
    # JS.
    fs_attr = _figure_switch_attr(
        base=base_url,
        swapTarget=frame_id,
        swapExt=".html",
        toolbarExt=".svg",
        dlBtn=f"dl-btn-{uid}",
        copyBtn=f"copy-btn-{uid}",
        filePrefix="sensor_3d_",
        fileSuffix=".svg",
    )
    if len(entries) == 1:
        header = _panel_title_html(entries[0]["label"])
    else:
        header = f"""<div style="display:flex; align-items:center; justify-content:flex-end;
              gap:8px; min-height:31px;">
    <label for="{sel_id}" style="font-weight:600; margin:0;">Select:</label>
    <select id="{sel_id}" class="form-select form-select-sm figure-switch"
            style="width:auto; min-width:140px;"
            x-data="figureSwitch({fs_attr})" @change="swap($event.target.value)">
      {options}
    </select>
  </div>"""
    return f"""
<div style="display:flex; flex-direction:column; gap:8px;">
  {header}
  {toolbar}
  <iframe sandbox="allow-scripts" id="{frame_id}" src="{html.escape(frame_src)}"
          title="3D sensor locations"
          style="width:100%; height:600px; border:none;"></iframe>
</div>
"""

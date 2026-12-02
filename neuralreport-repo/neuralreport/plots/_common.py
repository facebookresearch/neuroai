# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared helpers for the plots subpackage: figure toolbar, participant id handling, score reshaping."""

from __future__ import annotations

import functools
import html
import typing as tp

if tp.TYPE_CHECKING:
    import pandas as pd
    import xarray


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def plotly_cdn_url() -> str:
    """CDN URL of the plotly.js build the figure fragments already load.

    Every figure is embedded with ``include_plotlyjs="cdn"``, so the version on
    the page is whichever one the installed ``plotly`` package pins -- not a
    number we choose.  Widgets that load plotly themselves (the events browser)
    must therefore ask for *this* URL rather than their own pin, or a page whose
    figures have not loaded yet ends up with a second, different major version.
    """
    from plotly.offline import get_plotlyjs_version

    return f"https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"


def _plot_text(value: object) -> str:
    """Encode a plain label for Plotly's rich-text fields, not an HTML attribute."""
    return html.escape(str(value), quote=False)


def _responsive_plot_html(fig: tp.Any, *, max_size: tuple[int, int]) -> str:
    """Render responsive plot HTML with a desktop size cap."""
    width, height = max_size
    fragment = fig.to_html(
        full_html=False,
        include_plotlyjs="cdn",
        config={"displayModeBar": False, "responsive": True},
        default_width="100%",
        default_height=f"var(--responsive-plot-height, {height}px)",
    )
    return (
        f'<div class="responsive-plot" style="width:100%;max-width:{width}px;min-width:0;'
        f'--plot-height-ratio:{height / width};--plot-max-height:{height}px;">'
        f"{fragment}</div>"
    )


def _figure_toolbar_html(
    src: str,
    filename: str,
    *,
    copyable: bool = True,
    button_id_suffix: str | None = None,
) -> str:
    """Return a small download / copy-image toolbar for a static figure file.

    Renders a ``.figure-toolbar`` bar with a "Download" button (always) and a
    "Copy image" button (when *copyable*), both carrying ``data-src`` /
    ``data-filename`` attributes the delegated handlers in ``report.js`` act on.
    ``src`` must point at a *static* image file (SVG); the copy handler
    rasterizes it to PNG for the clipboard. Interactive-only panels (e.g. the
    fMRI brain surfaces) have no static twin and so should not use this.

    Parameters
    ----------
    src : str
        Report-relative URL of the static image file (e.g.
        ``.cache/.../decoding.svg``).
    filename : str
        Suggested download filename (e.g. ``"decoding.svg"``).
    copyable : bool
        Whether to include the "Copy image" button (default ``True``).
    button_id_suffix : str or None
        Optional id suffix so a participant dropdown's ``onchange`` handler can
        find and rewrite these buttons' ``data-src`` (see
        :func:`_encoding_comparison_html`). When given, the download button gets
        ``id="dl-btn-<suffix>"`` and the copy button ``id="copy-btn-<suffix>"``.
    """
    src_e = html.escape(src)
    fn_e = html.escape(filename)
    dl_id = f' id="dl-btn-{button_id_suffix}"' if button_id_suffix else ""
    copy_id = f' id="copy-btn-{button_id_suffix}"' if button_id_suffix else ""
    copy_btn = (
        f'<button type="button" class="copy-img-btn"{copy_id} '
        f'data-src="{src_e}" data-filename="{fn_e}">Copy image</button>'
        if copyable
        else ""
    )
    return (
        '<div class="figure-toolbar">'
        f"{copy_btn}"
        f'<button type="button" class="download-img-btn"{dl_id} '
        f'data-src="{src_e}" data-filename="{fn_e}">Download</button>'
        "</div>"
    )


def _to_time_df(scores: xarray.DataArray) -> pd.DataFrame:
    """Convert *scores* to a flat dataframe, normalising the x-axis to ``"train_time"``.

    Three score shapes feed the decoding curve renderers, each with a different
    name for the same "time relative to the trigger" axis:

    * the :mod:`neuralreport._analysis` ``SlidingWindow`` outputs a ``"time"`` dimension
      (the collapsed train/test diagonal), and
    * the ``StepwiseMapper`` outputs a ``"lag"`` dimension (seconds of stimulus
      latency, one independent fit per lag).

    :mod:`plots` uses ``"train_time"`` as the column name throughout, so both
    ``"time"`` and ``"lag"`` are normalised to it here. The lag axis is
    post-stimulus latency, so it plots on the same time-relative x-axis as an
    epoch-locked decoding curve.
    """

    df = scores.to_dataframe("score").reset_index()
    if "train_time" not in df.columns:
        for alias in ("time", "lag"):
            if alias in df.columns:
                df = df.rename(columns={alias: "train_time"})
                break
    return df


# ---------------------------------------------------------------------------
# Encoding / TRF shared helpers
# ---------------------------------------------------------------------------


def _reduce_scores(
    scores: xarray.DataArray,
    keep_dims: tp.Collection[str],
) -> xarray.DataArray:
    """Average *scores* over every dimension not listed in *keep_dims*.

    Parameters
    ----------
    scores : xarray.DataArray
        Input scores array with arbitrary named dimensions.
    keep_dims : collection of str
        Dimension names to preserve; all others are averaged out.

    Returns
    -------
    xarray.DataArray
        Reduced array retaining only the *keep_dims* dimensions.
    """
    for d in list(scores.dims):
        if d not in keep_dims:
            scores = scores.mean(dim=[d])
    return scores

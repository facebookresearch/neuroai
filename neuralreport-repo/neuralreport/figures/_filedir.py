# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Exca serialization handler that stores a ``{filename: content}`` dir.

:class:`FileDir` is registered via ``@DumpContext.register`` (by class name, so
a ``MapInfra`` selects it with ``cache_type="FileDir"``).  One cached entry can
therefore hold a whole comparison-panel set (grand average + one file per
participant), which is what lets a shared colour scale be computed in a single
call.  :func:`_fig_to_svg` is the matplotlib -> SVG-string helper the panel
renderers use to fill such a mapping.
"""

import io
import shutil
import typing as tp

from exca import utils
from exca.cachedict import DumpContext


@DumpContext.register
class FileDir:
    """Store a ``{filename: text-content}`` mapping as a directory of files.

    The serialized value is a mapping from a (extension-carrying) file name -
    e.g. ``"grand_average.svg"`` or ``"p01.html"`` - to its text content.  All
    files for one cache entry are written into a single per-key directory under
    the cache's ``data/`` folder, and ``__load_from_info__`` returns that
    directory path so callers can build URLs to the individual files.

    Registered by class name, so a ``MapInfra`` selects it with
    ``cache_type="FileDir"``.
    """

    @classmethod
    def __dump_info__(cls, ctx: DumpContext, value: tp.Any) -> dict[str, tp.Any]:
        if not isinstance(value, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in value.items()
        ):
            raise TypeError(
                f"FileDir expects a dict of {{filename: str-content}}, got {type(value)}"
            )
        name = ctx.key_path()  # relative dir name under data/ (parent created)
        dirpath = ctx.folder / name
        dirpath.mkdir(parents=True, exist_ok=True)
        for filename, content in value.items():
            fp = dirpath / filename
            with utils.temporary_save_path(fp) as tmp:
                tmp.write_text(content, encoding="utf-8")
        return {"filename": name}

    @classmethod
    def __load_from_info__(cls, ctx: DumpContext, filename: str) -> tp.Any:
        # Return the directory holding the cached files (callers build URLs to
        # the individual files inside it).
        return ctx.folder / filename

    @classmethod
    def __delete_info__(cls, ctx: DumpContext, filename: str) -> None:
        dirpath = ctx.folder / filename
        if dirpath.is_dir():
            shutil.rmtree(dirpath)


def _fig_to_svg(fig: tp.Any) -> str:
    """Serialize a matplotlib figure to an SVG string and always close it.

    MNE's interactive plots (e.g. ``evoked.plot``'s ``SpanSelector``) attach
    draw-time blit callbacks that call ``canvas.copy_from_bbox`` — unsupported by
    the non-blitting SVG canvas — so the ``draw_event`` callbacks are dropped
    before serializing (the output is static, so interactivity is irrelevant).
    """
    from matplotlib import pyplot as plt

    try:
        registry = getattr(fig.canvas, "callbacks", None)
        if registry is not None:
            for cid in list(registry.callbacks.get("draw_event", {})):
                registry.disconnect(cid)
        buf = io.BytesIO()
        fig.savefig(buf, format="svg", bbox_inches="tight")
        return buf.getvalue().decode("utf-8")
    finally:
        plt.close(fig)


def _wrap_html5_fragment(fragment: str) -> str:
    """Wrap an HTML *fragment* in a minimal, standalone HTML5 document.

    Used for the per-section interactive pages (decoding grand average, brain
    surfaces) that are cached as standalone ``.html`` files and linked by URL.
    """
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "</head><body style='margin:0;'>" + fragment + "</body></html>"
    )

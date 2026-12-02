# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import os
import stat
from pathlib import Path

from neuralfetch._explorer import renderer

from . import _assets, _output, _utils, index


def build_explorer(output_dir: str | Path, *, config: dict | None = None) -> str:
    """Write the build-only study fragment and return the generated HTML."""
    explorer = renderer.StudyInfoSummaries.model_validate(
        {} if config is None else config
    )
    explorer = renderer.StudyInfoSummaries.model_validate(
        explorer.model_dump() | {"report_index_url": "index.html"}
    )
    html = explorer.render_html_fragment(preview_html=index.study_preview_actions())
    assets = _assets.static_bundle_contents()
    path = Path(output_dir).expanduser()
    if ".." in path.parts:
        raise ValueError("Explorer output must not contain parent traversal")
    root = path.absolute()
    with _output.open_existing_directory(Path(root.anchor), root) as root_fd:
        _validate_output_file(root_fd, index.EXPLORER_FRAGMENT)
        with contextlib.ExitStack() as stack:
            try:
                static_fd = stack.enter_context(
                    _output.open_existing_directory(
                        root_fd, Path(_assets.STATIC_DIR_NAME)
                    )
                )
            except FileNotFoundError:
                pass
            else:
                for name in assets:
                    _validate_output_file(static_fd, name)
        with _utils.shared_umask(root):
            _assets._write_static_bundle_at(root_fd)
            _output.write_text_at(root_fd, index.EXPLORER_FRAGMENT, html)
    return html


def _validate_output_file(directory_fd: int, name: str) -> None:
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Explorer output name must be one directory entry")
    try:
        info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(
            f"Explorer output {name!r} must be a regular file, not a symlink"
        )

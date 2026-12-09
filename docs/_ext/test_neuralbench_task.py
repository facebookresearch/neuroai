# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import neuralbench_task
import pytest
import unnamed_datasets


def test_devices_table_takes_the_registry_versions() -> None:
    neuralbench_task._use_throwaway_neuralbench_config()
    from neuralbench import registry  # after the throwaway config

    lines = neuralbench_task.devices_lines(["eeg", "emg"])
    cells = [
        line.split("- ", 1)[1]
        for line in lines
        if line.lstrip().startswith(("* - ", "- "))
    ]
    header, eeg, emg = cells[:6], cells[6:12], cells[12:]
    column = header.index("Version")
    assert eeg[column] == f"v{registry.BENCHMARK_VERSIONS['eeg']}", eeg
    assert emg[column] == "none", emg


@pytest.mark.parametrize(
    "task", ["meg/speech", "ieeg/video"]
)  # unnamed default, unnamed variant
def test_unnamed_datasets_get_the_placeholder(task: str) -> None:
    neuralbench_task._use_throwaway_neuralbench_config()
    text = "\n".join(neuralbench_task.task_lines(*task.split("/"), Path(__file__).parent))
    assert unnamed_datasets.PLACEHOLDER in text
    assert not unnamed_datasets.names_unnamed(text), text

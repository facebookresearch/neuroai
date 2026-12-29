# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import types
import typing as tp
from types import SimpleNamespace

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from neuralset.extractors import ChannelPositions  # noqa: E402
from neuraltrain.pretrain import callbacks  # noqa: E402
from neuraltrain.pretrain.main import Data  # noqa: E402
from neuraltrain.pretrain.model import PretrainedModel, PretrainedModule  # noqa: E402
from neuraltrain.pretrain.utils import FeatureSpec  # noqa: E402

_N_CHANNELS = 8
_N_TIMES = 32
_PATCH = 16
_N_TIME_PATCHES = _N_TIMES // _PATCH


def _tiny_module() -> PretrainedModule:
    neuro = {
        "extractor": {"name": "Pulse"},
        "patchifiers": {
            "space": {
                "name": "NonOverlapping",
                "dim": 1,
                "patch_size": 1,
                "position_extractor": {"name": "ChannelPositions", "n_spatial_dims": 2},
            },
            "time": {"name": "NonOverlapping", "dim": -1, "patch_size": _PATCH},
        },
        "targets": {"patch": {"name": "Reconstruction", "loss": {"name": "MSELoss"}}},
    }
    transformer = {"depth": 1, "heads": 2, "pos_embed": "none"}
    bmc = {
        "tokenizers": {"neuro": neuro},
        "encoder_dim": 32,
        "encoder": transformer,
        "decoder_dim": 32,
        "decoder": transformer,
        "train_masking": {"name": "RandomMask", "mask_ratio": 0.75},
    }
    spec = FeatureSpec(
        kind="continuous",
        in_dim=_N_CHANNELS * _N_TIMES,
        static=False,
        shape=(_N_CHANNELS, _N_TIMES),
        frequency=256.0,
    )
    return PretrainedModel.model_validate(bmc).build(feature_specs={"neuro": spec})


class _FakeModule:
    """Minimal stand-in exposing the ``.model`` attribute the callback reads."""

    def __init__(self, model: PretrainedModule) -> None:
        self.model = model
        self.device = torch.device("cpu")


def test_train_masking_monitor_registers_and_builds() -> None:
    cfg = callbacks.CallbackConfig.model_validate(
        {"name": "TrainMaskingMonitor", "every_n_steps": 25, "max_channels": 4}
    )
    assert isinstance(cfg, callbacks.TrainMaskingMonitor)
    assert cfg.every_n_steps == 25 and cfg.max_channels == 4
    assert isinstance(cfg.build(), callbacks._TrainMaskingMonitor)


def test_masked_example_returns_channel_time_and_mask() -> None:
    module = _FakeModule(_tiny_module())
    monitor: tp.Any = callbacks.TrainMaskingMonitor(seed=0).build()
    batch = {
        "neuro": torch.randn(3, _N_CHANNELS, _N_TIMES),
        "neuro_space_positions": torch.randn(3, _N_CHANNELS, 2),
    }

    probe = monitor._masked_example(module, batch, "neuro", seed=0)
    assert probe is not None
    eeg, mask, valid, patch, label = probe
    assert eeg.shape == (_N_CHANNELS, _N_TIMES)
    assert mask.shape == (_N_CHANNELS, _N_TIME_PATCHES)
    assert valid.shape == (_N_CHANNELS,)
    assert valid.all()
    assert patch == _PATCH
    assert label == type(module.model.config.train_masking).__name__
    assert module.model.training, "the forward left the model in eval mode"


def test_masked_example_does_not_perturb_global_rng() -> None:
    # the forward runs in fork_rng: the monitor leaves the training RNG stream untouched
    module = _FakeModule(_tiny_module())
    monitor: tp.Any = callbacks.TrainMaskingMonitor().build()
    batch = {
        "neuro": torch.randn(3, _N_CHANNELS, _N_TIMES),
        "neuro_space_positions": torch.randn(3, _N_CHANNELS, 2),
    }
    before = torch.get_rng_state()
    monitor._masked_example(module, batch, "neuro", seed=123)
    after = torch.get_rng_state()
    assert torch.equal(before, after)


def test_fig_masking_builds_a_figure() -> None:
    monitor: tp.Any = callbacks.TrainMaskingMonitor().build()
    eeg = np.random.randn(_N_CHANNELS, _N_TIMES)
    mask = np.zeros((_N_CHANNELS, _N_TIMES), dtype=bool)
    mask[:, _PATCH:] = True  # second half masked
    valid = np.ones(_N_CHANNELS, dtype=bool)
    valid[-1] = False  # exercise the padding-channel overlay
    fig = monitor._fig_masking(plt, eeg, mask, valid, fs=256.0, title="t")
    assert fig is not None
    plt.close(fig)


def test_reconstruction_figures_build() -> None:
    monitor: tp.Any = callbacks.ReconstructionMonitor().build()
    gt = np.random.randn(_N_CHANNELS, _N_TIMES)
    recon = gt + 0.1 * np.random.randn(_N_CHANNELS, _N_TIMES)
    mask = np.zeros((_N_CHANNELS, _N_TIME_PATCHES), dtype=bool)
    mask[:, -1] = True  # last time-patch masked

    # a ring, for MNE's spatial coloring; the last channel is padding
    angles = np.linspace(0, 2 * np.pi, _N_CHANNELS, endpoint=False)
    positions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    positions[-1] = ChannelPositions.INVALID_VALUE

    overlay = monitor._fig_overlay(plt, gt, recon, mask, fs=256.0, provenance="split=val")
    pearson = monitor._fig_channel_pearson(plt, gt, recon, mask)
    psd = monitor._fig_psd(plt, gt, recon, fs=256.0, positions=positions)
    psd_plain = monitor._fig_psd(plt, gt, recon, fs=256.0)
    for fig in (overlay, pearson, psd, psd_plain):
        assert fig is not None
        plt.close(fig)


def test_linear_probe_encodes_neuro_without_other_modalities() -> None:
    seen: list[set[str]] = []

    def encode(data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        seen.append(set(data))
        return {}

    model: tp.Any = types.SimpleNamespace(
        tokenizers={"neuro": None, "text": None, "audio": None}, encode=encode
    )
    keys = ("neuro", "text", "audio", "subject_id")
    batch = types.SimpleNamespace(data={k: torch.ones(1, 2) for k in keys})
    probe: tp.Any = callbacks.LinearProbeMonitor(stim_modality=["text", "audio"]).build()
    probe._process_batch(_FakeModule(model), batch)
    # one encoding for both probes, without their targets
    assert seen == [{"neuro", "subject_id"}], "probe target leaked into its input"


def test_probe_provenance_falls_back_to_split() -> None:
    provenance = callbacks._probe_provenance({"neuro": torch.randn(1, 2, 3)}, split="val")
    assert provenance == "split=val", "a dict batch has no segments: the split only"


def test_dataset_summary_logs_group_counts(caplog: tp.Any) -> None:
    events = pd.DataFrame(
        {
            "study": ["s", "s", "s", "s"],
            "split": ["train", "train", "val", "test"],
            "type": ["Eeg", "Eeg", "Eeg", "Eeg"],
            "subject": ["a", "b", "a", "b"],
            "timeline": ["t0", "t1", "t2", "t3"],
        }
    )
    with caplog.at_level("INFO"):
        Data._log_dataset_summary(events)
    assert "Dataset summary" in caplog.text
    assert "n_events" in caplog.text


def test_stimulus_dropout() -> None:
    # A: one 60 s clip in 100 recordings; B: 10 distinct stories; C: no stimulus
    rows = [("A", "Video", "clip.mp4")] * 100 + [
        ("B", "Audio", f"s{i}.wav") for i in range(10)
    ]
    events = pd.DataFrame(
        rows + [("C", "Eeg", "x.fif")], columns=["study", "type", "filepath"]
    )
    events["duration"] = 60.0
    experiment = SimpleNamespace(data=SimpleNamespace(get_events=lambda: events))
    cfg = callbacks.CallbackConfig.model_validate(
        {"name": "StimulusDropout", "max_repeats": 10}
    )
    callback: tp.Any = cfg.build(experiment)
    assert callback.keep == {"A": 0.1, "B": 1.0}
    callback.keep["A"] = 0.0
    segments = [SimpleNamespace(trigger=pd.Series({"study": s})) for s in "ABC"]
    data = {"stim": torch.ones(3, 2), "eeg": torch.ones(3, 2)}
    batch = SimpleNamespace(segments=segments, data=data)
    callback.on_train_batch_start(None, None, batch, 0)
    assert data["stim"].sum(1).tolist() == [0, 2, 2] and data["eeg"].sum() == 6

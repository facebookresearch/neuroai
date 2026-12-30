# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import itertools
import types
import typing as tp
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import scipy
import torch
import transformers

from neuralset.events import etypes

from . import hf
from .base import ContextWindow
from .omni import QwenOmni, _media_tokens, _windows


def test_windows() -> None:
    windows = _windows(37.3, context=30.0, stride=10.0, token_rate=25.0, causal=True)
    assert windows == [(0, 30, 0, 30), (10, 37.3, 30, 37.3)]
    windows = _windows(55.0, context=30.0, stride=20.0, token_rate=13.0, causal=True)
    expected = [(0, 30, 0, 30), (20, 50, 30, 50), (30, 55.0, 50, 55.0)]
    assert windows == expected, "last window shifted back onto the 10 s gcd grid"
    windows = _windows(55.0, context=30.0, stride=20.0, token_rate=13.0, causal=False)
    expected = [(0, 30, 0, 25), (20, 50, 25, 40), (30, 55.0, 40, 55.0)]
    assert windows == expected, "overlaps split in the middle, off the 10 s grid"
    windows = _windows(25.0, context=30.0, stride=10.0, token_rate=25.0, causal=True)
    assert windows == [(0, 25.0, 0, 25.0)]


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("duration", [3.0, 14.9, 15.1, 44.9, 100.0])
@pytest.mark.parametrize("context,stride", [(30.0, 10.0), (20.0, 20.0), (30.0, 20.0)])
def test_windows_partition(
    duration: float, context: float, stride: float, causal: bool
) -> None:
    windows = _windows(duration, context, stride, token_rate=25.0, causal=causal)
    assert windows[0][2] == 0 and windows[-1][3] == duration
    for (*_, keep_stop), (_, _, keep_start, _) in itertools.pairwise(windows):
        assert keep_stop == keep_start
    margin = context - stride if causal else (context - stride) / 2
    for start, stop, keep_start, keep_stop in windows:
        assert start % 10 == 0, f"{start=} must be on the gcd(context, stride) grid"
        assert start <= keep_start < keep_stop <= stop <= start + context
        assert keep_start - start >= min(keep_start, margin)
        if causal:
            assert keep_stop == stop
        else:
            assert stop - keep_stop >= min(duration - keep_stop, margin)


def test_audio_tokens_do_not_drift(tmp_path: Path) -> None:
    fs = 15992.3  # 16 kHz with clock drift, read as 16 kHz: 58 ms off after 120 s
    fp = tmp_path / "times.wav"
    scipy.io.wavfile.write(fp, 16_000, np.arange(110 * fs, dtype=np.float32) / fs)
    event = etypes.Audio(start=0, timeline="t", filepath=fp, frequency=fs, duration=120)
    # windows meeting between two tokens (22.5 s, 37.5 s, ...)
    context = ContextWindow(duration=30.0, overlap=0.5, causal=False)
    with hf.HuggingFaceMixin.no_snapshot_download():
        extractor = QwenOmni(frequency=25.0, context=context)
    with mock.patch.object(QwenOmni, "_embed_window") as embed:
        embed.side_effect = lambda _, wav: (wav.reshape(1, 1, 750, 640).mean(-1),)
        out = extractor(event, start=0, duration=109)
    np.testing.assert_allclose(out[0], (np.arange(109 * 25) + 0.5) / 25, atol=0.02)


def test_media_tokens() -> None:
    # Qwen2_5OmniProcessor, audio in video: text, 2 s chunks of 2x4 video + 50 audio
    text, video, audio = 0, 1, 2
    n_video, n_space, n_audio = 5, 4, 125
    ids, values = [text] * 3, [-1.0] * 3
    for chunk in range(3):
        steps = range(2 * chunk, min(2 * chunk + 2, n_video))
        ids += [video] * len(steps) * n_space
        values += [100 + 10 * t + s for t in steps for s in range(n_space)]
        tokens = range(50 * chunk, min(50 * chunk + 50, n_audio))
        ids += [audio] * len(tokens)
        values += [1000.0 + i for i in tokens]
    ids += [text] * 2
    values += [-1.0] * 2
    layer_offsets = torch.tensor([0.0, 1e4])[:, None, None]
    states = torch.tensor(values)[None, :, None].expand(2, -1, 3) + layer_offsets
    input_ids = torch.tensor(ids)

    out = _media_tokens(states, input_ids, video, n_video)
    assert out.shape == (2, n_video, n_space, 3)
    expected = 100 + 10 * torch.arange(n_video)[:, None] + torch.arange(n_space)
    torch.testing.assert_close(out[..., 0], expected + layer_offsets[:, :, 0, None])

    out = _media_tokens(states, input_ids, audio, n_audio)
    assert out.shape == (2, n_audio, 1, 3)
    expected = (1000 + torch.arange(n_audio))[:, None].float()
    torch.testing.assert_close(out[..., 0], expected + layer_offsets[:, :, 0, None])


class _FakeThinker(torch.nn.Module):
    config = types.SimpleNamespace(video_token_id=151656, audio_token_id=151646)

    def forward(self, input_ids: torch.Tensor, **_: tp.Any) -> types.SimpleNamespace:
        return types.SimpleNamespace(hidden_states=[torch.zeros(*input_ids.shape, 8)] * 3)


def test_embed_window_with_soundtrack(tmp_path: Path) -> None:
    name = "Qwen/Qwen2.5-Omni-3B"
    with hf.HuggingFaceMixin.no_snapshot_download():
        extractor = QwenOmni(model_name=name)
    try:
        processor = transformers.AutoProcessor.from_pretrained(name, cache_dir=tmp_path)
    except OSError:
        pytest.skip("Hugging Face unreachable")
    extractor._processor = processor
    extractor._model = _FakeThinker()
    frames = np.zeros((8, 224, 224, 3), dtype=np.uint8)
    wav = np.zeros(4 * 16_000, dtype=np.float32)
    video, audio = extractor._embed_window(frames, wav)
    assert video.shape == (3, 8, 4), "4 s at 1 video step per second"
    assert audio.shape == (3, 8, 100), "4 s at 25 audio tokens per second"


@pytest.mark.parametrize("missing", [None, "video", "audio"])
@pytest.mark.parametrize("axis", [-1, -2])  # static (dim,) or timed (dim, time)
def test_select_modality(missing: str | None, axis: int) -> None:
    shape = (3, 4) if axis == -2 else (3,)
    video, audio = np.full(shape, 1.0), np.full(shape, 2.0)
    inputs = {"video": None if missing == "video" else video}
    inputs["audio"] = None if missing == "audio" else audio
    expected = {
        "video": np.zeros(shape) if missing == "video" else video,
        "audio": np.zeros(shape) if missing == "audio" else audio,
    }
    expected["cat"] = np.concatenate([expected["video"], expected["audio"]], axis=axis)
    expected["sum"] = expected["video"] + expected["audio"]
    for modality, out in expected.items():
        # only uses self.modality: no model needed
        extractor = types.SimpleNamespace(modality=modality)
        got = QwenOmni._select_modality(extractor, **inputs, axis=axis)  # type: ignore
        np.testing.assert_array_equal(got, out)

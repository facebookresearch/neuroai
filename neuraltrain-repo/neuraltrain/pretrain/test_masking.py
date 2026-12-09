# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pydantic
import pytest
import torch

from . import masking, model
from .named import NamedTensor


def _tokens() -> dict[str, NamedTensor]:
    return {
        "neuro": NamedTensor(torch.zeros(2, 4, 3), ("batch", "hidden", "time")),
        "text": NamedTensor(torch.zeros(2, 4, 3), ("batch", "hidden", "time")),
        "audio": NamedTensor(torch.zeros(2, 4, 3), ("batch", "hidden", "time")),
    }


def _valid() -> dict[str, NamedTensor]:
    return {
        modality: NamedTensor(torch.ones(2, 3, dtype=torch.bool), ("batch", "time"))
        for modality in _tokens()
    }


def test_modality_mask_masks_one_modality() -> None:
    masks = masking.ModalityMask(modality="neuro").sample_masks(_tokens())

    assert masks["neuro"].tensor.all()
    assert not masks["text"].tensor.any()
    assert not masks["audio"].tensor.any()


def test_modality_mask_without_modality_masks_all_modalities() -> None:
    masks = masking.ModalityMask().sample_masks(_tokens())

    assert masks["neuro"].tensor.all()
    assert masks["text"].tensor.all()
    assert masks["audio"].tensor.all()


def test_base_modality_selector_restricts_other_maskers() -> None:
    masks = masking.RandomMask(modality="text", mask_ratio=1.0).sample_masks(_tokens())

    assert not masks["neuro"].tensor.any()
    assert masks["text"].tensor.all()
    assert not masks["audio"].tensor.any()


def test_base_modality_selector_requires_present_modality() -> None:
    with pytest.raises(KeyError, match="modality='missing'"):
        masking.ModalityMask(modality="missing").sample_masks(_tokens())


def test_dimension_mask_uses_dim_name() -> None:
    masks = masking.DimensionMask(dim_name="time", mask_ratio=1.0).sample_masks(_tokens())

    assert masks["neuro"].tensor.all()
    assert masks["text"].tensor.all()
    assert masks["audio"].tensor.all()


def test_dimension_mask_rejects_old_dim_field() -> None:
    with pytest.raises(ValueError):
        masking.MaskingStrategy.model_validate({"name": "DimensionMask", "dim": "time"})


@pytest.mark.parametrize("n_times,time_extent", [(12, 4), (2, 6)])
def test_spatial_block_mask_masks_spatio_temporal_blocks_at_mask_ratio(
    n_times: int, time_extent: int
) -> None:
    batch = 256
    # channels 0 and 1 are co-located, the others are isolated
    channels = [[0, 0, 0], [0.01, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0]]
    positions = torch.tensor(channels).expand(batch, -1, -1)
    tokens = NamedTensor(
        torch.zeros(batch, 4, len(channels), n_times),
        ("batch", "hidden", "space", "time"),
        dim_positions={"space": positions},
    )
    strategy = masking.SpatialBlockMask(
        mask_ratio=0.5, radius=0.1, time_extent=time_extent
    )

    masks = strategy.sample_masks(
        {"neuro": tokens}, generator=torch.Generator().manual_seed(0)
    )
    mask = masks["neuro"].align_to("batch", "space", "time").tensor

    assert torch.equal(mask[:, 0], mask[:, 1])
    assert mask.float().mean().item() == pytest.approx(0.5, abs=0.02)
    edges = torch.nn.functional.pad(mask[:, 2].int(), (1, 1)).diff()
    starts, ends = (edges == 1).nonzero()[:, 1], (edges == -1).nonzero()[:, 1]
    interior = (starts > 0) & (ends < n_times)
    if n_times > time_extent:  # else every block reaches a window edge
        assert interior.any() and (ends - starts)[interior].min() >= time_extent


def test_multimask_samples_only_one_substrategy() -> None:
    strategy = masking.MultiMask(
        masks=[
            masking.ModalityMask(modality="neuro"),
            masking.ModalityMask(modality="text"),
        ],
        weights=[1.0, 0.0],
    )

    masks = strategy.sample_masks(_tokens())

    assert masks["neuro"].tensor.all()
    assert not masks["text"].tensor.any()
    assert not masks["audio"].tensor.any()


def test_subsampled_mask_separates_targets_from_kept_tokens() -> None:
    strategy = masking.SubsampledMask(
        mask=masking.ModalityMask(modality="text"),
        subsampling=masking.RandomMask(modality="neuro", mask_ratio=1.0),
    )

    plan = strategy.apply_plan(_tokens(), _valid())

    assert plan.masks["text"].tensor.all()
    assert plan.keep is not None
    assert plan.keep["neuro"].tensor.logical_not().all()
    assert plan.keep["text"].tensor.all()


def test_pretrained_model_rejects_labeled_training_strategy_map() -> None:
    with pytest.raises(pydantic.ValidationError):
        model.PretrainedModel.model_validate(
            {
                "train_masking": {
                    "random": masking.RandomMask(),
                    "encoding": masking.ModalityMask(modality="neuro"),
                }
            }
        )


def test_pretrained_model_accepts_multimask_as_one_training_strategy() -> None:
    config = model.PretrainedModel.model_validate(
        {
            "train_masking": {
                "name": "MultiMask",
                "masks": [
                    {"name": "RandomMask"},
                    {"name": "ModalityMask", "modality": "neuro"},
                ],
            }
        }
    )

    assert isinstance(config.train_masking, masking.MultiMask)


def _bare_module() -> model.PretrainedModule:
    module = model.PretrainedModule.__new__(model.PretrainedModule)
    torch.nn.Module.__init__(module)
    return module


def test_pretrained_module_requires_explicit_masking() -> None:
    with pytest.raises(TypeError, match="masking"):
        _bare_module()({})


def test_pretrained_module_rejects_multiple_masks_while_training() -> None:
    with pytest.raises(ValueError, match="exactly one masking strategy"):
        _bare_module()(
            {},
            masking={
                "first": masking.RandomMask(),
                "second": masking.RandomMask(),
            },
        )


def test_random_mask_exact_ratio_masks_exactly_the_ratio_of_real_tokens() -> None:
    tokens = {
        "meg": NamedTensor(torch.zeros(3, 4, 5, 6), ("batch", "hidden", "space", "time")),
        "eeg": NamedTensor(torch.zeros(3, 4, 2, 6), ("batch", "hidden", "space", "time")),
    }
    real = torch.ones(3, 5, 6, dtype=torch.bool)
    real[1, 3:] = False  # 2 padded channels: 18 real tokens
    real[2] = False  # an example of the other device
    valid = {
        "meg": NamedTensor(real, ("batch", "space", "time")),
        "eeg": NamedTensor(
            torch.ones(3, 2, 6, dtype=torch.bool), ("batch", "space", "time")
        ),
    }
    strategy = masking.RandomMask(mask_ratio=0.5, exact_ratio=True)
    for top in (strategy, masking.CombinedMask(masks=[strategy])):
        masks = top.apply(tokens, valid)
        assert not (masks["meg"].tensor & ~real).any()  # padding is never a target
        n_masked = {
            m: mask.tensor.flatten(1).sum(1).tolist() for m, mask in masks.items()
        }
        assert n_masked == {"meg": [15, 9, 0], "eeg": [6] * 3}

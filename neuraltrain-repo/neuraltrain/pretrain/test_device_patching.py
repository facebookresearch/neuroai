# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import os
from pathlib import Path

import exca
import numpy as np
import pandas as pd
import pytest
import torch

from neuralset.extractors import ChannelPositions

from . import device_patching as patching
from .named import BATCH, HIDDEN, NamedTensor

INVALID = ChannelPositions.INVALID_VALUE
#: the CSV tables the computed patches replace: the tests that read them skip without
_CSV_DIR = (
    Path(os.getenv("NEURALSET_STUDY_FOLDER", ".")).parent / "fsaverage_parcellation"
)
_FSAVERAGE2_CSV = _CSV_DIR / "fs5_vertices_from_fs2_triangles.csv"
requires_csv = pytest.mark.skipif(
    not _FSAVERAGE2_CSV.exists(), reason=f"{_FSAVERAGE2_CSV} not found"
)


def _pair_positions(n_pairs: int, n_slots: int | None = None) -> torch.Tensor:
    """``(1, 2 * n_slots, 3)`` positions: each pair's HbO and HbR at its own point
    on a line, then invalid slots."""
    n_slots = n_slots or n_pairs
    pairs = torch.full((n_slots, 3), INVALID)
    pairs[:n_pairs] = torch.arange(n_pairs, dtype=torch.float32)[:, None] * torch.ones(3)
    return pairs.repeat_interleave(2, dim=0)[None]


def _select(patchifier, x: torch.Tensor, positions: torch.Tensor) -> NamedTensor:
    data = NamedTensor(x[:, None], ("batch", "hidden", "space"), {"space": positions})
    return patchifier.select_patches(data, "space")


def _kept_channels(
    patchifier, positions: torch.Tensor, training: bool, subsample: bool = True
) -> torch.Tensor:
    """``(batch, patches, members)`` channels of the patches ``select_patches``
    keeps (``subsample``: the pretraining objective; else ``encode``'s)."""
    dim_size = positions.shape[1]
    x = torch.arange(dim_size, dtype=torch.float32).expand(positions.shape[0], -1)
    data = NamedTensor(x[:, None], ("batch", "hidden", "space"), {"space": positions})
    out = patchifier.select_patches(data, "space", training, subsample)
    return out.tensor.transpose(1, 2).long()


def test_single_pairs_hold_hbo_then_hbr() -> None:
    patchifier = patching.SourceDetectorPairs(dim=1)
    positions = _pair_positions(3)
    x = torch.arange(6, dtype=torch.float32)[None]

    patches = _select(patchifier, x, positions)

    assert patchifier.patch_shape(6) == (3, 2)
    torch.testing.assert_close(patches.tensor[0], x.reshape(3, 2).T)
    torch.testing.assert_close(patches.dim_positions["space"], positions[:, ::2])


def test_pair_groups_are_nearby_complete_pairs_padded_to_the_batch() -> None:
    patchifier = patching.SourceDetectorPairs(dim=1, pairs_per_patch=2)
    # 5 pairs (one left out of the 2 groups) and 2 pairs (1 group, then 1 padding)
    positions = torch.cat([_pair_positions(5), _pair_positions(2, n_slots=5)])
    x = torch.arange(10, dtype=torch.float32).repeat(2, 1)

    indices = patchifier.patch_indices(10, positions)
    patches = _select(patchifier, x, positions)

    assert indices.shape == (2, 2, 4)
    for row in indices[0]:  # pairs (2i, 2i + 1) of neighbors on the line
        pairs = row.reshape(2, 2)
        assert (pairs[:, 1] == pairs[:, 0] + 1).all() and (pairs[:, 0] % 2 == 0).all()
        assert abs(int(pairs[0, 0] - pairs[1, 0])) == 2
    assert len(set(indices[0].flatten().tolist())) == 8
    torch.testing.assert_close(
        patches.dim_positions["space"][1, 1], torch.full((3,), INVALID)
    )
    assert not (patches.dim_positions["space"][1, 0] == INVALID).any()


def test_pairs_must_share_their_position() -> None:
    positions = _pair_positions(2)
    positions[0, 1] += 1.0  # HbR of pair 0 elsewhere
    with pytest.raises(ValueError, match="one source-detector pair"):
        patching.SourceDetectorPairs(dim=1).patch_indices(4, positions)
    with pytest.raises(ValueError, match=r"\(HbO, HbR\) pairs"):
        patching.SourceDetectorPairs(dim=1).patch_indices(3, positions[:, :3])


@pytest.mark.parametrize("pairs_per_patch", [1, 2])
def test_pretraining_draws_whole_pair_patches(pairs_per_patch: int) -> None:
    patchifier = patching.SourceDetectorPairs(
        dim=1,
        pairs_per_patch=pairs_per_patch,
        num_sampled_patches=4 // pairs_per_patch,
        pos_embed=None,
    )
    # 10 valid pairs, and 3 valid pairs then padding
    positions = torch.cat([_pair_positions(10), _pair_positions(3, n_slots=10)])

    drawn = _kept_channels(patchifier, positions, training=True)
    every = patchifier.patch_indices(20, positions)

    assert drawn.shape == (2, 4 // pairs_per_patch, 2 * pairs_per_patch)
    first = drawn[0].reshape(-1, 2)  # (pairs, HbO / HbR)
    assert (first[:, 1] == first[:, 0] + 1).all() and (first[:, 0] % 2 == 0).all()
    assert len(set(first[:, 0].tolist())) == 4
    if pairs_per_patch == 1:  # the 3 valid pairs, then padding
        assert sorted(drawn[1, :3, 0].tolist()) == [0, 2, 4]
        assert int(drawn[1, 3, 0]) >= 6
    else:
        groups = {tuple(row.tolist()) for row in every[0]}
        assert {tuple(row.tolist()) for row in drawn[0]} <= groups
    encoded = _kept_channels(patchifier, positions, training=True, subsample=False)
    assert encoded.shape[1] == 10 // pairs_per_patch


def test_fsaverage_csv_is_checked_but_not_in_the_uid() -> None:
    uids = {
        exca.ConfDict.from_model(
            patching.FsaveragePatches(dim=1, csv_path=path, csv_file=file),
            uid=True,
            exclude_defaults=True,
        ).to_uid()
        for path, file in (
            (None, None),
            ("/a", None),
            ("/b", "/b/fs5_vertices_from_fs2_triangles.csv"),
        )
    }
    assert len(uids) == 1
    with pytest.raises(ValueError, match="fs5_vertices_from_fs1_triangles.csv"):
        patching.FsaveragePatches(dim=1, grid="fsaverage1", csv_file="/a/other.csv")


@requires_csv
def test_fsaverage_patches_follow_the_csv() -> None:
    n_patches, n_vertices = (
        320,
        10242,
    )  # per hemisphere: fsaverage5 on the fsaverage2 grid
    table = pd.read_csv(_FSAVERAGE2_CSV)
    left = np.stack([table[str(j)].to_numpy() for j in range(n_patches)]).astype(np.int64)
    patches = patching.FsaveragePatches(
        dim=1,
        mesh="fsaverage5",
        grid="fsaverage2",
        hemi="both",
        csv_path=str(_CSV_DIR),
    )
    np.testing.assert_array_equal(
        patches.patch_indices(2 * n_vertices).numpy(),
        np.concatenate([left, left + n_vertices]),
    )
    computed = patching.FsaveragePatches(
        dim=1, mesh="fsaverage5", grid="fsaverage2", hemi="both", triangles="computed"
    )
    as_sets = lambda p: {frozenset(i) for i in p.patch_indices(2 * n_vertices).tolist()}
    assert as_sets(computed) == as_sets(patches)
    uid = lambda p: exca.ConfDict.from_model(p, uid=True, exclude_defaults=True).to_uid()
    assert uid(computed) != uid(patches)
    unsupported = patching.FsaveragePatches(dim=1, mesh="fsaverage5", grid="fsaverage6")
    with pytest.raises(ValueError, match="unsupported"):
        unsupported.patch_indices(2 * n_vertices)


def test_fsaverage_patches_sit_at_their_midthickness_centroids() -> None:
    patches = patching.FsaveragePatches(dim=1, grid="fsaverage1", triangles="computed")
    data = NamedTensor(torch.randn(2, 3, 20484), (BATCH, HIDDEN, "space"))
    positions = patches.select_patches(data, "space").dim_positions["space"]
    assert positions.shape == (2, 160, 3)
    # meters in MNI: the left hemisphere's 80 patches, then the right's
    assert (positions[:, :80, 0] < 0).all() and (positions[:, 80:, 0] > 0).all()
    assert positions.abs().max() < 0.11


def test_fslr_patches_read_cifti_files_at_midthickness_centroids() -> None:
    patches = patching.FsLRPatches(dim=1)
    data = NamedTensor(torch.randn(2, 3, 91282), (BATCH, HIDDEN, "space"))
    out = patches.select_patches(data, "space")
    assert out.tensor.shape == (2, 3 * 210, 360)
    # meters in MNI: the left hemisphere's 180 patches, then the right's
    positions = out.dim_positions["space"]
    assert (positions[:, :180, 0] < 0).all() and (positions[:, 180:, 0] > 0).all()
    assert positions.abs().max() < 0.11
    # a cortex-only axis gives the same patches
    cortex = data.like(data.tensor[..., :59412])
    torch.testing.assert_close(patches.select_patches(cortex, "space").tensor, out.tensor)
    # sampled patches keep their own tokens and centroids
    sampled = patching.FsLRPatches(dim=1, pos_embed=None, num_sampled_patches=40)
    kept = sampled.select_patches(data, "space", training=True, subsample=True)
    rows = kept.dim_indices["space"]
    torch.testing.assert_close(kept.dim_positions["space"], positions[0][rows])
    expected = out.tensor.gather(2, rows[:, None].expand(-1, 3 * 210, -1))
    torch.testing.assert_close(kept.tensor, expected)
    again = sampled.select_patches(
        data, "space", training=True, subsample=True, rows=rows
    )
    torch.testing.assert_close(again.tensor, kept.tensor)


def test_fslr_subcortex_patches_without_data_are_missing() -> None:
    patches = patching.FsLRPatches(dim=1, pos_embed=None, subcortex=True)
    data = torch.randn(2, 3, 91282)
    data[1, :, 59412:] = 0  # cortex-only, e.g. resampled from fsaverage
    out = patches.select_patches(NamedTensor(data, (BATCH, HIDDEN, "space")), "space")
    assert out.tensor.shape == (2, 3 * 210, 360 + 161)
    invalid = (out.dim_positions["space"] == -0.1).all(dim=-1)
    assert invalid.sum(dim=1).tolist() == [0, 161] and invalid[1, 360:].all()
    # a cortex-only axis reads like a run without subcortex
    cortex = NamedTensor(data[1:, :, :59412], (BATCH, HIDDEN, "space"))
    torch.testing.assert_close(
        patches.select_patches(cortex, "space").tensor, out.tensor[1:]
    )
    sampled = patches.model_copy(update={"num_sampled_patches": 300})
    kept = sampled.select_patches(
        NamedTensor(data, (BATCH, HIDDEN, "space")),
        "space",
        training=True,
        subsample=True,
    )
    assert (kept.dim_indices["space"][1] < 360).all()


def test_fslr_glasser_patches() -> None:
    data = NamedTensor(torch.randn(2, 3, 91282), (BATCH, HIDDEN, "space"))
    out = patching.FsLRPatches(dim=1, grid="glasser").select_patches(data, "space")
    assert out.tensor.shape == (2, 3 * 839, 360)  # one patch per area
    positions = out.dim_positions["space"]
    assert (positions[:, :180, 0] < 0).all() and (positions[:, 180:, 0] > 0).all()
    cut = patching.FsLRPatches(dim=1, grid="glasser", max_vertices=210)
    assert cut.patch_shape(91282) == (451, 210)


def test_sampled_fsaverage_patches_keep_their_centroids() -> None:
    every = patching.FsaveragePatches(dim=1, grid="fsaverage1", triangles="computed")
    sampled = patching.FsaveragePatches(
        dim=1,
        grid="fsaverage1",
        triangles="computed",
        pos_embed=None,
        num_sampled_patches=40,
    )
    data = NamedTensor(torch.randn(2, 3, 20484), (BATCH, HIDDEN, "space"))
    full = every.select_patches(data, "space")
    centroids = full.dim_positions["space"][0]
    out = sampled.select_patches(data, "space", training=True, subsample=True)
    positions = out.dim_positions["space"]
    assert out.tensor.shape == (2, 3 * 153, 40)
    rows = torch.cdist(positions, centroids[None]).argmin(dim=-1)
    torch.testing.assert_close(positions, centroids[rows])
    expected = full.tensor.gather(2, rows[:, None].expand(-1, 3 * 153, -1))
    torch.testing.assert_close(out.tensor, expected)
    torch.testing.assert_close(sampled.select_patches(data, "space").tensor, full.tensor)


def test_cifti_subcortex_patches() -> None:
    table, centroids = patching.cifti_subcortex_patches(210)
    assert table.shape == (210, 161) and centroids.shape == (161, 3)
    table = np.ascontiguousarray(table, dtype=np.int64)
    expected = "4ea3d6d6ca0846360d6d897660d472ae3139f62a1caeb65f4486a54b40d9f195"
    assert hashlib.sha256(table.tobytes()).hexdigest() == expected


def test_cifti_glasser_patches() -> None:
    table, centroids = patching.cifti_glasser_patches()
    assert table.shape == (839, 360) and centroids.shape == (360, 3)
    table = np.ascontiguousarray(table, dtype=np.int64)
    expected = "915580dfcc5375514fb07f567d59bc1066aff842ec39407b6c3da6c55a98cdda"
    assert hashlib.sha256(table.tobytes()).hexdigest() == expected


def test_surface_layouts_name_their_patches() -> None:
    legacy = patching.FsaveragePatches(dim=1, grid="fsaverage1", csv_path="/tables")
    computed = patching.FsaveragePatches(dim=1, grid="fsaverage1", triangles="computed")
    assert legacy.layout() == "fsaverage5/fsaverage1/both/csv"
    assert computed.layout() == "fsaverage5/fsaverage1/both/computed"
    assert patching.FsLRPatches(dim=1).layout() == "fsLR32k/fsLR_f3/both"
    subcortex = patching.FsLRPatches(dim=1, subcortex=True)
    assert subcortex.layout() == "fsLR32k/fsLR_f3/both+subcortex"
    glasser = patching.FsLRPatches(dim=1, grid="glasser", max_vertices=210)
    assert glasser.layout() == "fsLR32k/glasser210/both"

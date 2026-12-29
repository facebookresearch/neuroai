# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import typing as tp

import numpy as np
import pytest
import torch

from . import sit
from .transformer import TitanTransformer

_MESH = sit.Density.FS5
_GRID = sit.Density.FS2
_N_PATCHES = sit.DENSITY_TO_PATCH_VERTEX_SIZE[_MESH][_GRID][0] * 2
_N_MESH_VERTICES = 10242 * 2
_DIM = 96

D = sit.Density
LR = D.FSLR32K
# sha256 of the int64 tables: catches changes in MNE's icospheres, TemplateFlow's
# fs_LR sphere or surface_patches
FINGERPRINTS = {
    (D.FS5, D.FS1): "278714e00415c6b6c8e46121b472f8c9db64a35bd7e03423f526af6962083896",
    (D.FS5, D.FS2): "568cf66fa08237d0b5ec764d9d9d7954605d6538bcc993f42add805036cd10b9",
    (D.FS5, D.FS3): "5d2adebec509453954c785e07cf56982e2c3e5ce350bc467ccf5fb38007e4173",
    (D.FS5, D.FS4): "61dc2491631bef5240115d0666ac89fb6a0a7bac03398a88033a926048f67ffe",
    (D.FS6, D.FS1): "412e84e6df303acfec21255e3837272fbcce17852918a583aac154f8864481cf",
    (D.FS6, D.FS2): "1dad8cb06388d8831eea048507e8d9c4b0fea4f311235bbed9dfc8da3f34a492",
    (D.FS6, D.FS3): "26f0e6b2f99ce7b7dee5783bd21aa82cdca238ed34f73da54c1f22ae6a0a6cf4",
    (D.FS6, D.FS4): "029f7e2a0b661831501be6afc51ee09c226b9d2aa2a82918af0ac18787a64f49",
    (D.FS6, D.FS5): "d2953ea4950bfc6ee7a63d88ae947a6e481e11dc87a8257ee5eec9901836019c",
    (LR, D.FSLR_F1): "0aebe066426530e54b4982176b8cb61616b0250e91dbc528192ef3e787d9d7ec",
    (LR, D.FSLR_F3): "2d2ec4c3c580a50eb48cf83aabdf2eb843e8109493a6cd4d4952fad8cef0a9bd",
    (LR, D.FSLR_F19): "a92dbf48820c105b6c4b02aca0a412060a76823279efed2185a706ea88c579b3",
}


def _base_config() -> sit.SiTConfig:
    return sit.SiTConfig(
        dim=_DIM,
        transformer_config=TitanTransformer(depth=2, heads=3),
        tokenizer_config=sit.TokenizerConfig(
            mesh_resolution=_MESH, grid_resolution=_GRID
        ),
    )


@pytest.mark.parametrize("mesh,grid", list(FINGERPRINTS), ids=lambda d: d.name)
def test_surface_patches(mesh: sit.Density, grid: sit.Density) -> None:
    n_patches, n_vertices = sit.DENSITY_TO_PATCH_VERTEX_SIZE[mesh][grid]
    table = sit.surface_patches(mesh, grid)
    assert table.shape == (n_vertices, n_patches)
    n_mesh = sit.FSLR32K_VERTICES if mesh is LR else sit._fsaverage_vertices(mesh)
    np.testing.assert_array_equal(np.unique(table), np.arange(n_mesh))
    table = np.ascontiguousarray(table, dtype=np.int64)
    assert hashlib.sha256(table.tobytes()).hexdigest() == FINGERPRINTS[mesh, grid]


def test_fslr_tokenizer_reads_the_cifti_cortex() -> None:
    config = sit.TokenizerConfig(mesh_resolution=D.FSLR32K, grid_resolution=D.FSLR_F3)
    tokenizer = config.build(n_frames=1)
    x = torch.arange(1.0, sit.CIFTI_91K_SIZE + 1)[None, :, None]  # 0: medial wall
    patches = tokenizer(x)
    torch.testing.assert_close(patches.unique(), torch.arange(0.0, 59413))
    # a cortex-only axis gives the same patches
    torch.testing.assert_close(tokenizer(x[:, : sit.CIFTI_91K_CORTEX_SIZE]), patches)


@pytest.mark.parametrize(
    "in_time_agg,expected_seq",
    [
        ("in_channels", _N_PATCHES),
        ("in_mean", _N_PATCHES),
        ("in_concat", _N_PATCHES * 3),
        ("in_patch_mean", 3),
    ],
)
def test_sit_agg(in_time_agg: str, expected_seq: int) -> None:
    cfg = _base_config().model_copy(update={"in_time_agg": in_time_agg})
    model = cfg.build(n_temporal_samples=3)
    out = model(torch.randn(2, _N_MESH_VERTICES, 3))
    assert out.shape == (2, expected_seq, _DIM)


@pytest.mark.parametrize("hemi", ["both", "left", "right"])
def test_tokenizer_patches(hemi: tp.Literal["both", "left", "right"]) -> None:
    config = sit.TokenizerConfig(mesh_resolution=_MESH, grid_resolution=_GRID, hemi=hemi)
    tokenizer = config.build(n_frames=3)
    x = torch.randn(2, _N_MESH_VERTICES, 3)
    halves = x.view(2, 2, _N_MESH_VERTICES // 2, 3)
    idx = torch.tensor(sit.surface_patches(_MESH, _GRID).T)  # (n_patches, n_vertices)
    hemis = {"left": [0], "right": [1], "both": [0, 1]}[hemi]
    # (B, n_patches, n_vertices, T) per hemisphere -> (B, T, n_patches, n_vertices)
    expected = torch.cat([halves[:, h][:, idx] for h in hemis], dim=1).permute(0, 3, 1, 2)
    msg = "not the input values at the table's vertices, left hemisphere first"
    torch.testing.assert_close(tokenizer(x), expected, rtol=0, atol=0, msg=msg)


def test_sit_infers_mesh_from_vertex_count() -> None:
    cfg = _base_config().model_copy(
        update={"tokenizer_config": sit.TokenizerConfig(mesh_resolution=D.FS6)}
    )
    model = cfg.build(n_temporal_samples=2, n_spatial_locations=_N_MESH_VERTICES)
    assert isinstance(model, sit.SiT)
    assert model.mesh_resolution == D.FS5
    with pytest.raises(ValueError, match="Expected 20484 vertices"):
        model(torch.randn(2, 81924, 2))
    model = cfg.build(n_temporal_samples=2, mesh="FS6", n_spatial_locations=1000)
    assert isinstance(model, sit.SiT)
    assert model.mesh_resolution == D.FS6, "an explicit mesh wins over the vertex count"
    with pytest.raises(ValueError, match="match no fsaverage mesh"):
        cfg.build(n_spatial_locations=1000)
    # CIFTI 91k input with an fsaverage grid configured: fs_LR on its default grid
    model = cfg.build(n_temporal_samples=2, n_spatial_locations=sit.CIFTI_91K_SIZE)
    assert isinstance(model, sit.SiT)
    assert model.tokenizer.config.grid_resolution == D.FSLR_F3

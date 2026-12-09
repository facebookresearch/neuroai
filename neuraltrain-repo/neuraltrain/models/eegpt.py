# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Neuraltrain wrapper for EEGPT (Wang et al., NeurIPS 2024)."""

import logging
import typing as tp

from torch import nn

from neuraltrain.models.base import BaseBrainDecodeModel, RequiredBuildField

logger = logging.getLogger(__name__)


class NtEegpt(BaseBrainDecodeModel):
    """Config for the braindecode EEGPT model.

    Extends :class:`BaseBrainDecodeModel` with:

    1. **Channel handling** -- when the downstream wrapper's
       ``ChannelProjection`` targets 19 channels, re-registers the
       ``chans_id`` buffer so the encoder uses the pretrained embeddings of
       ``EEGPT_19_CHANNELS`` among the checkpoint's 62 (see
       :meth:`_adapt_channel_metadata`).
    2. **Pretrained loading** -- adapts the checkpoint's temporal metadata to
       the window length (see :meth:`_adapt_temporal_metadata`).  The config
       must pass ``chan_proj_type="none"``, which the checkpoint was saved
       with but its ``config.json`` does not store.
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.EEGPT"
    required_fields: tp.ClassVar[list[RequiredBuildField]] = ["ch_names", "n_times"]

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
        chs_info: list[dict[str, tp.Any]] | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        """Construct EEGPT from context-named shape parameters.

        ``n_spatial_locations`` is the spatial size the model receives (already
        the adapter-target count when a channel adapter is present, since the
        factory sets it there).  On the pretrained path the checkpoint is loaded
        (with ``chan_proj_type="none"``, matching the saved architecture) and
        its temporal/channel bookkeeping is adapted to the downstream shapes via
        :meth:`_adapt_temporal_metadata` and :meth:`_adapt_channel_metadata`
        (both no-ops when the value already matches the checkpoint); otherwise
        the model is built from scratch via :meth:`_construct`.
        """
        if self.from_pretrained_name is not None:
            model = self._construct()
            self._adapt_temporal_metadata(model, n_temporal_samples)
            self._adapt_channel_metadata(model, n_spatial_locations)
            return model
        construct_kwargs: dict[str, tp.Any] = {
            "n_chans": n_spatial_locations,
            "n_times": n_temporal_samples,
        }
        if n_outputs is not None:
            construct_kwargs["n_outputs"] = n_outputs
        if chs_info is not None:
            construct_kwargs["chs_info"] = chs_info
        return self._construct(**construct_kwargs)

    @staticmethod
    def _adapt_temporal_metadata(model: nn.Module, n_times: int) -> None:
        """Update temporal bookkeeping so the encoder accepts *n_times*."""
        patch_embed = model.target_encoder.patch_embed  # type: ignore[union-attr]
        pretrained_n_times: int = patch_embed.n_times  # type: ignore[union-attr,assignment]

        if n_times == pretrained_n_times:
            return

        logger.info(
            "Adapting EEGPT temporal metadata: n_times %d -> %d",
            pretrained_n_times,
            n_times,
        )

        patch_embed.n_times = n_times  # type: ignore[union-attr]
        patch_embed._configure_padding()  # type: ignore[union-attr,operator]
        model.target_encoder.num_patches = patch_embed.num_patches  # type: ignore[union-attr]
        model._n_times = n_times  # type: ignore[assignment]

    @staticmethod
    def _adapt_channel_metadata(model: nn.Module, n_chans: int) -> None:
        """Update channel bookkeeping so the encoder uses correct embeddings.

        The pretrained checkpoint has 62 channels with sequential embedding
        indices.  When the downstream wrapper projects to fewer channels
        (typically 19), this method re-registers ``chans_id`` so the encoder
        selects the correct pretrained embeddings for the standard 10-20
        channel subset.
        """
        from braindecode.models.eegpt import EEGPT_19_CHANNELS

        current_n_chans: int = model.target_encoder.patch_embed.n_chans  # type: ignore[union-attr,assignment]
        if n_chans == current_n_chans:
            return

        if n_chans != len(EEGPT_19_CHANNELS):
            raise ValueError(
                f"n_chans={n_chans} is not supported for channel metadata "
                f"adaptation; expected {len(EEGPT_19_CHANNELS)} "
                f"(EEGPT_19_CHANNELS)."
            )

        logger.info(
            "Adapting EEGPT channel metadata: n_chans %d -> %d (using EEGPT_19_CHANNELS)",
            current_n_chans,
            n_chans,
        )

        chans_id = model.target_encoder.prepare_chan_ids(EEGPT_19_CHANNELS)  # type: ignore[union-attr, operator]
        # keep braindecode's persistence: newer versions make it non-persistent and
        # drop it from the state dicts they load, which a persistent buffer would
        # then miss when the best checkpoint is reloaded (a buffer is persistent
        # iff it is in the state dict)
        persistent = "chans_id" in model.state_dict(keep_vars=True)
        model.register_buffer("chans_id", chans_id, persistent=persistent)  # type: ignore[union-attr]
        model.target_encoder.patch_embed.n_chans = n_chans  # type: ignore[union-attr]
        # num_patches is (n_chans, n_temporal_patches); update the channel dim.
        _, n_temporal = model.target_encoder.num_patches  # type: ignore[union-attr, misc]
        model.target_encoder.num_patches = (n_chans, n_temporal)  # type: ignore[union-attr]
        model.channel_names = EEGPT_19_CHANNELS  # type: ignore[assignment]
        model._n_chans = n_chans  # type: ignore[assignment]

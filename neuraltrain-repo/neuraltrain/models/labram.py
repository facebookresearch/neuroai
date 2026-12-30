# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Neuraltrain wrapper for LaBraM (Jiang et al., ICLR 2024)."""

import logging
import typing as tp

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseBrainDecodeModel, RequiredBuildField
from .common import (
    apply_temporal_adjustment,
    compute_temporal_adjustment,
    resolve_with_anode_fallback,
)

logger = logging.getLogger(__name__)

#: LaBraM electrode of KIT sensors MEG 001-MEG 208 (Gwilliams2022Neural's helmet, nearest
#: standard_1005 position), as in NeuralBench-MEG v0.1's channel_mappings/labram.json
_KIT_208 = (
    "C2 CCP2 CPZ CPZ CP1 CP1 FCZ C2 FCZ CPZ CCP2 CCP1 C1 P2 CP1 PZ F7 FCZ CZ FCZ CZ "
    "CZ CP2 FC2 AF3 AF1 AFZ AF4 F4 F2 FC1 AF2 CP5 CCP1 C1 FC1 F9 FC5 FC3 F3 AF1 AF2 "
    "F1 FC2 FZ FZ AF1 F1 F5 CCP5 F3 FC5 P5 FC5 FT9 FC3 FC4 M2 FT10 F10 FT10 F6 F4 "
    "IZ TTP7h P7 T7 C3 CP3 AF7 C5 AF9 F4 F6 FC6 FC6 FC4 F8 C6 TPP8h FC2 F1 FC5 F7 "
    "FT7 AF7 F9 FT9 AF4 AF4 F4 F6 AF1 AF2 FC1 F2 F9 TP7 C3 CP5 C5 F5 F3 FT9 FC4 F10 "
    "FZ AFZ F3 AFZ AF3 AF3 TP9 FC6 P9 A1 M1 TTP7h P7 T7 AF8 FT8 FT8 FC6 FC4 M2 FT10 "
    "FC6 PO10 F10 CP6 C6 C4 FC5 FC3 P9 TP8 T8 P10 TP10 A2 TPP8h TP8 FT10 P9 C3 PO10 "
    "TP9 PO9 M1 PO9 CP3 P8 PO10 CP6 P10 PO10 F10 T10 TP10 IZ P3 PO7 PO3 PO3 P5 T9 "
    "FT9 PO8 O2 OZ PO6 CP4 C4 CP2 P6 O1 O1 PO7 IZ PO9 PO9 PO9 PO1 P2 P2 PZ P4 CCP6 "
    "P4 C6 CCP4 IZ IZ PO4 PO2 POZ P3 P1 P3 PO2 PO4 PO6 P5 IZ PO8 IZ PO10"
).split()


def _kit_electrode(name: str) -> str | None:
    """``_KIT_208``'s electrode for a KIT sensor name (``MEG 001``), else None."""
    digits = name[4:] if name.startswith("MEG ") else ""
    if len(digits) == 3 and digits.isdigit() and 1 <= int(digits) <= len(_KIT_208):
        return _KIT_208[int(digits) - 1]
    return None


def _build_channel_remapping(
    ch_names: list[str],
    channel_mapping: dict[str, str] | None = None,
) -> dict[str, str]:
    """Map dataset channel names to LaBraM channel names.

    Mapping priority (per channel):

    1. ``channel_mapping`` (explicit user override); a KIT sensor name
       (``MEG 001`` ... ``MEG 208``) absent from it takes ``_KIT_208``'s electrode
    2. Direct case-insensitive name match against ``LABRAM_CHANNEL_ORDER`` --
       the dataset name maps to the canonical LABRAM-cased version.
    3. Bipolar fallback -- for names like ``"Fp1-F3"``, try matching the anode
       (``"Fp1"``) against ``LABRAM_CHANNEL_ORDER``.

    Every value is canonicalised, including the user's own: braindecode matches
    ``ch_names`` exactly and hard-raises on an unknown name, so a mis-cased
    override would otherwise slip past the known-channel filter in
    :func:`_resolve_channels` and crash inside the model.

    Returns
    -------
    remap : dict
        Mapping from every matched channel name to its
        ``LABRAM_CHANNEL_ORDER``-cased counterpart.  Channels that cannot be
        mapped are **not** included (they are then dropped by
        :func:`_resolve_channels`).
    """
    from braindecode.models.labram import LABRAM_CHANNEL_ORDER

    labram_upper = {ch.upper(): ch for ch in LABRAM_CHANNEL_ORDER}

    def canonicalise(name: str) -> str | None:
        return labram_upper.get(name.upper())

    result: dict[str, str] = {}
    n_bipolar_fallback = 0
    for name in ch_names:
        key = name
        if channel_mapping and key not in channel_mapping and key.startswith("MEG "):
            key = key.replace(" ", "")  # Neuromag files write MEG 0111 or MEG0111
        if channel_mapping and key in channel_mapping:
            override = canonicalise(channel_mapping[key])
            if override is not None:
                result[name] = override
            continue
        if (kit := _kit_electrode(name)) is not None:  # KIT names: not in the mapping
            result[name] = labram_upper[kit.upper()]
            continue
        canonical, used_anode = resolve_with_anode_fallback(name, canonicalise)
        if canonical is None:
            continue
        result[name] = canonical
        if used_anode:
            n_bipolar_fallback += 1

    if n_bipolar_fallback:
        logger.info(
            "Mapped %d bipolar channel(s) to LaBraM via anode fallback.",
            n_bipolar_fallback,
        )

    return result


def _resolve_channels(
    ch_names: list[str],
    channel_mapping: dict[str, str] | None = None,
) -> tuple[list[str], torch.Tensor]:
    """Derive what :class:`_LabramChannelWrapper` needs from *ch_names*.

    Returns, in the order of *ch_names*:

    * ``labram_names`` -- the LaBraM-cased name to forward to the inner model
      for each channel (channels with no LaBraM mapping keep their original
      name; see ``known`` below for how those are then filtered out).
    * ``known`` -- channels whose resolved name is in
      ``LABRAM_CHANNEL_ORDER`` (case-insensitively).  Channels that fail this
      check (e.g. unmapped EGI ``E5``, ``E7``, ...) are filtered out entirely
      so braindecode never sees them.  This matters because braindecode
      dropped its ``on_unknown_chs`` parameter in ``>=1.5`` and now
      hard-raises a ``ValueError`` on the first unknown name; doing the
      filtering here keeps the wrapper's behavior ("warn-and-drop") stable
      across braindecode versions.
    """
    from braindecode.models.labram import LABRAM_CHANNEL_ORDER

    remap = _build_channel_remapping(ch_names, channel_mapping)
    labram_names = [remap.get(name, name) for name in ch_names]

    labram_upper = {ch.upper() for ch in LABRAM_CHANNEL_ORDER}
    known = [name.upper() in labram_upper for name in labram_names]
    if not all(known):
        unknown = sorted({ch_names[i] for i, ok in enumerate(known) if not ok})
        logger.warning(
            "%d channel(s) not in LABRAM_CHANNEL_ORDER will be dropped at "
            "forward time: %s",
            len(unknown),
            unknown,
        )

    return labram_names, torch.tensor(known, dtype=torch.bool)


class _LabramChannelWrapper(nn.Module):
    """Wraps a braindecode ``Labram`` to resolve its inputs at forward time.

    braindecode addresses electrodes by name (``ch_names`` picks rows of the
    channel embedding) and reads the patch count from build-time state, so a
    bare ``Labram`` serves exactly the montage and window length it was built
    for.  This wrapper resolves both per call instead.

    **Channels.**  Names and the known mask come from :func:`_resolve_channels`,
    memoized per name list so the common case -- every batch carrying the
    montage built with -- resolves once.  Selection is exactly that mask, so it
    depends only on the names and never on the batch or on the per-sample
    ``channel_positions``.  That keeps the forwarded channel count (and hence
    the token count) identical across the build dummy pass and every
    train/val/test batch, which is what lets fixed-size ``flatten`` probes work.
    Bipolar derivations resolved via the anode and explicit ``channel_mapping``
    entries survive because they resolve to a LaBraM-cased name.

    **Window length.**  ``temporal_embedding`` moves onto the wrapper so it
    can be cut to the number of patches the input actually carries, while the
    input itself is padded up to one patch or truncated to a whole number of
    patches (:func:`compute_temporal_adjustment`).

    Parameters
    ----------
    model : nn.Module
        The braindecode ``Labram`` model instance.
    union_ch_names : list of str
        Ordered channel names from the dataset union, used for any forward
        call that does not name its own channels.
    channel_mapping : dict mapping str to str, optional
        Explicit mapping from dataset channel names to LaBraM channel names,
        passed to :func:`_build_channel_remapping`.
    """

    temporal_embedding: nn.Parameter | None

    def __init__(
        self,
        model: nn.Module,
        union_ch_names: list[str],
        channel_mapping: dict[str, str] | None = None,
    ) -> None:
        super().__init__()
        # Forward-time adaptation reaches into private braindecode internals;
        # guard the attributes we touch so a future braindecode rename
        # surfaces here rather than as a confusing forward-time error.
        for attr in ("patch_size", "patch_embed"):
            if not hasattr(model, attr):
                raise AttributeError(
                    f"_LabramChannelWrapper: braindecode Labram has no "
                    f"attribute {attr!r}.  Has braindecode's internal layout "
                    f"changed?"
                )
        if not hasattr(model.patch_embed[0], "n_patchs"):  # type: ignore[index]
            raise AttributeError(
                "_LabramChannelWrapper: model.patch_embed[0] has no attribute "
                "'n_patchs'.  Has braindecode's internal layout changed?"
            )

        self.model = model
        self.channel_mapping = channel_mapping
        self.patch_size: int = model.patch_size  # type: ignore[assignment]
        # Owned by the wrapper rather than by ``model`` so that a slice of it
        # can be handed back per call; braindecode reads it as a plain
        # attribute either way, and gradients still reach the full parameter.
        self.temporal_embedding = model._parameters.pop("temporal_embedding", None)

        self._union_ch_names = list(union_ch_names)
        self._resolved: dict[tuple[str, ...], tuple[list[str], torch.Tensor]] = {}
        self._resolve(self._union_ch_names)

    def _resolve(self, ch_names: list[str]) -> tuple[list[str], torch.Tensor]:
        """LaBraM names of the known channels of *ch_names*, and their index."""
        key = tuple(ch_names)
        if key not in self._resolved:
            labram_names, known = _resolve_channels(ch_names, self.channel_mapping)
            index = known.nonzero(as_tuple=True)[0]
            self._resolved[key] = ([labram_names[i] for i in index.tolist()], index)
        return self._resolved[key]

    def _temporal_embedding(self, n_patches: int) -> torch.Tensor:
        """The pretrained temporal embedding, cut or stretched to *n_patches*.

        braindecode tiles ``temporal_embedding[:, :-1]`` across channels, so
        its length is what fixes the number of time tokens.
        """
        embedding = tp.cast(torch.Tensor, self.temporal_embedding)
        if n_patches + 1 <= embedding.shape[1]:
            return embedding[:, : n_patches + 1]
        patches = F.interpolate(
            embedding[:, 1:].permute(0, 2, 1),
            size=n_patches,
            mode="linear",
            align_corners=False,
        ).permute(0, 2, 1)
        return torch.cat([embedding[:, :1], patches], dim=1)

    def forward(
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor,
        ch_names: list[str] | None = None,
    ) -> torch.Tensor:
        """Forward pass with fixed channel selection and dynamic window length.

        Parameters
        ----------
        x : (B, n_channels, n_times)
        channel_positions : (B, n_channels, n_spatial_dims)
            Accepted for framework/API compatibility; unused for selection.
        ch_names : list of str, optional
            Names of the channels of *x*, defaulting to the montage the
            wrapper was built with.  Pass it whenever the incoming montage
            differs -- LaBraM cannot name an electrode from its coordinates.
        """
        if ch_names is None:
            ch_names = self._union_ch_names
        if len(ch_names) != x.shape[1]:
            raise ValueError(
                f"Got {len(ch_names)} channel name(s) for {x.shape[1]} input "
                "channels. LaBraM selects its channel embedding by name, so a "
                "montage other than the one built with must be passed as "
                "'ch_names' at forward time."
            )
        names, index = self._resolve(ch_names)
        if index.device != x.device:
            # moved once: a host index would be copied, with a sync, on every call
            index = index.to(x.device)
            self._resolved[tuple(ch_names)] = (names, index)

        pad_right, truncate_right = compute_temporal_adjustment(
            x.shape[2], self.patch_size
        )
        x_valid = apply_temporal_adjustment(x[:, index, :], pad_right, truncate_right)

        n_patches = x_valid.shape[2] // self.patch_size
        self.model.patch_embed[0].n_patchs = n_patches  # type: ignore[index,union-attr]
        if self.temporal_embedding is not None:
            self.model.temporal_embedding = self._temporal_embedding(n_patches)
        try:
            return self.model(x_valid, ch_names=names, return_all_tokens=True)
        finally:
            if self.temporal_embedding is not None:
                # left on the module after a training step, the slice is a
                # non-leaf tensor, which copy.deepcopy refuses
                self.model.temporal_embedding = None  # type: ignore[assignment]


class NtLabram(BaseBrainDecodeModel):
    """Config for the braindecode LaBraM model.

    Extends :class:`BaseBrainDecodeModel` with:

    1. **Channel handling** -- channels are matched by name to
       ``LABRAM_CHANNEL_ORDER`` (case-insensitively, after ``channel_mapping``,
       falling back to the anode of bipolar names) and the others are dropped.
    2. **Window length** -- the number of time patches is picked per batch
       (pretrained temporal embedding sliced, or interpolated beyond its
       length), so one instance serves any montage and window length (see
       :class:`_LabramChannelWrapper`).
    3. **Encoder-only output** -- the wrapped model returns all tokens
       (``return_all_tokens=True``).

    Parameters
    ----------
    channel_mapping : dict or None
        Explicit mapping from dataset channel names to LaBraM channel names.
        Useful for EEG systems with known correspondences (e.g. Geodesic
        E-number to 10-10).
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.Labram"
    required_fields: tp.ClassVar[list[RequiredBuildField]] = ["ch_names", "n_times"]
    channel_mapping: dict[str, str] | None = None

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
        chs_info: list[dict[str, tp.Any]] | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        if self.from_pretrained_name is not None:
            # Built at the pretrained shape; the wrapper adapts every batch to
            # it, so the requested one is not passed on.
            model = self._construct()
        else:
            construct_kwargs: dict[str, tp.Any] = {
                "n_chans": n_spatial_locations,
                "n_times": n_temporal_samples,
            }
            if n_outputs is not None:
                construct_kwargs["n_outputs"] = n_outputs
            model = self._construct(**construct_kwargs)

        if chs_info is None:
            return model

        return _LabramChannelWrapper(
            model,
            [ch["ch_name"] for ch in chs_info],
            channel_mapping=self.channel_mapping,
        )

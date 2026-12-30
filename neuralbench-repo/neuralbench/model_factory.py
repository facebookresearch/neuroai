# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Building and initializing the brain model of an experiment."""

import inspect
import logging
import math
import typing as tp
from copy import copy

import torch
from lightning.pytorch.loggers import WandbLogger
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchinfo import summary

import neuralset as ns
from neuraltrain.losses import BaseLoss
from neuraltrain.losses.base import BaseTorchLoss
from neuraltrain.models.base import (
    BaseBrainModelConfig,
    BaseModelConfig,
    BrainModelBuildContext,
)
from neuraltrain.models.common import ChannelMerger, SubjectSessionLayers
from neuraltrain.utils import StandardScaler

from . import data
from .baselines import (
    BaseFitOnceModelConfig,
    ChannelReduction,
    FitOnceBuildContext,
    unknown_positions,
)
from .modules import DownstreamWrapper
from .transforms import ChannelSubsetDataset
from .utils import (
    get_neuro_and_targets_from_dataset,
    get_targets_from_dataset,
    load_checkpoint,
)

LOGGER = logging.getLogger(__name__)


def reads_log_rates(loss: BaseLoss | None) -> bool:
    """Whether *loss* reads the predictions as log rates of count targets
    (``PoissonNLLLoss(log_input=True)``)."""
    return (
        isinstance(loss, BaseTorchLoss)
        and type(loss).__name__ == "PoissonNLLLoss"
        and bool(loss.kwargs.get("log_input", True))
    )


def _infer_neuro_shape(neuro: torch.Tensor) -> tuple[int, int]:
    """Return spatial location count and temporal length without reshaping data."""
    if neuro.ndim < 3:
        raise ValueError(
            "Neuro tensors must have batch, spatial, and temporal axes; "
            f"got shape {tuple(neuro.shape)}."
        )
    spatial_shape = tuple(neuro.shape[1:-1])
    n_spatial_locations = math.prod(spatial_shape)
    if len(spatial_shape) > 1:
        LOGGER.info(
            "Treating multidimensional spatial shape %s as %d locations "
            "for model construction; input tensor remains unflattened.",
            spatial_shape,
            n_spatial_locations,
        )
    return n_spatial_locations, int(neuro.shape[-1])


def build_dummy_batch(
    brain_model: torch.nn.Module,
    batch: tp.Any,
    downstream_model_wrapper: DownstreamWrapper | None,
    ch_names: list[str] | None = None,
) -> tuple[dict[str, tp.Any], str]:
    """Build a single-sample dummy batch from *batch* for lazy-layer init and model summary.

    Returns the dummy batch dict and the name of the primary input parameter.
    """
    forward_sig = inspect.signature(brain_model.forward)
    input_name = list(forward_sig.parameters.keys())[0]
    dummy_batch: dict[str, tp.Any] = {
        input_name: batch.data["neuro"][:1].to("cpu"),
    }
    if "subject_ids" in forward_sig.parameters:
        dummy_batch["subject_ids"] = batch.data["subject_id"][:1].to("cpu")
    if "session_ids" in forward_sig.parameters and "session_id" in batch.data:
        dummy_batch["session_ids"] = batch.data["session_id"][:1].to("cpu")
    if (
        "channel_positions" in forward_sig.parameters
        and "channel_positions" in batch.data
    ):
        dummy_batch["channel_positions"] = batch.data["channel_positions"][:1].to("cpu")
    if ch_names is not None and "ch_names" in forward_sig.parameters:
        dummy_batch["ch_names"] = ch_names
    adapter = (
        downstream_model_wrapper.channel_adapter_config
        if downstream_model_wrapper is not None
        else None
    )
    for name in data.CHANNEL_FEATURES:
        param = forward_sig.parameters.get(name)
        if param is None:
            continue
        if name not in batch.data:
            if param.default is inspect.Parameter.empty:
                raise ValueError(
                    f"forward() of {type(brain_model).__name__} requires {name}, "
                    f"but the task extracts none; set data.{name}"
                )
            continue
        if adapter is not None:
            raise ValueError(
                f"forward() of {type(brain_model).__name__} reads {name}, one entry "
                f"per dataset channel, but the channel adapter mixes the channels; "
                f"unset data.{name} or the adapter"
            )
        dummy_batch[name] = batch.data[name][:1].to("cpu")
    param = forward_sig.parameters.get("sample_times")
    if param is not None:
        if "sample_times" in batch.data:
            dummy_batch["sample_times"] = batch.data["sample_times"][:1].to("cpu")
        elif param.default is inspect.Parameter.empty:
            raise ValueError(
                f"forward() of {type(brain_model).__name__} requires sample_times, "
                "but the task extracts none; set data.sample_times"
            )

    # inputs of the adapter itself, even if the inner model doesn't require them
    if isinstance(adapter, (ChannelMerger, SubjectSessionLayers)):
        if isinstance(adapter, ChannelMerger) and "channel_positions" not in dummy_batch:
            dummy_batch["channel_positions"] = batch.data["channel_positions"][:1].to(
                "cpu"
            )
        if "subject_ids" not in dummy_batch:
            dummy_batch["subject_ids"] = batch.data["subject_id"][:1].to("cpu")
        if isinstance(adapter, SubjectSessionLayers) and "session_ids" not in dummy_batch:
            if "session_id" not in batch.data:
                raise ValueError(
                    "A SubjectSessionLayers adapter reads each window's session: set "
                    f"data.group_ids.session_id, got batch fields {sorted(batch.data)}"
                )
            dummy_batch["session_ids"] = batch.data["session_id"][:1].to("cpu")

    # The preprocessor may resize the input (``min_temporal_samples``), so both the
    # lazy-layer init and the wrapper's output-shape probe have to see its output;
    # shapes don't depend on ``preprocess_after_adapter``, so it runs first here.
    if (
        downstream_model_wrapper is not None
        and downstream_model_wrapper.on_the_fly_preprocessor is not None
    ):
        preprocessor = downstream_model_wrapper.on_the_fly_preprocessor.build()
        with torch.no_grad():
            x, ch_pos = preprocessor(
                dummy_batch[input_name], dummy_batch.get("channel_positions")
            )
        dummy_batch[input_name] = x
        if ch_pos is not None and "channel_positions" in dummy_batch:
            dummy_batch["channel_positions"] = ch_pos
        times = dummy_batch.get("sample_times")
        if times is not None and times.shape[1] != x.shape[-1]:
            raise ValueError(
                "the on-the-fly preprocessor resamples the windows, which "
                "sample_times no longer match; unset data.sample_times"
            )

    return dummy_batch, input_name


def init_lazy_layers(
    brain_model: torch.nn.Module,
    dummy_batch: dict[str, tp.Any],
    input_name: str,
    downstream_model_wrapper: DownstreamWrapper | None,
) -> None:
    """Run a forward pass to materialize lazy layers.

    When a channel adapter is configured the input tensor is replaced
    with one that has the adapter's target channel count.
    Only parameters accepted by ``brain_model.forward`` are passed.
    """
    with torch.no_grad():
        brain_model.eval()
        model_sig = inspect.signature(brain_model.forward)
        model_param_names = set(model_sig.parameters.keys())
        has_var_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in model_sig.parameters.values()
        )
        if has_var_kwargs:
            init_batch = dict(dummy_batch)
        else:
            init_batch = {k: v for k, v in dummy_batch.items() if k in model_param_names}
        n_adapted = (
            downstream_model_wrapper.n_adapter_target_channels
            if downstream_model_wrapper is not None
            else None
        )
        if n_adapted is not None:
            x = init_batch[input_name]
            assert x is not None
            init_batch[input_name] = torch.randn(x.shape[0], n_adapted, *x.shape[2:])
        brain_model(**init_batch)
        brain_model.train()


def _model_summary(model: torch.nn.Module, dummy_batch: dict[str, tp.Any]) -> tp.Any:
    """Summarize *model* on *dummy_batch* with dense transformer intermediates.

    A direct ``torchinfo.summary()`` call can fail when an eval-mode
    ``nn.TransformerEncoder`` uses ``src_key_padding_mask``: the encoder
    may pass nested tensors to its layers, but torchinfo's hooks cannot
    read their ``size()``. This wrapper disables nested-tensor conversion
    for the summary and restores each encoder's original setting afterwards.
    """
    encoder_settings = [
        (module, module.use_nested_tensor)
        for module in model.modules()
        if isinstance(module, torch.nn.TransformerEncoder)
    ]
    try:
        for encoder, _ in encoder_settings:
            encoder.use_nested_tensor = False
        return summary(
            model,
            # non-tensor kwargs bypass torchinfo's input-memory accounting
            input_data={
                k: v for k, v in dummy_batch.items() if isinstance(v, torch.Tensor)
            },
            **{k: v for k, v in dummy_batch.items() if not isinstance(v, torch.Tensor)},
            col_names=("output_size", "num_params", "trainable"),
            row_settings=("hide_recursive_layers",),
            verbose=0,
        )
    finally:
        for encoder, use_nested_tensor in encoder_settings:
            encoder.use_nested_tensor = use_nested_tensor


def build_brain_model(
    *,
    brain_model_config: BaseModelConfig,
    downstream_model_wrapper: DownstreamWrapper | None,
    pretrained_weights_fname: str | None,
    train_loader: DataLoader,
    val_loader: DataLoader | None = None,
    wandb_logger: WandbLogger | None = None,
    loss: BaseLoss | None = None,
    target_scaler: StandardScaler | None = None,
    output_per_time_step: bool = False,
) -> tuple[torch.nn.Module, int, int, list[str] | None]:
    """Build, initialize (lazy layers, pretrained weights), optionally wrap, and
    summarize a brain model.

    ``val_loader`` is only read by the fit-once baselines, fit on train and val
    together so that they see the labeled data the trained models see (val
    through early stopping). ``target_scaler``, fitted on train only, scales
    their targets as the evaluation loop does. ``output_per_time_step`` gives the
    model the target's time bins, and makes a downstream probe read each time step
    apart (see ``Experiment``).

    Returns ``(model, n_total_params, n_trainable_params, ch_names)``, the last
    being the names of the channels the model receives (``None`` when the
    dataset does not name them, or when a channel adapter reshapes them), for
    models that read channel identity by name rather than by position.
    """
    batch = next(iter(train_loader))
    neuro = batch.data["neuro"]
    n_spatial_locations, n_temporal_samples = _infer_neuro_shape(neuro)
    LOGGER.info(f"Neuro shape: {neuro.shape}")
    LOGGER.info(f"Target shape: {batch.data['target'].shape}")

    feat = batch.data["target"]
    # a target whose shape hides the head width gives it as n_classes (CTC labels
    # of SequenceLabelEncoder), possibly under a meta-extractor's .extractor
    leaf = getattr(train_loader.dataset, "extractors", {}).get("target")
    while (
        leaf is not None and not hasattr(leaf, "n_classes") and hasattr(leaf, "extractor")
    ):
        leaf = leaf.extractor
    if leaf is not None and hasattr(leaf, "n_classes"):
        n_outputs = leaf.n_classes
    elif feat.ndim == 3 and feat.shape[1] > 1:
        # dense (B, C, T) target: one output per channel (_run_step transposes it)
        n_outputs = feat.shape[1]
    else:
        n_outputs = feat.shape[-1]
    # a target binned flat over time: its bins (n_outputs = bins x outputs per bin),
    # where the task needs an output per time step; else one flat vector per window
    target_extractor = getattr(train_loader.dataset, "extractors", {}).get("target")
    target_bins: int | None = None
    if output_per_time_step and isinstance(
        target_extractor, ns.extractors.TimeAggregatedExtractor
    ):
        target_bins = target_extractor.n_groups_concat

    # the data's rate and channel names, for the models reading them (CoSpectra, LaBraM)
    frequency: float | None = None
    ch_names: list[str] | None = None
    mesh: str | None = None
    neuro_extractor = getattr(train_loader.dataset, "extractors", {}).get("neuro")
    if neuro_extractor is not None:
        freq = getattr(neuro_extractor, "frequency", None)
        if isinstance(freq, (int, float)) and not isinstance(freq, bool):
            frequency = float(freq)
        if isinstance(train_loader.dataset, ChannelSubsetDataset):
            # its batches are as wide as the kept channels, per_recording included
            ch_names = train_loader.dataset.ch_names
        # per_recording: batch width varies and slots carry no channel name
        elif getattr(neuro_extractor, "channel_order", None) == "per_recording":
            n_spatial_locations = neuro_extractor._max_channel_slots()
        elif hasattr(neuro_extractor, "_channels"):
            ch_names = list(neuro_extractor._channels.keys())
            # Some extractors may fold a second axis into the spatial one (e.g.
            # channel x frequency flattening for spectrogram extractors
            if len(ch_names) != n_spatial_locations:
                LOGGER.warning(
                    "Neuro extractor names %d channels but the spatial axis is %d "
                    "wide; dropping channel names.",
                    len(ch_names),
                    n_spatial_locations,
                )
                ch_names = None
        # Surface-sampled data (e.g. fMRI on fsaverage) exposes a mesh
        # resolution that surface models need; carry its enum name as a string.
        mesh_attr = getattr(neuro_extractor, "mesh_resolution", None)
        if mesh_attr is not None:
            mesh = mesh_attr.name if hasattr(mesh_attr, "name") else str(mesh_attr)

    dataset_ch_names = ch_names  # the adapter's input, for its name-matched init
    n_dataset_channels = int(n_spatial_locations)  # the widest recording's
    # an adapter sets the width the model sees, of channels without names
    if downstream_model_wrapper is not None:
        adapter_target = downstream_model_wrapper.n_adapter_target_channels
        if adapter_target is not None:
            n_spatial_locations = adapter_target
            ch_names = None

    # the CTC blank index (e.g. emg/typing), for the models predicting label sequences
    ctc_blank_idx: int | None = None
    if isinstance(loss, BaseTorchLoss) and type(loss).__name__ == "CTCLoss":
        ctc_blank_idx = int(loss.kwargs.get("blank", 0))
    # Poisson counts read as log rates, for DummyPredictor's mean
    log_rate_targets = reads_log_rates(loss)

    # BIOT produces no standalone classification output suitable for the
    # benchmark; it must be paired with a downstream wrapper.
    if downstream_model_wrapper is None:
        assert type(brain_model_config).__name__ != "BIOT", (
            "BIOT requires a downstream_model_wrapper"
        )

    # Fit data of the fit-once baselines, loaded only by those needing it.
    fit_loaders = [loader for loader in (train_loader, val_loader) if loader is not None]
    fit_label = "train" if val_loader is None else "train + val"

    def _scaled_targets(targets: torch.Tensor) -> torch.Tensor:
        return target_scaler.transform(targets) if target_scaler is not None else targets

    def _cat(parts: list[torch.Tensor]) -> torch.Tensor:
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def _load_targets() -> torch.Tensor:
        ys = [get_targets_from_dataset(loader.dataset) for loader in fit_loaders]  # type: ignore[arg-type]
        sizes = " + ".join(str(len(y)) for y in ys)
        LOGGER.info("DummyPredictor: fitting on %s = %s targets.", fit_label, sizes)
        return _scaled_targets(_cat(ys))

    def _load_neuro_targets() -> tuple[torch.Tensor, torch.Tensor]:
        pairs = [
            get_neuro_and_targets_from_dataset(loader.dataset)  # type: ignore[arg-type]
            for loader in fit_loaders
        ]
        sizes = " + ".join(str(len(X)) for X, _ in pairs)
        LOGGER.info("SklearnBaseline: fitting on %s = %s trials.", fit_label, sizes)
        return _cat([X for X, _ in pairs]), _scaled_targets(_cat([y for _, y in pairs]))

    def _load_reduced_neuro_targets(
        reduce_fn: ChannelReduction,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stream the fit pool, every train and val trial once and unaugmented,
        reducing each batch's channel axis as it lands.

        Materializing ``(N, C, T)`` first is not an option on the iEEG contact
        union (~220 GiB), so the reduction runs per batch and only its output
        is kept.  Positions ride along so the reduction can tell a recorded
        contact from a union slot the recording never filled.
        """
        features, targets = [], []
        for loader in fit_loaders:
            assert isinstance(loader.dataset, ns.SegmentDataset)
            dataset = copy(loader.dataset)
            dataset.extractors = {
                name: data._without_augmentations(dataset.extractors[name])
                for name in ("neuro", "target", "channel_positions")
                if name in dataset.extractors  # positions: unless the task withholds them
            }
            sequential = dataset.build_dataloader(
                batch_size=loader.batch_size, num_workers=loader.num_workers
            )
            for batch in sequential:
                neuro = batch.data["neuro"]
                positions = batch.data.get("channel_positions")
                if positions is None:
                    positions = unknown_positions(neuro)
                features.append(reduce_fn(neuro, positions).detach().cpu())
                targets.append(batch.data["target"].detach().cpu())
        X, y = torch.cat(features, dim=0), _scaled_targets(torch.cat(targets, dim=0))
        LOGGER.info(
            "SklearnBaseline: streamed %d trials into reduced features %s.",
            int(X.shape[0]),
            tuple(X.shape[1:]),
        )
        return X, y

    # 1) Build the brain model. Fit-once baselines get the richer
    # FitOnceBuildContext (lazy fit-data materializers + CTC blank index);
    # all other models get the general context.
    assert isinstance(brain_model_config, BaseBrainModelConfig), (
        f"{type(brain_model_config).__name__} is not a BaseBrainModelConfig; "
        "only brain-model configs can be built by the neuralbench factory."
    )
    # a probe-less wrapper only reshapes the channel axis: the model keeps its head
    resolved_n_outputs = (
        None
        if downstream_model_wrapper is not None
        and downstream_model_wrapper.probe_config is not None
        else n_outputs
    )
    ctx: BrainModelBuildContext
    if isinstance(brain_model_config, BaseFitOnceModelConfig):
        ctx = FitOnceBuildContext(
            n_spatial_locations=int(n_spatial_locations),
            n_temporal_samples=int(n_temporal_samples),
            n_outputs=resolved_n_outputs,
            frequency=frequency,
            ch_names=ch_names,
            mesh=mesh,
            target_bins=target_bins,
            ctc_blank_idx=ctc_blank_idx,
            log_rate_targets=log_rate_targets,
            load_targets=_load_targets,
            load_neuro_targets=_load_neuro_targets,
            load_reduced_neuro_targets=_load_reduced_neuro_targets,
        )
    else:
        ctx = BrainModelBuildContext(
            n_spatial_locations=int(n_spatial_locations),
            n_temporal_samples=int(n_temporal_samples),
            n_outputs=resolved_n_outputs,
            frequency=frequency,
            ch_names=ch_names,
            mesh=mesh,
            target_bins=target_bins,
            ctc_blank_idx=ctc_blank_idx,
        )
    brain_model = brain_model_config.build_from_context(ctx)

    # 2) Initialize lazy layers
    dummy_batch, input_name = build_dummy_batch(
        brain_model, batch, downstream_model_wrapper, ch_names
    )
    if downstream_model_wrapper is not None and isinstance(
        downstream_model_wrapper.channel_adapter_config, SubjectSessionLayers
    ):  # sized on the dummy batch, which must be as wide as the widest recording
        n_missing = n_dataset_channels - dummy_batch[input_name].shape[1]
        dummy_batch[input_name] = F.pad(dummy_batch[input_name], (0, 0, 0, n_missing))
    init_lazy_layers(brain_model, dummy_batch, input_name, downstream_model_wrapper)

    # 3) Load pretrained weights
    if pretrained_weights_fname is not None:
        brain_model = load_checkpoint(brain_model, pretrained_weights_fname, LOGGER)

    # 4) Wrap for downstream task
    if downstream_model_wrapper is not None:
        LOGGER.info("Wrapping brain model for downstream task...")
        ctc_duration = None
        if ctc_blank_idx is not None:
            if frequency is None:
                raise ValueError("A CTC loss needs the neuro extractor's frequency")
            ctc_duration = n_temporal_samples / frequency
        brain_model = downstream_model_wrapper.build(
            brain_model,
            dummy_batch,
            n_outputs,
            input_channel_names=dataset_ch_names,
            output_per_time_step=output_per_time_step,
            target_bins=target_bins,
            ctc_duration=ctc_duration,
        )

    # 5) Log model summary.
    model_summary = _model_summary(brain_model, dummy_batch)
    LOGGER.info("Model summary:\n%s", model_summary)
    n_total_params: int = model_summary.total_params
    n_trainable_params: int = model_summary.trainable_params
    if wandb_logger is not None:
        # Not experiment.config[...]: outside rank zero that attribute is a dummy
        # method, so assigning to it raises TypeError under DDP.
        wandb_logger.log_hyperparams(
            {
                "n_total_params": n_total_params,
                "n_trainable_params": n_trainable_params,
            }
        )

    return brain_model, n_total_params, n_trainable_params, ch_names

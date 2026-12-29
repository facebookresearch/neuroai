# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import contextvars
import itertools
import typing as tp

import numpy as np
import pydantic
import torch

from neuralset import base

T = tp.TypeVar("T", bound=torch.Tensor | np.ndarray)


class HuggingFaceConfig(base.BaseModel):
    """HuggingFace model construction options, shared by the text, audio, image and
    video extractors.

    Parameters
    ----------
    model_cls_name : str, default="AutoModel"
        Name of the model class to load from ``transformers``, when ``AutoModel`` is
        not the right class.
    processor_cls_name : str, default="AutoProcessor"
        Name of the processor class to load from ``transformers``, when
        ``AutoProcessor`` is not the right class.
    model_kwargs : dict | None, default=None
        Extra keyword arguments forwarded to model construction for
        non-standard HuggingFace models.
    processor_kwargs : dict | None, default=None
        Extra keyword arguments forwarded to processor construction for
        non-standard HuggingFace processors.
    trust_remote_code : bool, default=False
        Run the code of the model's Hub repository, for models ``transformers``
        does not implement (pin it with a ``revision``).

    Notes
    -----
    Modality-specific configs may define ``HF_CLASS_DEFAULTS``, mapping lowercase
    model-name substrings to defaults of the fields not set explicitly, and of the
    ``revision`` of the model and processor.
    """

    model_cls_name: str = "AutoModel"
    processor_cls_name: str = "AutoProcessor"
    model_kwargs: dict[str, tp.Any] | None = None
    processor_kwargs: dict[str, tp.Any] | None = None
    trust_remote_code: bool = False
    HF_CLASS_DEFAULTS: tp.ClassVar[dict[str, dict[str, tp.Any]]] = {}

    @classmethod
    def _exclude_from_cls_uid(cls) -> list[str]:
        return ["trust_remote_code"]

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        forbidden = {"device_map", "torch_dtype"} & set(self.model_kwargs or {})
        if forbidden:
            bad_keys = ", ".join(sorted(forbidden))
            msg = (
                f"Do not define {bad_keys} in hf_config.model_kwargs. "
                "Use HuggingFaceMixin.device and HuggingFaceMixin.dtype instead."
            )
            raise ValueError(msg)

    def _transformers_cls(self, cls_name: str, kind: str) -> tp.Any:
        import transformers

        try:
            return getattr(transformers, cls_name)
        except AttributeError as e:
            msg = f"transformers has no {kind} class {cls_name!r}"
            raise ValueError(msg) from e

    def _resolved(self, field: str, model_name: str) -> tp.Any:
        configured = getattr(self, field, None)
        if field in self.model_fields_set:
            return configured
        lower_model_name = model_name.lower()
        for pattern, defaults_for_pattern in self.HF_CLASS_DEFAULTS.items():
            if pattern not in lower_model_name:
                continue
            default = defaults_for_pattern.get(field)
            if default is None:
                continue
            return default
        return configured

    def _pretrained_kwargs(self, kind: str, model_name: str) -> dict[str, tp.Any]:
        """``from_pretrained`` kwargs of the model or processor (``kind``)."""
        kwargs = self._resolved(f"{kind}_kwargs", model_name) or {}
        kwargs = dict(kwargs, local_files_only=True)
        kwargs.setdefault("revision", self._resolved("revision", model_name))
        if self._resolved("trust_remote_code", model_name):
            kwargs["trust_remote_code"] = True
        return kwargs

    def model_cls(self, model_name: str) -> tp.Any:
        cls_name = self._resolved("model_cls_name", model_name)
        return self._transformers_cls(cls_name, "model")

    def processor_cls(self, model_name: str) -> tp.Any:
        cls_name = self._resolved("processor_cls_name", model_name)
        return self._transformers_cls(
            cls_name,
            "processor",
        )


_NO_SNAPSHOT_DOWNLOAD = contextvars.ContextVar("_NO_SNAPSHOT_DOWNLOAD", default=False)


class HuggingFaceMixin(base.BaseModel):
    """Mixin for extractors using a HuggingFace model: loading, and aggregation of
    the layers and tokens of its ``(n_layers, n_tokens, *embedding_shape)`` activations.

    Parameters
    ----------
    model_name : str
        Name of the model to use.
    hf_config : HuggingFaceConfig
        Shared HuggingFace loading options such as model and processor classes,
        plus extra model and processor kwargs.
    device : {"auto", "cpu", "cuda", "accelerate"}, default="auto"
        Device strategy for model placement. ``"auto"`` resolves to CUDA when
        available, otherwise CPU, when the model is loaded (i.e. on the worker
        running the extraction, not where the extractor is built).
        ``"accelerate"`` forwards ``device_map="auto"`` to HuggingFace Accelerate.
    dtype : {"auto", "float16", "float32", "float64", "bfloat16"} | None, default=None
        Optional dtype forwarded to ``from_pretrained`` as ``torch_dtype``.
        If ``None``, Transformers chooses its default dtype.
    pretrained : bool
        If True, load pretrained model weights. If False, instantiate from the
        pretrained config without loading pretrained weights.
    layers : float | list[float] | "all"
        Layers to keep: ``"all"``, or a float between 0 and 1 (or a list of them),
        the relative depth of the layer(s) to use, where 0 stands for the first
        layer and 1 for the last layer. Selects the nearest hidden state, including
        the embedding output.
    cache_n_layers : int | None
        If provided, ``cache_n_layers`` evenly spaced layers are cached.
        If None, only the output of the layers specified by ``layers`` is cached.
    layer_aggregation : str | None
        How to aggregate the layers (first dimension of the tensor of activations):
        ``"mean"``, ``"sum"``, ``"group_mean"`` or None (dimension kept).
        ``"group_mean"`` averages the layers by groups bounded by ``layers``,
        e.g. with ``layers=[0, 0.5, 1]`` and 10 hidden states,
        the groups are ``[0:4]`` and ``[4:10]``.
    token_aggregation : str | None
        How to aggregate the tokens (second dimension of the tensor of activations):
        ``"first"``, ``"last"``, ``"mean"``, ``"sum"``, ``"max"``, ``"cat"`` or None
        (dimension kept). ``"cat"`` flattens the token and embedding dimensions
        into a single feature vector per layer.

    Requires ``transformers`` and ``huggingface_hub``, e.g. via
    ``pip install "neuralset[all]"``.
    """

    requirements: tp.ClassVar[tuple[str, ...]] = (
        "transformers>=4.29.2",
        "huggingface_hub>=0.27.0",
    )
    model_name: str
    hf_config: HuggingFaceConfig = HuggingFaceConfig()
    device: tp.Literal["auto", "cpu", "cuda", "accelerate"] = "auto"
    dtype: (
        tp.Literal[
            "auto",
            "float16",
            "float32",
            "float64",
            "bfloat16",
        ]
        | None
    ) = None
    pretrained: bool = True
    layers: float | list[float] | tp.Literal["all"] = 2 / 3
    cache_n_layers: int | None = None
    layer_aggregation: tp.Literal["mean", "sum", "group_mean"] | None = "mean"
    token_aggregation: tp.Literal["first", "last", "mean", "sum", "max", "cat"] | None = (
        "mean"
    )
    _model: torch.nn.Module | None = pydantic.PrivateAttr(default=None)
    _processor: tp.Any | None = pydantic.PrivateAttr(default=None)

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        name = self.__class__.__name__
        if self.layers != "all":
            layers = self.layers if isinstance(self.layers, list) else [self.layers]
            if not all(isinstance(layer, float) and 0 <= layer <= 1 for layer in layers):
                msg = f"The layers must be floats between 0 and 1 for {name}, "
                raise ValueError(msg + f"got {self.layers!r}")
        if self.cache_n_layers == 1:
            msg = f"Set {name}.cache_n_layers=None instead of 1"
            raise ValueError(msg)
        if not _NO_SNAPSHOT_DOWNLOAD.get():
            self._download_huggingface_snapshot()

    @staticmethod
    @contextlib.contextmanager
    def no_snapshot_download() -> tp.Iterator[None]:
        """Build extractors without prefetching their model snapshot, e.g. to check
        configs; loading the model then requires the snapshot in the cache. A context
        manager or a decorator:

        .. code-block:: python

            with HuggingFaceMixin.no_snapshot_download():
                extractor = HuggingFaceImage()  # downloads nothing
        """
        token = _NO_SNAPSHOT_DOWNLOAD.set(True)
        try:
            yield
        finally:
            _NO_SNAPSHOT_DOWNLOAD.reset(token)

    def _download_huggingface_snapshot(self) -> None:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        revisions: list[tp.Any] = []
        for kind in ("model", "processor"):
            load_kwargs = self.hf_config._pretrained_kwargs(kind, self.model_name)
            if load_kwargs["revision"] not in revisions:
                revisions.append(load_kwargs["revision"])
        # TF, Flax, Rust, TFLite and ONNX weights: never loaded, often most of a repo
        ignore = [
            "*.h5",
            "*.msgpack",
            "*.ot",  # codespell:ignore ot
            "*.tflite",
            "*.onnx",
            "*.onnx_data",
        ]
        model_kwargs = self.hf_config._pretrained_kwargs("model", self.model_name)
        if model_kwargs.get("from_tf"):
            ignore.remove("*.h5")
        if model_kwargs.get("from_flax"):
            ignore.remove("*.msgpack")
        for revision in revisions:
            kwargs = {} if revision is None else {"revision": revision}
            try:  # fast path once the snapshot is already cached
                snapshot_download(
                    repo_id=self.model_name,
                    local_files_only=True,
                    ignore_patterns=ignore,
                    **kwargs,
                )
            except LocalEntryNotFoundError:  # first instantiation populates the cache
                snapshot_download(
                    repo_id=self.model_name,
                    ignore_patterns=ignore,
                    **kwargs,
                )

    @classmethod
    def _exclude_from_cls_uid(cls) -> list[str]:
        return ["device"]

    def _exclude_from_cache_uid(self) -> list[str]:
        excluded: list[str] = ["device"]
        if self.cache_n_layers is not None:
            excluded.extend(["layers", "layer_aggregation"])
        return excluded

    @property
    def model(self) -> torch.nn.Module:
        if not hasattr(self, "_model") or self._model is None:
            self._model = self.load_model()
        return self._model

    def _torch_device(self) -> str:
        # must stay lazy: often built on a CPU node, then pickled to GPU workers
        if self.device in ("auto", "accelerate"):
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    @property
    def model_device(self) -> torch.device:
        parameter = next(self.model.parameters(), None)
        if parameter is not None:
            return parameter.device
        buffer = next(self.model.buffers(), None)
        if buffer is not None:
            return buffer.device
        return torch.device("cpu")

    @property
    def processor(self) -> tp.Any:
        if not hasattr(self, "_processor") or self._processor is None:
            self._processor = self.load_processor()
        return self._processor

    def load_model(self) -> torch.nn.Module:
        from transformers import AutoConfig

        hf_config = self.hf_config
        Model = hf_config.model_cls(self.model_name)
        if self.pretrained:
            kwargs = hf_config._pretrained_kwargs("model", self.model_name)
            if self.device == "accelerate":
                kwargs["device_map"] = "auto"
            if self.dtype is not None and "torch_dtype" not in kwargs:
                kwargs["torch_dtype"] = (
                    self.dtype if self.dtype == "auto" else getattr(torch, self.dtype)
                )
            try:
                model = Model.from_pretrained(
                    self.model_name,
                    **kwargs,
                )
            except Exception as e:
                msg = (
                    f"Failed to instantiate HuggingFace model {self.model_name!r} "
                    f"with {self.__class__.__name__}. Try adjusting hf_config, "
                    "for example model_cls_name or model_kwargs, or adjusting dtype. "
                    f"Original error: {type(e).__name__}: {e}"
                )
                raise RuntimeError(msg) from e
            if self.device != "accelerate":
                model.to(self._torch_device())
        else:
            config_kwargs: dict[str, tp.Any] = {
                "output_hidden_states": True,
                "local_files_only": True,
            }
            if (
                hf_config.model_kwargs is not None
                and "revision" in hf_config.model_kwargs
            ):
                config_kwargs["revision"] = hf_config.model_kwargs["revision"]
            config = AutoConfig.from_pretrained(
                self.model_name,
                **config_kwargs,
            )
            if hasattr(Model, "from_config"):
                constructor = Model.from_config
            else:
                constructor = Model._from_config  # type: ignore[attr-defined]
            model = constructor(config, **(hf_config.model_kwargs or {}))
            if isinstance(self.dtype, str) and self.dtype != "auto":
                model.to(dtype=getattr(torch, self.dtype))
            model.to(self._torch_device())
        model.eval()
        return model

    def load_processor(self) -> tp.Any:
        Processor = self.hf_config.processor_cls(self.model_name)
        kwargs = self.hf_config._pretrained_kwargs("processor", self.model_name)
        return Processor.from_pretrained(
            self.model_name,
            **kwargs,
        )

    def _aggregate_layers(self, latents: np.ndarray) -> np.ndarray:
        """Select the ``layers`` of ``(n_model_layers, *embedding_shape)`` latents
        and aggregate them, into:

        - ``(n_layers, *embedding_shape)`` if ``layer_aggregation`` is None,
        - ``(n_layers - 1, *embedding_shape)`` if it is ``"group_mean"``,
        - ``embedding_shape`` if it is ``"mean"`` or ``"sum"``,

        with ``n_layers`` the number of distinct selected layers; a single one is
        kept as is (with a first dimension of 1 if ``layer_aggregation`` is None).
        Call it before caching to reduce the size of the cached tensors, unless
        ``cache_n_layers`` is set: then after caching.
        """
        n_model_layers = latents.shape[0]
        if self.layers == "all":
            layer_indices = list(range(n_model_layers))
        else:
            layers = self.layers if isinstance(self.layers, list) else [self.layers]
            layer_indices = np.unique(
                [round(i * (n_model_layers - 1)) for i in layers]
            ).tolist()  # type: ignore
        if len(layer_indices) == 1:
            if self.layer_aggregation is None:
                return latents[layer_indices[0]][None, :]
            return latents[layer_indices[0]]
        # aggregate
        latents = np.asarray(latents)  # ContiguousMemmap must be loaded first
        if self.layer_aggregation == "mean":
            return latents[layer_indices].mean(0)  # type: ignore
        if self.layer_aggregation == "sum":
            return latents[layer_indices].sum(0)  # type: ignore
        if self.layer_aggregation == "group_mean":
            groups = []
            layer_indices[-1] += 1
            for l1, l2 in itertools.pairwise(layer_indices):
                groups.append(latents[l1:l2].mean(0))
            return np.stack(groups)
        if self.layer_aggregation is None:
            return latents[layer_indices]
        raise ValueError(f"Unknown layer aggregation: {self.layer_aggregation}")

    def _layer_subselection(self, latents: T) -> T:
        n_layers = latents.shape[0]
        if self.cache_n_layers is None or self.cache_n_layers >= n_layers:
            return latents
        selected = [
            int(round(x)) for x in np.linspace(0, n_layers - 1, self.cache_n_layers)
        ]
        return latents[selected, ...]  # type: ignore

    def _aggregate_tokens(self, latents: T) -> T:
        """Keep ``cache_n_layers`` (if set) evenly spaced layers of ``(n_layers, n_tokens,
        *embedding_shape)`` latents, and aggregate their tokens with
        ``token_aggregation``. Call it before caching, to reduce the size of the
        cached tensors.
        """
        latents = self._layer_subselection(latents)
        match self.token_aggregation:
            case "mean":
                out = latents.mean(axis=1)  # type: ignore
            case "sum":
                out = latents.sum(axis=1)  # type: ignore
            case "max":
                out = latents.max(axis=1)  # type: ignore
                if isinstance(latents, torch.Tensor):
                    out = out.values  # type: ignore[union-attr]
            case "first":
                out = latents[:, 0, ...]
            case "last":
                out = latents[:, -1, ...]
            case "cat":
                out = latents.reshape(latents.shape[0], -1)
            case None:
                out = latents
        if isinstance(out, torch.Tensor):
            out = out.float()  # recast bf16
        return out  # type: ignore

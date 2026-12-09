# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Configuration file for the Sphinx documentation builder.

# docs/neuralset/, docs/neuralfetch/, ... are RST-only but Python treats them
# as namespace packages and shadows the installed ones — front-load real repos.
import builtins
import importlib
import importlib.metadata
import importlib.util
import os
import sys
import typing
from typing import Dict  # noqa

from docutils import nodes

builtins.Any = typing.Any

_docs_root = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(_docs_root)
for _repo in [
    "neuralset-repo",
    "neuraltrain-repo",
    "neuralfetch-repo",
    "neuralbench-repo",
    "neuralreport-repo",
]:
    _p = os.path.join(_repo_root, _repo)
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.path.insert(0, os.path.join(_docs_root, "_ext"))


# -- Project information -----------------------------------------------------
project = "neuroai"
copyright = "Meta Platforms, Inc. and affiliates"
author = "FAIR"
release = importlib.metadata.version("neuralset")

# -- General configuration ---------------------------------------------------

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.doctest",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.linkcode",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_gallery.gen_gallery",
    "sphinxcontrib.autodoc_pydantic",
    "neuralbench_task",
    "neuralbench_model",
    "neuralbench_landing",
    "docs_redirects",
    "publications",
]

# docs_redirects: old path -> new path, from the docs root
_GUIDES = "neuralbench/auto_examples/guides"
redirects = {
    # the four NeuralBench galleries merged into guides/
    "neuralbench/paper_figures.html": "neuralbench/summary_figures.html",
    "neuralbench/full_benchmark.html": "neuralbench/run_benchmark.html",
    "neuralbench/reference.html": "neuralbench/api.html",
    # EEG tasks unvalidated since the last release: their index lists them
    "neuralbench/tasks/eeg/depression_diagnosis.html": "neuralbench/tasks/eeg/index.html",
    "neuralbench/tasks/eeg/parkinsons_diagnosis.html": "neuralbench/tasks/eeg/index.html",
    "neuralbench/tasks/eeg/schizophrenia_diagnosis.html": "neuralbench/tasks/eeg/index.html",
    "neuralbench/auto_examples/results/index.html": f"{_GUIDES}/index.html",
    "neuralbench/auto_examples/results/plot_visualize_results.html": f"{_GUIDES}/01_visualize_results.html",
    "neuralbench/auto_examples/adding_task/index.html": f"{_GUIDES}/index.html",
    "neuralbench/auto_examples/adding_task/create_new_task.html": f"{_GUIDES}/02_add_task.html",
    "neuralbench/auto_examples/adding_model/index.html": f"{_GUIDES}/index.html",
    "neuralbench/auto_examples/adding_model/create_new_model.html": f"{_GUIDES}/03_add_model.html",
    "neuralbench/auto_examples/advanced/index.html": f"{_GUIDES}/index.html",
    "neuralbench/auto_examples/advanced/modify_training_loop.html": f"{_GUIDES}/04_modify_training_loop.html",
    "neuralbench/auto_examples/advanced/save_test_predictions.html": f"{_GUIDES}/05_save_test_predictions.html",
    # neuroai's NeuralTrain pages folded into the new layout
    "neuraltrain/install.html": "neuraltrain/index.html",
    "neuraltrain/project_example.html": "neuraltrain/examples.html",
    "neuraltrain/tutorials.html": "neuraltrain/auto_examples/index.html",
    "neuraltrain/reference/reference.html": "neuraltrain/reference.html",
    "neuraltrain/auto_examples/data/index.html": "neuraltrain/auto_examples/index.html",
    "neuraltrain/auto_examples/data/01_data.html": "neuraltrain/auto_examples/plot_03_training.html",
    "neuraltrain/auto_examples/models/index.html": "neuraltrain/auto_examples/index.html",
    "neuraltrain/auto_examples/models/02_models.html": "neuraltrain/auto_examples/plot_01_models.html",
    "neuraltrain/auto_examples/objectives/index.html": "neuraltrain/auto_examples/index.html",
    "neuraltrain/auto_examples/objectives/03_objectives.html": "neuraltrain/auto_examples/plot_02_objectives.html",
    "neuraltrain/auto_examples/trainer/index.html": "neuraltrain/auto_examples/index.html",
    "neuraltrain/auto_examples/trainer/04_trainer.html": "neuraltrain/auto_examples/plot_03_training.html",
}
# pages of the published site (dev/, 0.4/) that this layout drops: old -> nearest new page
redirects.update(
    {
        "_static/neuralbench-parallel-coords.html": "neuralbench/index.html",
        "neuralbench/auto_examples/adding_model/sg_execution_times.html": "neuralbench/auto_examples/guides/index.html",
        "neuralbench/auto_examples/adding_task/sg_execution_times.html": "neuralbench/auto_examples/guides/index.html",
        "neuralbench/auto_examples/advanced/sg_execution_times.html": "neuralbench/auto_examples/guides/index.html",
        "neuralbench/auto_examples/results/sg_execution_times.html": "neuralbench/auto_examples/guides/index.html",
        "neuralbench/generated/neuralbench.callbacks.RecordingLevelEval.html": "neuralbench/api.html",
        "neuralbench/generated/neuralbench.callbacks.TestFullRetrievalMetrics.html": "neuralbench/api.html",
        "neuralbench/generated/neuralbench.transforms.AddDefaultEvents.html": "neuralbench/api.html",
        "neuralbench/generated/neuralbench.utils.make_weighted_sampler.html": "neuralbench/api.html",
        "neuralbench/tasks/_TEMPLATE.html": "neuralbench/tasks/tasks.html",
        "neuraltrain/auto_examples/data/sg_execution_times.html": "neuraltrain/auto_examples/index.html",
        "neuraltrain/auto_examples/models/sg_execution_times.html": "neuraltrain/auto_examples/index.html",
        "neuraltrain/auto_examples/objectives/sg_execution_times.html": "neuraltrain/auto_examples/index.html",
        "neuraltrain/auto_examples/trainer/sg_execution_times.html": "neuraltrain/auto_examples/index.html",
        "neuraltrain/reference/generated/neuraltrain.augmentations.augmentations.BandstopFilterFFT.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.augmentations.augmentations.BandstopFilterFFTConfig.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.augmentations.augmentations.ChannelsDropoutConfig.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.augmentations.augmentations.FrequencyShiftConfig.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.augmentations.augmentations.GaussianNoiseConfig.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.augmentations.augmentations.SmoothTimeMaskConfig.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.augmentations.augmentations.TrivialBrainAugment.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.augmentations.augmentations.TrivialBrainAugmentConfig.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.losses.base.BaseLoss.html": "neuraltrain/generated/neuraltrain.losses.base.BaseLoss.html",
        "neuraltrain/reference/generated/neuraltrain.losses.base.BaseTorchLoss.html": "neuraltrain/generated/neuraltrain.losses.base.BaseTorchLoss.html",
        "neuraltrain/reference/generated/neuraltrain.losses.losses.ClipLoss.html": "neuraltrain/generated/neuraltrain.losses.losses.ClipLoss.html",
        "neuraltrain/reference/generated/neuraltrain.losses.losses.MultiLoss.html": "neuraltrain/generated/neuraltrain.losses.losses.MultiLoss.html",
        "neuraltrain/reference/generated/neuraltrain.losses.losses.SigLipLoss.html": "neuraltrain/generated/neuraltrain.losses.losses.SigLipLoss.html",
        "neuraltrain/reference/generated/neuraltrain.metrics.base.BaseMetric.html": "neuraltrain/generated/neuraltrain.metrics.base.BaseMetric.html",
        "neuraltrain/reference/generated/neuraltrain.metrics.base.BaseTorchMetric.html": "neuraltrain/generated/neuraltrain.metrics.base.BaseTorchMetric.html",
        "neuraltrain/reference/generated/neuraltrain.metrics.metrics.CharacterErrorRates.html": "neuraltrain/generated/neuraltrain.metrics.metrics.CharacterErrorRates.html",
        "neuraltrain/reference/generated/neuraltrain.metrics.metrics.GroupedMetric.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.metrics.metrics.ImageSimilarity.html": "neuraltrain/generated/neuraltrain.metrics.metrics.ImageSimilarity.html",
        "neuraltrain/reference/generated/neuraltrain.metrics.metrics.OnlinePearsonCorr.html": "neuraltrain/generated/neuraltrain.metrics.metrics.OnlinePearsonCorr.html",
        "neuraltrain/reference/generated/neuraltrain.metrics.metrics.Rank.html": "neuraltrain/generated/neuraltrain.metrics.metrics.Rank.html",
        "neuraltrain/reference/generated/neuraltrain.metrics.metrics.TopkAcc.html": "neuraltrain/generated/neuraltrain.metrics.metrics.TopkAcc.html",
        "neuraltrain/reference/generated/neuraltrain.metrics.metrics.TopkAccFromScores.html": "neuraltrain/generated/neuraltrain.metrics.metrics.TopkAccFromScores.html",
        "neuraltrain/reference/generated/neuraltrain.models.base.BaseBrainDecodeModel.html": "neuraltrain/generated/neuraltrain.models.base.BaseBrainDecodeModel.html",
        "neuraltrain/reference/generated/neuraltrain.models.base.BaseModelConfig.html": "neuraltrain/generated/neuraltrain.models.base.BaseModelConfig.html",
        "neuraltrain/reference/generated/neuraltrain.models.common.BahdanauAttention.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.models.common.ChannelDropout.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.models.common.ChannelMerger.html": "neuraltrain/generated/neuraltrain.models.common.ChannelMerger.html",
        "neuraltrain/reference/generated/neuraltrain.models.common.FourierEmb.html": "neuraltrain/generated/neuraltrain.models.common.FourierEmb.html",
        "neuraltrain/reference/generated/neuraltrain.models.common.LayerScale.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.models.common.Mlp.html": "neuraltrain/generated/neuraltrain.models.common.Mlp.html",
        "neuraltrain/reference/generated/neuraltrain.models.common.NormDenormScaler.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.models.common.SubjectLayers.html": "neuraltrain/generated/neuraltrain.models.common.SubjectLayers.html",
        "neuraltrain/reference/generated/neuraltrain.models.common.TemporalDownsampling.html": "neuraltrain/generated/neuraltrain.models.common.TemporalDownsampling.html",
        "neuraltrain/reference/generated/neuraltrain.models.conformer.Conformer.html": "neuraltrain/generated/neuraltrain.models.conformer.Conformer.html",
        "neuraltrain/reference/generated/neuraltrain.models.conv_transformer.ConvTransformer.html": "neuraltrain/generated/neuraltrain.models.conv_transformer.ConvTransformer.html",
        "neuraltrain/reference/generated/neuraltrain.models.conv_transformer.ConvTransformerModel.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.models.diffusion_prior.DiffusionPrior.html": "neuraltrain/generated/neuraltrain.models.diffusion_prior.DiffusionPrior.html",
        "neuraltrain/reference/generated/neuraltrain.models.fmri_mlp.FmriLinear.html": "neuraltrain/generated/neuraltrain.models.fmri_mlp.FmriLinear.html",
        "neuraltrain/reference/generated/neuraltrain.models.fmri_mlp.FmriLinearModel.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.models.fmri_mlp.FmriMlp.html": "neuraltrain/generated/neuraltrain.models.fmri_mlp.FmriMlp.html",
        "neuraltrain/reference/generated/neuraltrain.models.fmri_mlp.FmriMlpModel.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.models.freqbandnet.FreqBandNet.html": "neuraltrain/generated/neuraltrain.models.freqbandnet.FreqBandNet.html",
        "neuraltrain/reference/generated/neuraltrain.models.freqbandnet.FreqBandNetModel.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.models.green.Green.html": "neuraltrain/generated/neuraltrain.models.green.Green.html",
        "neuraltrain/reference/generated/neuraltrain.models.labram.NtLabram.html": "neuraltrain/generated/neuraltrain.models.labram.NtLabram.html",
        "neuraltrain/reference/generated/neuraltrain.models.linear.Linear.html": "neuraltrain/generated/neuraltrain.models.linear.Linear.html",
        "neuraltrain/reference/generated/neuraltrain.models.linear.LinearModel.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.models.luna.NtLuna.html": "neuraltrain/generated/neuraltrain.models.luna.NtLuna.html",
        "neuraltrain/reference/generated/neuraltrain.models.preprocessor.OnTheFlyPreprocessor.html": "neuraltrain/generated/neuraltrain.models.preprocessor.OnTheFlyPreprocessor.html",
        "neuraltrain/reference/generated/neuraltrain.models.preprocessor.OnTheFlyPreprocessorModel.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.models.reve.NtReve.html": "neuraltrain/generated/neuraltrain.models.reve.NtReve.html",
        "neuraltrain/reference/generated/neuraltrain.models.simpleconv.SimpleConv.html": "neuraltrain/generated/neuraltrain.models.simpleconv.SimpleConv.html",
        "neuraltrain/reference/generated/neuraltrain.models.simpleconv.SimpleConvModel.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.models.simpleconv.SimpleConvTimeAgg.html": "neuraltrain/generated/neuraltrain.models.simpleconv.SimpleConvTimeAgg.html",
        "neuraltrain/reference/generated/neuraltrain.models.simpleconv.SimpleConvTimeAggModel.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.models.simplerconv.SimplerConv.html": "neuraltrain/generated/neuraltrain.models.simplerconv.SimplerConv.html",
        "neuraltrain/reference/generated/neuraltrain.models.simplerconv.SimplerConvModel.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.models.transformer.TransformerEncoder.html": "neuraltrain/reference.html",
        "neuraltrain/reference/generated/neuraltrain.optimizers.base.BaseLRScheduler.html": "neuraltrain/generated/neuraltrain.optimizers.base.BaseLRScheduler.html",
        "neuraltrain/reference/generated/neuraltrain.optimizers.base.BaseOptimizer.html": "neuraltrain/generated/neuraltrain.optimizers.base.BaseOptimizer.html",
        "neuraltrain/reference/generated/neuraltrain.optimizers.base.BaseTorchLRScheduler.html": "neuraltrain/generated/neuraltrain.optimizers.base.BaseTorchLRScheduler.html",
        "neuraltrain/reference/generated/neuraltrain.optimizers.base.BaseTorchOptimizer.html": "neuraltrain/generated/neuraltrain.optimizers.base.BaseTorchOptimizer.html",
        "neuraltrain/reference/generated/neuraltrain.optimizers.base.LightningOptimizer.html": "neuraltrain/generated/neuraltrain.optimizers.base.LightningOptimizer.html",
        "neuraltrain/reference/generated/neuraltrain.utils.BaseExperiment.html": "neuraltrain/generated/neuraltrain.utils.BaseExperiment.html",
        "neuraltrain/reference/generated/neuraltrain.utils.CsvLoggerConfig.html": "neuraltrain/generated/neuraltrain.utils.CsvLoggerConfig.html",
        "neuraltrain/reference/generated/neuraltrain.utils.StandardScaler.html": "neuraltrain/generated/neuraltrain.utils.StandardScaler.html",
        "neuraltrain/reference/generated/neuraltrain.utils.TimedIterator.html": "neuraltrain/generated/neuraltrain.utils.TimedIterator.html",
        "neuraltrain/reference/generated/neuraltrain.utils.WandbInfra.html": "neuraltrain/generated/neuraltrain.utils.WandbInfra.html",
        "neuraltrain/reference/generated/neuraltrain.utils.WandbLoggerConfig.html": "neuraltrain/generated/neuraltrain.utils.WandbLoggerConfig.html",
        "neuraltrain/reference/generated/neuraltrain.utils.convert_to_pydantic.html": "neuraltrain/generated/neuraltrain.utils.convert_to_pydantic.html",
        "neuraltrain/reference/generated/neuraltrain.utils.run_grid.html": "neuraltrain/generated/neuraltrain.utils.run_grid.html",
    }
)

# autodoc-pydantic: needed to document pydantic fields (``extra``, ``start``,
# ...) which vanilla autodoc skips.
autodoc_pydantic_model_show_json = False
autodoc_pydantic_model_show_config_summary = False
autodoc_pydantic_model_show_validator_summary = False
autodoc_pydantic_model_show_validator_members = False
autodoc_pydantic_model_member_order = "bysource"
autodoc_pydantic_field_list_validators = False
autodoc_pydantic_field_show_constraints = False

# Hide pydantic plumbing — global because autodoc-pydantic's stubs ignore
# the template's ``:exclude-members:``.
autodoc_default_options = {
    "exclude-members": "model_post_init,model_fields,model_computed_fields,model_config",
}

templates_path = ["_templates"]
suppress_warnings = [
    "image.not_readable",
    "ref.footnote",
]

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    ".pytest_cache",
    "sg_execution_times.rst",
    "**/GALLERY_HEADER.rst",
    "neuralset/walkthrough/concepts_overview.rst",
    "**/_TEMPLATE.rst",
    "scripts",
]

# Prefix document path to section labels
autosectionlabel_prefix_document = True
autosummary_generate = True

# Source file types
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

# Syntax highlighting
pygments_style = "sas"
pygments_dark_style = "monokai"


# -- Options for HTML output -------------------------------------------------

html_theme = "furo"

font_awesome = "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.2/css/"
html_css_files = [
    "custom.css",
    "lab-theme.css",
    "conf.css",
    "landing.css",
    f"{font_awesome}all.min.css",
    f"{font_awesome}fontawesome.min.css",
    f"{font_awesome}solid.min.css",
    f"{font_awesome}brands.min.css",
]

html_js_files = [
    "pipeline-accordion.js",
    # Prism.js for client-side syntax highlighting in the Code Builder.
    # Vendored under _static/vendor/prism/ (MIT, v1.29.0). Loaded before
    # code-highlight.js so window.Prism is defined when the shim runs.
    "vendor/prism/prism.min.js",
    "vendor/prism/prism-python.min.js",
    "vendor/prism/prism-bash.min.js",
    "code-highlight.js",
    "code-builder-data.js",  # auto-generated from _data/code-builder-data.yaml
    "code-builder.js",
    "quickstart-axes.js",
    "sidebar-nav.js",
]

html_theme_options = {
    "light_css_variables": {
        "admonition-font-size": "100%",
        "admonition-title-font-size": "100%",
        # the lab pages' Meta blue, darker on white for contrast
        "color-brand-primary": "#0064e0",
        "color-brand-content": "#0064e0",
        "color-admonition-title--note": "#0064e0",
        "color-admonition-title-background--note": "#0064e010",
    },
    "dark_css_variables": {
        # the lab pages' palette (landing.css)
        "color-background-primary": "#000",
        "color-background-secondary": "#0b0d11",
        "color-background-hover": "#12151b",
        "color-background-border": "rgba(255, 255, 255, 0.1)",
        "color-foreground-primary": "#fff",
        "color-foreground-secondary": "#94a3b8",
        "color-foreground-muted": "#74839a",
        "color-brand-primary": "#0082fb",
        "color-brand-content": "#3d9bff",
        "color-announcement-background": "#935610",
        "color-announcement-text": "#FFFFFF",
    },
    "source_repository": "https://github.com/facebookresearch/neuroai/",
    "source_branch": "main",
    "source_directory": "docs/",
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/facebookresearch/neuroai",
            "html": "",
            "class": "fa-brands fa-solid fa-github fa-2x",
        },
    ],
}

html_static_path = ["_static"]
html_title = "neuroai"
html_short_title = "neuroai"
html_show_sourcelink = False
html_favicon = (
    "https://dl.fbaipublicfiles.com/neuroai/site-media/logos/neuroai-favicon-v2.ico"
)
# link previews (Slack, X, LinkedIn) of the docs pages, read by _templates/page.html
html_context = {
    "og_image": "https://dl.fbaipublicfiles.com/neuroai/site-media/logos/neuroai-social-v2.png",
}

# Sphinx copybutton config
copybutton_prompt_text = ">>> "
# Skip copy buttons on blocks marked ``:class: no-copybutton`` (e.g. pseudo-code).
copybutton_selector = "div:not(.no-copybutton) > div.highlight pre"

# Intersphinx mapping
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://scipy.github.io/devdocs/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "torch": ("https://pytorch.org/docs/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "pydantic": ("https://docs.pydantic.dev/latest/", None),
    "exca": ("https://facebookresearch.github.io/exca/", None),
}

# -- Nitpicky mode: flag unresolved cross-references ------------------------
# Ignore patterns below are structural false positives (signature literals,
# short unqualified names, third-party libs without intersphinx)
nitpicky = True
nitpick_ignore_regex = [
    # (a) literal values misinterpreted as class refs from signature parsing
    (r"py:class", r"^\w+\s*=.*"),  # keyword=value fragments
    (r"py:class", r"^optional( .*)?$"),
    (r"py:class", r"^[\"'].*"),  # quoted literals
    (r"py:class", r"^\{.*"),  # dict/set literals
    (r"py:class", r"^-?\d[\d._e+-]*$"),  # numeric literals
    (r"py:class", r"^\.\.$"),
    (r"py:class", r"^tp\.(Literal|ClassVar|Any)$"),
    # (b) malformed type annotations in docstrings (real Python refs never
    # contain whitespace)
    (r"py:class", r".*\s.*"),
    # (c) short names lacking module context
    (r"py:class", r"^(Tensor|Module|Path|PathLike|PIL\.Image)$"),
    # (d) third-party libraries with no intersphinx inventory
    # exca's `steps` module not yet in its published inventory (WIP upstream).
    (r"py:class", r"^exca\.(Step|Chain|steps\..*)$"),
    (r"py:class", r"^annotated_types\..*"),
    (r"py:(class|func)", r"^huggingface_hub\..*"),
    (r"py:class", r"^_?PydanticUndefined$"),
    (r"py:class", r"^_PydanticGeneralMetadata$"),
    # neuralbench third-party deps without intersphinx inventories
    (r"py:(class|func|meth)", r"^(lightning|pytorch_lightning)\..*"),
    (r"py:(class|func|meth)", r"^wandb\..*"),
    (r"py:(class|func|meth)", r"^pyriemann\..*"),
    (r"py:(class|func|meth)", r"^umap\..*"),
    (r"py:(class|func|meth)", r"^seaborn\..*"),
    (r"py:(class|func|meth)", r"^torchinfo\..*"),
    (r"py:(class|func|meth)", r"^(braindecode|torchmetrics)\..*"),
    # study classes: listed by the study explorer, no API pages
    (r"py:class", r"^neuralfetch\.studies\..*"),
    # (e) private helpers referenced in public docstrings
    (r"py:\w+", r"^(.*\.)?_[A-Za-z]\w*$"),
]


autosummary_generate = True


def _resolve_short_paths(app, env, node, contnode):
    """Retry unresolved py-refs using the target's canonical ``__module__``.

    Docstrings routinely use short public paths (e.g. ``neuralset.events.Event``)
    but autodoc registers symbols at their source module
    (``neuralset.events.etypes.Event``), so such refs fail. This handler
    imports the short path, discovers the canonical location, and retries
    once. Genuine typos still fail.
    """
    if node.get("refdomain") != "py":
        return None
    original = node.get("reftarget", "")
    parts = original.split(".")
    # Rewrite source-file aliases (``tp.ClassVar`` → ``typing.ClassVar``).
    if parts and parts[0] == "tp":
        parts[0] = "typing"
    # Walk the longest importable prefix, then descend attributes.
    # e.g. ``neuralset.events.Event.from_dict`` → import ``neuralset.events``,
    # getattr ``Event`` → class, getattr ``from_dict`` → method.
    for i in range(len(parts) - 1, 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except Exception:
            continue  # prefix not importable (missing, relative, malformed)
        # Pydantic fields aren't reachable via getattr (they live in
        # ``model_fields``), so on a class keep the remainder as a tail and
        # let autodoc-pydantic's inventory entry resolve it.
        tail: list[str] = []
        for j, part in enumerate(parts[i:]):
            nxt = getattr(obj, part, None)
            if nxt is None:
                if isinstance(obj, type):
                    tail = list(parts[i + j :])
                    break
                obj = None
                break
            obj = nxt
        if obj is None:
            continue  # fall back to a shorter module prefix
        mod = getattr(obj, "__module__", None)
        original_prefix = original.rsplit(".", len(parts) - i)[0]
        if not mod or (mod == original_prefix and not tail):
            return None  # already canonical; nothing to retry
        # __qualname__ carries the class scope (``BaseExtractor.prepare``)
        # that __module__ alone lacks.
        qualname = getattr(obj, "__qualname__", ".".join(parts[i:]))
        canonical = ".".join([f"{mod}.{qualname}", *tail])
        if canonical == original:
            return None
        return env.get_domain("py").resolve_xref(
            env,
            node["refdoc"],
            app.builder,
            node["reftype"],
            canonical,
            node,
            contnode,
        )
    # a bare name (``BrainModelBuildContext``): the one documented object of that name
    if "." not in original:
        domain = env.get_domain("py")
        matches = [name for name in domain.objects if name.endswith(f".{original}")]
        if len(matches) == 1:
            return domain.resolve_xref(
                env,
                node["refdoc"],
                app.builder,
                node["reftype"],
                matches[0],
                node,
                contnode,
            )
    return None


def _regen_code_builder_data(app):
    """Regenerate _static/code-builder-data.js from _data/code-builder-data.yaml."""
    from pathlib import Path

    sys.path.insert(0, str(Path(app.srcdir) / "_data"))
    try:
        from build_data import build as _build  # type: ignore
    finally:
        sys.path.pop(0)
    _build(
        Path(app.srcdir) / "_data" / "code-builder-data.yaml",
        Path(app.srcdir) / "_static" / "code-builder-data.js",
    )


def _regen_neuralfetch_explore_studies(app):
    """Regenerate neuralfetch/_explore_studies.html from StudyInfo metadata."""
    from pathlib import Path

    sys.path.insert(0, str(Path(app.srcdir) / "scripts"))
    try:
        from build_study_explorer import build_docs_study_explorer  # type: ignore
    finally:
        sys.path.pop(0)
    build_docs_study_explorer(Path(app.srcdir) / "neuralfetch" / "_explore_studies.html")


def setup(app):
    from sphinx.events import EventListener

    app.connect("builder-inited", _regen_code_builder_data)
    app.connect("builder-inited", _regen_neuralfetch_explore_studies)
    app.connect("missing-reference", _resolve_short_paths)
    app.connect("html-page-context", _gallery_source_links)
    app.connect("html-page-context", _landing_assets)

    listeners = app.events.listeners.get("autodoc-skip-member", [])
    for i, ev in enumerate(listeners):
        _orig = ev.handler

        def _make_safe(fn):
            def _safe(app_, what, name, obj, skip, options):
                if name.startswith("__pydantic"):
                    return True
                try:
                    return fn(app_, what, name, obj, skip, options)
                except Exception:
                    return None

            return _safe

        listeners[i] = EventListener(ev.id, _make_safe(_orig), ev.priority)


# -- Linkcode configuration --------------------------------------------------
# Map each top-level package to its sub-repo so source links resolve correctly.
_PACKAGE_TO_REPO = {
    "neuralset": "neuralset-repo",
    "neuralfetch": "neuralfetch-repo",
    "neuraltrain": "neuraltrain-repo",
    "neuralbench": "neuralbench-repo",
    "neuralreport": "neuralreport-repo",
}


def linkcode_resolve(domain, info):
    if domain != "py" or not info["module"]:
        return None
    filepath = info["module"].replace(".", "/")
    if filepath.endswith("infra"):
        filename = info["fullname"].split(".", maxsplit=1)[0].lower().replace("infra", "")
        filepath += f"/{filename}"
    top = info["module"].split(".", 1)[0]
    repo = _PACKAGE_TO_REPO.get(top, "neuralset-repo")
    return f"https://github.com/facebookresearch/neuroai/blob/main/{repo}/{filepath}.py"


# -- Sphinx-Gallery configuration --------------------------------------------
sphinx_gallery_conf = {
    "examples_dirs": [
        # neuralset
        "neuralset/walkthrough",
        "neuralset/extending",
        # neuraltrain
        "neuraltrain/tutorials",
        # neuralfetch
        "neuralfetch/tutorials",
        # neuralbench
        "neuralbench/tutorials/01_quickstart",
        "neuralbench/tutorials/02_guides",
        "neuralbench/tutorials/06_eeg_challenge",
        "neuralbench/tutorials/07_biosignal_challenge_2026",
    ],
    "gallery_dirs": [
        # neuralset
        "neuralset/auto_examples/walkthrough",
        "neuralset/auto_examples/extending",
        # neuraltrain
        "neuraltrain/auto_examples",
        # neuralfetch
        "neuralfetch/auto_examples",
        # neuralbench
        "neuralbench/auto_examples/quickstart",
        "neuralbench/auto_examples/guides",
        "neuralbench/auto_examples/eeg_challenge",
        "neuralbench/auto_examples/biosignal_challenge_2026",
    ],
    "filename_pattern": r"/.+\.py$",
    "backreferences_dir": "gen_modules/backreferences",
    "doc_module": (
        "neuralset",
        "neuralfetch",
        "neuraltrain",
        "neuralbench",
    ),
    "inspect_global_variables": True,
    "reference_url": {
        "neuralset": None,
        "neuralfetch": None,
        "neuraltrain": None,
        "neuralbench": None,
    },
    "image_scrapers": ("matplotlib",),
    "matplotlib_animations": True,
    "plot_gallery": True,
    "download_all_examples": True,
    "remove_config_comments": True,
    "within_subsection_order": "FileNameSortKey",
}


def _gallery_source_links(app, pagename, templatename, context, doctree):
    """Point the theme's view/edit buttons of a gallery page at its committed example."""
    repo = html_theme_options["source_repository"].rstrip("/")
    branch = html_theme_options["source_branch"]
    directory = html_theme_options["source_directory"].strip("/")
    pairs = zip(sphinx_gallery_conf["examples_dirs"], sphinx_gallery_conf["gallery_dirs"])
    for examples_dir, gallery_dir in pairs:
        if not pagename.startswith(f"{gallery_dir}/"):
            continue
        name = pagename[len(gallery_dir) + 1 :]
        basename = "GALLERY_HEADER.rst" if name == "index" else f"{name}.py"
        source = f"{directory}/{examples_dir}/{basename}"
        context["theme_source_view_link"] = f"{repo}/blob/{branch}/{source}?plain=true"
        context["theme_source_edit_link"] = f"{repo}/edit/{branch}/{source}"
        return


def _landing_assets(app, pagename, templatename, context, doctree):
    """Pages including _landing/header.html keep landing.css only."""
    raws = doctree.findall(nodes.raw) if doctree is not None else []
    if not any(r.get("source", "").endswith("_landing/header.html") for r in raws):
        return
    context["css_files"] = [
        c for c in context["css_files"] if c.filename.endswith("landing.css")
    ]
    context["script_files"] = []
    context["is_landing_page"] = True

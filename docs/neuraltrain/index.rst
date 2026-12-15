.. raw:: html

   <p class="landing-logo-hero"><img class="only-light" src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/neuraltrain-on-light.svg" alt=""><img class="only-dark" src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/neuraltrain-on-dark.svg" alt=""></p>

NeuralTrain
===========

NeuralTrain holds the deep-learning side of the neuroai packages: models, losses,
metrics and optimizers for brain recordings, each a typed config that builds its
PyTorch object, and ``neuraltrain.pretrain``, a framework to pretrain
transformers on brain recordings and stimulus features by masked reconstruction.
NeuralSet prepares the data, NeuralTrain builds what learns from it, and NeuralBench
evaluates the result.

Quick install
-------------

.. code-block:: bash

   pip install 'neuraltrain[all]'

See `Installation`_ below for what each extra adds.

Quickstart
----------

.. code-block:: python

   import torch

   from neuraltrain import BaseLoss, BaseMetric, LightningOptimizer, models

   context = models.BrainModelBuildContext(
       n_spatial_locations=64, n_temporal_samples=256, n_outputs=4
   )
   model = models.SimpleConvTimeAgg(hidden=32, merger_config=None).build_from_context(context)
   loss = BaseLoss(name="CrossEntropyLoss").build()
   accuracy = BaseMetric(
       name="Accuracy", log_name="acc", kwargs={"task": "multiclass", "num_classes": 4}
   ).build()
   optimizer = LightningOptimizer(optimizer={"name": "AdamW", "lr": 1e-3}).build(
       model.parameters()
   )["optimizer"]

   x, y = torch.randn(8, 64, 256), torch.randint(0, 4, (8,))  # (batch, channels, time)
   logits = model(x)
   loss(logits, y).backward()
   optimizer.step()
   accuracy.update(logits, y)

Every object above is a config first: it validates its fields, serializes to plain
data, and is chosen by ``name``, so an experiment's whole recipe fits in one YAML
file and a sweep can vary any of it. :doc:`concepts` explains the pattern.

.. grid:: 1 2 3 3
   :gutter: 2

   .. grid-item-card:: :fas:`graduation-cap` Tutorials
      :link: auto_examples/index
      :link-type: doc
      :class-card: sd-shadow-sm

      Models, objectives, a decoder trained end to end, and pretraining, all
      executable.

   .. grid-item-card:: :fas:`cubes` Concepts
      :link: concepts
      :link-type: doc
      :class-card: sd-shadow-sm

      Configs that build modules, registration by name, the build context.

   .. grid-item-card:: :fas:`brain` Models
      :link: models
      :link-type: doc
      :class-card: sd-shadow-sm

      neuraltrain's architectures, every braindecode model, EEG, MEG, iEEG, fMRI
      and fNIRS foundation models, building blocks.

   .. grid-item-card:: :fas:`layer-group` Pretraining
      :link: pretrain
      :link-type: doc
      :class-card: sd-shadow-sm

      Tokenizers, masking strategies, the pretraining experiment and its
      checkpoints.

   .. grid-item-card:: :fas:`folder-open` Example projects
      :link: examples
      :link-type: doc
      :class-card: sd-shadow-sm

      A supervised and a self-supervised project to start from, grids and logging.

   .. grid-item-card:: :fas:`book` API reference
      :link: reference
      :link-type: doc
      :class-card: sd-shadow-sm

      Every public class and function.

Installation
------------

NeuralTrain needs Python 3.12 or newer. ``pip install neuraltrain`` installs the
core: model, loss, metric and optimizer configs, and the models that need nothing
beyond PyTorch. Extras add the rest:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Extra
     - Adds
   * - ``models``
     - braindecode (its models and the foundation models built on them), timm,
       vit-pytorch and the Hugging Face Hub, for pretrained weights.
   * - ``metrics``
     - CLIP, for :class:`~neuraltrain.metrics.metrics.ImageSimilarity`.
   * - ``lightning``
     - PyTorch Lightning and Weights & Biases, for training loops and loggers.
   * - ``all``
     - ``models``, ``metrics`` and ``lightning``.
   * - ``pretrain``
     - ``neuraltrain.pretrain``: ``lightning``, NeuralSet, NeuralFetch and the
       framework's own dependencies.
   * - ``brainjepa``, ``cortexmae_readyneuro``
     - The checkpoint download of Brain-JEPA, the template mask of
       CortexMAE-ReadyNeuro.

NeuroSTORM's CUDA scan (``mamba-ssm``) is in the ``neurostorm`` dependency group,
which ``--all-extras`` does not install.

From a clone of the repository, install the package in editable mode:

.. code-block:: bash

   pip install -e 'neuraltrain-repo/.[all,pretrain,dev]'

Citation
--------

If you use NeuralTrain in your research, please cite
`A foundation model of vision, audition, and language for in-silico neuroscience
<https://ai.meta.com/research/publications/a-foundation-model-of-vision-audition-and-language-for-in-silico-neuroscience/>`_:

.. code-block:: text

   @article{dAscoli2026TribeV2,
     title={A foundation model of vision, audition, and language for in-silico neuroscience},
     author={d'Ascoli, St{\'e}phane and Rapin, J{\'e}r{\'e}my and Benchetrit, Yohann and Brooks, Teon and Begany, Katelyn and Raugel, Jos{\'e}phine and Banville, Hubert and King, Jean-R{\'e}mi},
     year={2026}
   }

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: NeuralTrain

   auto_examples/index
   concepts
   models
   pretrain
   examples

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Reference

   reference

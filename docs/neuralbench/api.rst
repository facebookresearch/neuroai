API Reference
=============

Running the benchmark
---------------------

Three entry points onto the same experiments: the ``neuralbench`` command, the
same selections from Python, and a model of your own over a selection. The
:doc:`quickstart <auto_examples/quickstart/index>` compares them.

.. currentmodule:: neuralbench

.. autosummary::
   :toctree: generated/
   :nosignatures:

   run_benchmark_cli
   run_benchmark
   check_model
   evaluate_model

Experiments and results
-----------------------

.. currentmodule:: neuralbench.main

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Experiment

.. currentmodule:: neuralbench.data

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Data

.. currentmodule:: neuralbench.aggregator

.. autosummary::
   :toctree: generated/
   :nosignatures:

   BenchmarkAggregator

.. currentmodule:: neuralbench.pl_module

.. autosummary::
   :toctree: generated/
   :nosignatures:

   BrainModule

.. currentmodule:: neuralbench.modules

.. autosummary::
   :toctree: generated/
   :nosignatures:

   DownstreamWrapper
   DownstreamWrapperModel

Data loading
------------

.. currentmodule:: neuralbench.data

.. autosummary::
   :toctree: generated/
   :nosignatures:

   get_default_dataloaders

.. currentmodule:: neuralbench.samplers

.. autosummary::
   :toctree: generated/
   :nosignatures:

   BaseSampler
   ClassificationSampler
   RegressionBinSampler
   MinSamplesSampler
   make_weighted_sampler
   make_regression_bin_sampler

Event transforms
----------------

.. currentmodule:: neuralbench.transforms

.. autosummary::
   :toctree: generated/
   :nosignatures:

   SklearnSplit
   CrossValidationSplit
   DeterministicSplit
   SimilaritySplit
   PredefinedSplit
   CropSleepRecordings
   CropTimelines
   OffsetEvents
   TextPreprocessor

Callbacks
---------

.. currentmodule:: neuralbench.callbacks

.. autosummary::
   :toctree: generated/
   :nosignatures:

   PlotConfusionMatrix
   PlotRegressionVectors
   plot_confusion_matrix

Utilities and configuration
---------------------------

.. currentmodule:: neuralbench.utils

.. autosummary::
   :toctree: generated/
   :nosignatures:

   TrainerConfig
   load_checkpoint
   compute_class_weights_from_dataset

.. currentmodule:: neuralbench.config_manager

.. autosummary::
   :toctree: generated/
   :nosignatures:

   setup_config
   load_config
   get_config

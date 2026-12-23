API Reference
=============

Some models need the ``models`` extra and the ``neuraltrain.pretrain`` classes the
``pretrain`` extra (see :doc:`index`).

Configs and training utilities
------------------------------

.. currentmodule:: neuraltrain.models.base

.. autosummary::
   :toctree: generated/
   :nosignatures:

   BaseModelConfig
   BaseBrainModelConfig
   BrainModelBuildContext
   BaseBrainDecodeModel

.. currentmodule:: neuraltrain.losses.base

.. autosummary::
   :toctree: generated/
   :nosignatures:

   BaseLoss
   BaseTorchLoss
   MultiLoss

.. currentmodule:: neuraltrain.metrics.base

.. autosummary::
   :toctree: generated/
   :nosignatures:

   BaseMetric
   BaseTorchMetric
   PearsonCorrCoef

.. currentmodule:: neuraltrain.optimizers.base

.. autosummary::
   :toctree: generated/
   :nosignatures:

   BaseOptimizer
   BaseTorchOptimizer
   BaseLRScheduler
   BaseTorchLRScheduler
   LightningOptimizer
   WarmupStableDecay
   TwoPhaseCosine

.. currentmodule:: neuraltrain.utils

.. autosummary::
   :toctree: generated/
   :nosignatures:

   run_grid
   BaseExperiment
   CsvLoggerConfig
   WandbLoggerConfig
   WandbInfra
   StandardScaler
   TimedIterator
   convert_to_pydantic

Losses
------

Their configs, of the same names, are in ``neuraltrain.losses.base``.

.. currentmodule:: neuraltrain.losses.losses

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ClipLoss
   DistributedClipLoss
   SigLipLoss
   MultiLoss

Metrics
-------

Their configs, of the same names, are in ``neuraltrain.metrics.base``.

.. currentmodule:: neuraltrain.metrics.metrics

.. autosummary::
   :toctree: generated/
   :nosignatures:

   OnlinePearsonCorr
   NormalizedRMSE
   Rank
   TopkAcc
   TopkAccFromScores
   InverseNormalizedRank
   ImageSimilarity
   PerGroupMetric
   PooledMetric
   RetrievalSetMetric
   CharacterErrorRates

Model architectures
-------------------

.. currentmodule:: neuraltrain.models.simpleconv

.. autosummary::
   :toctree: generated/
   :nosignatures:

   SimpleConv
   SimpleConvTimeAgg

.. currentmodule:: neuraltrain.models.simplerconv

.. autosummary::
   :toctree: generated/
   :nosignatures:

   SimplerConv

.. currentmodule:: neuraltrain.models.conv_transformer

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ConvTransformer

.. currentmodule:: neuraltrain.models.mae

.. autosummary::
   :toctree: generated/
   :nosignatures:

   MaeEncoder

.. currentmodule:: neuraltrain.models.linear

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Linear

.. currentmodule:: neuraltrain.models.freqbandnet

.. autosummary::
   :toctree: generated/
   :nosignatures:

   FreqBandNet

.. currentmodule:: neuraltrain.models.green

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Green

.. currentmodule:: neuraltrain.models.fmri_mlp

.. autosummary::
   :toctree: generated/
   :nosignatures:

   FmriMlp
   FmriLinear

.. currentmodule:: neuraltrain.models.sit

.. autosummary::
   :toctree: generated/
   :nosignatures:

   SiTConfig

.. currentmodule:: neuraltrain.models.ms_sit

.. autosummary::
   :toctree: generated/
   :nosignatures:

   MSSiTConfig

.. currentmodule:: neuraltrain.models.connectome

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtConnectome

.. currentmodule:: neuraltrain.models.brainnetcnn

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtBrainNetCNN

.. currentmodule:: neuraltrain.models.brain_network_transformer

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtBrainNetworkTransformer

.. currentmodule:: neuraltrain.models.identity

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtIdentity

Foundation models
-----------------

.. currentmodule:: neuraltrain.models.labram

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtLabram

.. currentmodule:: neuraltrain.models.reve

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtReve

.. currentmodule:: neuraltrain.models.luna

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtLuna

.. currentmodule:: neuraltrain.models.bendr

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtBendr

.. currentmodule:: neuraltrain.models.eegpt

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtEegpt

.. currentmodule:: neuraltrain.models.codebrain

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtCodeBrain

.. currentmodule:: neuraltrain.models.diver1

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtDiver1

.. currentmodule:: neuraltrain.models.neurorvq

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtNeuroRVQ

.. currentmodule:: neuraltrain.models.signaljepa

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtSignalJepa

.. currentmodule:: neuraltrain.models.steegformer

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtSteegformer

.. currentmodule:: neuraltrain.models.brainomni

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtBrainOmni

.. currentmodule:: neuraltrain.models.bbl

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtBbl

.. currentmodule:: neuraltrain.models.meggpt

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtMegGpt

.. currentmodule:: neuraltrain.models.megxl

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtMegXl

.. currentmodule:: neuraltrain.models.brainbert

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtBrainBERT

.. currentmodule:: neuraltrain.models.brant

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtBrant

.. currentmodule:: neuraltrain.models.duin

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtDuIN

.. currentmodule:: neuraltrain.models.epint

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtEpiNT

.. currentmodule:: neuraltrain.models.mvpformer

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtMVPFormer

.. currentmodule:: neuraltrain.models.popt

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtPopulationTransformer

.. currentmodule:: neuraltrain.models.barista

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtBaRISTA

.. currentmodule:: neuraltrain.models.fnirs

.. autosummary::
   :toctree: generated/
   :nosignatures:

   GeoNirs
   JungMae
   NtMtReNirs
   NtFnirsT
   NtFnirsPreT
   NtFnirs4D

.. currentmodule:: neuraltrain.models.chromo_former

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ChromoFormer

.. currentmodule:: neuraltrain.models.brainjepa.model

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtBrainJepaVitB

.. currentmodule:: neuraltrain.models.brainmass.model

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtBrainMass

.. currentmodule:: neuraltrain.models.brainsemantoks.model

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtBrainSemantoks

.. currentmodule:: neuraltrain.models.brainof

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtBrainOF

.. currentmodule:: neuraltrain.models.cortexmae.model

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtCortexMae
   NtCortexMaeParcel
   NtCortexMaeVolume

.. currentmodule:: neuraltrain.models.cortexmae_readyneuro.model

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtCortexMaeReadyNeuro

.. currentmodule:: neuraltrain.models.neurostorm.model

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtNeuroStorm

.. currentmodule:: neuraltrain.models.omnifmri.model

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtOmniFmri

.. currentmodule:: neuraltrain.models.swift.model

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NtSwift

.. currentmodule:: neuraltrain.models.universal_brain

.. autosummary::
   :toctree: generated/
   :nosignatures:

   UniversalBrain

Model building blocks
---------------------

.. currentmodule:: neuraltrain.models.common

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ChannelMerger
   FourierEmb
   SubjectLayers
   LowRankSubjectLayers
   PatchLayers
   Mlp
   TemporalDownsampling

.. currentmodule:: neuraltrain.models.transformer

.. autosummary::
   :toctree: generated/
   :nosignatures:

   TitanTransformer

.. currentmodule:: neuraltrain.models.conformer

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Conformer

.. currentmodule:: neuraltrain.models.preprocessor

.. autosummary::
   :toctree: generated/
   :nosignatures:

   OnTheFlyPreprocessor

.. currentmodule:: neuraltrain.models.diffusion_prior

.. autosummary::
   :toctree: generated/
   :nosignatures:

   DiffusionPrior

Pretraining: experiment and model
---------------------------------

.. currentmodule:: neuraltrain.pretrain.main

.. autosummary::
   :toctree: generated/
   :nosignatures:

   PretrainingExperiment
   Data

.. currentmodule:: neuraltrain.pretrain.model

.. autosummary::
   :toctree: generated/
   :nosignatures:

   PretrainedModel
   PretrainedModule

.. currentmodule:: neuraltrain.pretrain.tokenizer

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Tokenizer
   TokenizerModule

.. currentmodule:: neuraltrain.pretrain.utils

.. autosummary::
   :toctree: generated/
   :nosignatures:

   FeatureSpec

.. currentmodule:: neuraltrain.pretrain.named

.. autosummary::
   :toctree: generated/
   :nosignatures:

   NamedTensor

Pretraining: patches and embeddings
-----------------------------------

.. currentmodule:: neuraltrain.pretrain.patching

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Patchifier
   NonOverlapping
   NonOverlappingSpatial

.. currentmodule:: neuraltrain.pretrain.device_patching

.. autosummary::
   :toctree: generated/
   :nosignatures:

   FsaveragePatches
   FsLRPatches
   SourceDetectorPairs

.. currentmodule:: neuraltrain.pretrain.pos_embedding

.. autosummary::
   :toctree: generated/
   :nosignatures:

   PositionalEmbedder
   AbsoluteEmbeddings
   SinusoidalEmbeddings
   TimeInSeconds
   ChannelPositionEmbeddings

.. currentmodule:: neuraltrain.pretrain.device_pos_embedding

.. autosummary::
   :toctree: generated/
   :nosignatures:

   MegSensorEmbeddings
   ChannelFeatureEmbeddings

.. currentmodule:: neuraltrain.pretrain.projections

.. autosummary::
   :toctree: generated/
   :nosignatures:

   StridedPatchCnn
   ConvStackPatchCnn

Pretraining: objectives
-----------------------

.. currentmodule:: neuraltrain.pretrain.masking

.. autosummary::
   :toctree: generated/
   :nosignatures:

   MaskingStrategy
   RandomMask
   SpatialBlockMask
   DimensionMask
   ForecastingMask
   ModalityMask
   CombinedMask
   MultiMask
   SubsampledMask

.. currentmodule:: neuraltrain.pretrain.losses

.. autosummary::
   :toctree: generated/
   :nosignatures:

   SpectralLoss
   BrainOmniLoss
   CodeCrossEntropyLoss

.. currentmodule:: neuraltrain.pretrain.quantization

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ResidualQuantizer

Pretraining: data
-----------------

.. currentmodule:: neuraltrain.pretrain.sampling

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Sampling

.. currentmodule:: neuraltrain.pretrain.segmenter

.. autosummary::
   :toctree: generated/
   :nosignatures:

   DeviceSegmenter
   DeviceSegmentDataset

.. currentmodule:: neuraltrain.pretrain.transforms

.. autosummary::
   :toctree: generated/
   :nosignatures:

   SplitEvents

.. currentmodule:: neuraltrain.pretrain.extractors

.. autosummary::
   :toctree: generated/
   :nosignatures:

   MegChannelNames
   ChannelFeatures
   PairedFnirsExtractor
   FnirsHeadPositions
   FnirsChannelFeatures

Pretraining: callbacks
----------------------

.. currentmodule:: neuraltrain.pretrain.callbacks

.. autosummary::
   :toctree: generated/
   :nosignatures:

   CallbackConfig
   EpochCheckpoint
   StepCheckpoint
   StimulusDropout
   ReconstructionMonitor
   TrainMaskingMonitor
   GradNorm
   LinearProbeMonitor

Pretraining: encoders
---------------------

.. currentmodule:: neuraltrain.pretrain.encoder

.. autosummary::
   :toctree: generated/
   :nosignatures:

   load_pretrained_model
   load_encoder
   wrap_encoder
   PretrainedEncoder
   PretrainedFmriEncoder
   sub_batch
   checkpoint_activations
   upgrade_config
   is_release

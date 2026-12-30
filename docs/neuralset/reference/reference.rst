API Reference
=============

Core
----

.. currentmodule:: neuralset.base

.. autosummary::
   :toctree: generated/
   :nosignatures:

   BaseModel
   Step
   Chain
   Frequency
   TimedArray

Studies
-------

.. currentmodule:: neuralset.events.study

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Study
   EventsTransform
   SpecialLoader
   StudyInfo
   TimelineLoader
   ConcatStudies

.. currentmodule:: neuralset.events.utils

.. autosummary::
   :toctree: generated/
   :nosignatures:

   standardize_events
   query_with_index

Events
------

.. currentmodule:: neuralset.events.etypes

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Action
   AlignedText
   Artifact
   Audio
   Background
   BaseDataEvent
   BaseSplittableEvent
   BaseText
   CategoricalEvent
   ChannelAnnotation
   Ecg
   Eeg
   Emg
   Event
   EyeState
   Fmri
   Fnirs
   Hfo
   Ieeg
   Image
   Keystroke
   Kinematics
   Meg
   MneRaw
   Phoneme
   Seizure
   Sentence
   SleepStage
   Spikes
   Stimulus
   Syllable
   Text
   Video
   Word

Transforms
----------

.. currentmodule:: neuralset.events.transforms.basic

.. autosummary::
   :toctree: generated/
   :nosignatures:

   AlignEvents
   ConfigureEventLoader
   CreateColumn
   QueryEvents
   RemoveMissing
   SelectIdx

.. currentmodule:: neuralset.events.transforms.text

.. autosummary::
   :toctree: generated/
   :nosignatures:

   EnsureTexts
   AddAlignedTexts
   AddSentenceToWords
   AddSummary

.. currentmodule:: neuralset.events.transforms.splitting

.. autosummary::
   :toctree: generated/
   :nosignatures:

   AssignKSplits
   AssignSentenceSplit
   ChronologicalSplit
   DeterministicSplit
   PredefinedSplit
   SklearnSplit
   CrossValidationSplit

.. currentmodule:: neuralset.events.transforms.audio

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ExtractAudioFromVideo

.. currentmodule:: neuralset.events.transforms.chunking

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ChunkEvents

Extractors — Base
-----------------

.. currentmodule:: neuralset.extractors.base

.. autosummary::
   :toctree: generated/
   :nosignatures:

   BaseExtractor
   BaseStatic
   ContextWindow

Extractors — Batch transforms
-----------------------------

.. currentmodule:: neuralset.extractors.batch_transforms

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Padding
   BatchNormalization
   BraindecodeAugmentation

Extractors — Step pipelines (experimental)
------------------------------------------

.. currentmodule:: neuralset.extractors.steps

.. autosummary::
   :toctree: generated/
   :nosignatures:

   PipelineExtractor
   BaseStepExtractor
   EventSelector
   Crop
   Collate
   Request

Extractors — fMRI steps
-----------------------

.. currentmodule:: neuralset.extractors.steps.fmri

.. autosummary::
   :toctree: generated/
   :nosignatures:

   FmriPipeline
   FmriRead
   FmriClean
   FmriResample
   FmriPad
   FmriMask
   FmriUnmask
   FmriSurface
   FmriFsaverageSmooth
   FmriAtlas
   FmriGlasser
   FmriCifti
   FmriCiftiParcelAverage
   FrameStandardize
   FmriFlip
   FmriCropOrPad
   FmriFlatMap
   FmriFlatUnmask

Extractors — General
--------------------

.. currentmodule:: neuralset.extractors.base

.. autosummary::
   :toctree: generated/
   :nosignatures:

   EventDetector
   EventField
   LabelEncoder
   Pulse

Extractors — Kinematics
-----------------------

.. currentmodule:: neuralset.extractors.kinematics

.. autosummary::
   :toctree: generated/
   :nosignatures:

   KinematicsExtractor

Extractors — Neuro
-------------------

.. currentmodule:: neuralset.extractors.neuro

.. autosummary::
   :toctree: generated/
   :nosignatures:

   EcgExtractor
   EegExtractor
   EegSpectrogram
   EmgExtractor
   FmriExtractor
   FnirsExtractor
   HrfConvolve
   IeegExtractor
   IeegSpectrogram
   MegExtractor
   MegSpectrogram
   MneRaw
   PairedFnirsExtractor
   SampleTimes
   SpectrogramMixin
   SpikesExtractor
   Whitening

Extractors — Channel references
-------------------------------

.. currentmodule:: neuralset.extractors.neuro

.. autosummary::
   :toctree: generated/
   :nosignatures:

   BaseReference
   BipolarReference
   CommonAverageReference

Extractors — fMRI projections and cleaning
------------------------------------------

.. currentmodule:: neuralset.extractors.neuro

.. autosummary::
   :toctree: generated/
   :nosignatures:

   FmriCleaner
   BaseFmriProjector
   SurfaceProjector
   MaskProjector
   AtlasProjector
   GlasserProjector
   CiftiProjector
   CiftiParcelAverageProjector

Extractors — Channels
---------------------

.. currentmodule:: neuralset.extractors.channels

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ChannelPositions
   ChannelRegions
   ChannelSpectra
   ChannelType
   FnirsChannelFeatures
   IeegChannelFeatures
   MegChannelFeatures

Extractors — Audio
------------------

.. currentmodule:: neuralset.extractors.audio

.. autosummary::
   :toctree: generated/
   :nosignatures:

   HuggingFaceAudio
   MelSpectrum
   SeamlessM4T
   SonarAudio
   SpeechEnvelope
   Wav2Vec
   Wav2VecBert
   Whisper

Extractors — Text
-----------------

.. currentmodule:: neuralset.extractors.text

.. autosummary::
   :toctree: generated/
   :nosignatures:

   HuggingFaceText
   HuggingFaceWord
   HuggingFaceSentence
   SentenceTransformer
   SonarEmbedding
   SpacyEmbedding
   TfidfEmbedding
   WordContextWindow
   WordFrequency
   WordLength

Extractors — Image
------------------

.. currentmodule:: neuralset.extractors.image

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ClipVersatileDiffusion
   ColorHistogram
   HOG
   HuggingFaceImage
   LBP
   RFFT2D

Extractors — Video
------------------

.. currentmodule:: neuralset.extractors.video

.. autosummary::
   :toctree: generated/
   :nosignatures:

   HuggingFaceVideo

Extractors — Multimodal
-----------------------

.. currentmodule:: neuralset.extractors.omni

.. autosummary::
   :toctree: generated/
   :nosignatures:

   QwenOmni

Extractors — Meta
-----------------

.. currentmodule:: neuralset.extractors.meta

.. autosummary::
   :toctree: generated/
   :nosignatures:

   AggregatedExtractor
   ContinuousPCA
   CroppedExtractor
   ExtractorPCA
   HuggingFacePCA
   TimeAggregatedExtractor
   ToStatic

Presets
-------

.. currentmodule:: neuralset.presets

.. autosummary::
   :toctree: generated/
   :nosignatures:

   extractor
   study
   shared_cache_folder
   EXTRACTORS

DataLoader
----------

.. currentmodule:: neuralset.segments

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Segment
   SegmentList
   list_segments
   find_incomplete_segments

.. currentmodule:: neuralset.dataloader

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Segmenter
   SegmentDataset
   Batch

Splitting
---------

.. currentmodule:: neuralset.events.transforms.utils

.. autosummary::
   :toctree: generated/
   :nosignatures:

   DeterministicSplitter

.. currentmodule:: neuralset.events.transforms.splitting

.. autosummary::
   :toctree: generated/
   :nosignatures:

   SimilaritySplitter

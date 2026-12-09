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
   Ecg
   Eeg
   Emg
   Event
   EyeState
   Fmri
   Fnirs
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
   SklearnSplit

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
   EmgExtractor
   FmriExtractor
   FnirsExtractor
   HrfConvolve
   IeegExtractor
   MegExtractor
   MneRaw
   SampleTimes
   SpikesExtractor

Extractors — Channel references
-------------------------------

.. currentmodule:: neuralset.extractors.neuro

.. autosummary::
   :toctree: generated/
   :nosignatures:

   BipolarReference
   CommonAverageReference

Extractors — fMRI projections and cleaning
------------------------------------------

.. currentmodule:: neuralset.extractors.neuro

.. autosummary::
   :toctree: generated/
   :nosignatures:

   FmriCleaner
   SurfaceProjector
   MaskProjector
   AtlasProjector
   GlasserProjector
   CiftiProjector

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
   MegChannelPositions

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

DataLoader
----------

.. currentmodule:: neuralset.segments

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Segment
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

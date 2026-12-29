BBL
===

.. neuralbench-model:: bbl

Description
~~~~~~~~~~~

BBL is an MEG-native foundation model: a convolutional projector maps the
sensors to 512 channels at half the sampling rate, then a SEANet encoder
(EnCodec-style residual convolutions, 16x temporal downsampling, two-layer
LSTM) produces 512-d embeddings at ~7.8 Hz [#Jayalath2025]_.  It was pretrained
with three self-supervised pretext tasks (band rejection, phase shift,
amplitude scale) on 0.5 s windows at 250 Hz.  The released checkpoint was
pretrained on Cam-CAN only (Neuromag 306, resting state and sensorimotor
task); the paper's larger Cam-CAN + MOUS models are not released.  Code:
`neural-processing-lab/the-brains-bitter-lesson
<https://github.com/neural-processing-lab/the-brains-bitter-lesson>`__ (MIT);
NeuralBench runs braindecode's :class:`~braindecode.models.BBL` encoder.

Channel handling
~~~~~~~~~~~~~~~~

BBL is sensor-count agnostic by zero-padding channels to 306, and handles each
dataset with its own slot of a dataset-conditional projector, trained during
probing.  ``NtBbl`` keeps only the Cam-CAN slot (31.8M of braindecode's 41.3M
parameters); NeuralBench adds a trainable
``ChannelProjection`` adapter (dataset channels to 306) in front of it, so a
frozen-backbone probe still learns a dataset-specific input layer, as in the
paper.

Notes
~~~~~

* BBL concatenates a learned subject embedding to the time-averaged encoder
  output.  ``NtBbl`` drops it: it is undefined for held-out subjects, and
  BBL's novel-subject setting replaces it with the mean embedding, a constant
  that a linear probe absorbs into its bias.
* MEG-MASC and another dataset not named here were downstream probing datasets in
  the paper, not pretraining data; MOUS is only in the unreleased checkpoints.

Known limitations
~~~~~~~~~~~~~~~~~

* **Window length** -- pretraining used 0.5 s windows; longer windows run
  through the same convolution and LSTM stack unchanged.
* **No LoRA** -- the backbone has no attention projections, so the
  ``lplora-r8_*`` adaptation presets do not apply.
* **More than 306 channels** -- raises at build time and in the forward (they
  are not cropped), which the channel adapter avoids.

References
~~~~~~~~~~

.. [#Jayalath2025] Jayalath, Dulhan, et al. "The Brain's Bitter Lesson:
   Scaling Speech Decoding With Self-Supervised Learning." ICML (2025).
